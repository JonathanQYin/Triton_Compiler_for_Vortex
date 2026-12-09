#!/usr/bin/env python3
"""Run a TorchInductor-generated module with its Triton kernels executed on Vortex.

Inductor writes one Python module per compiled function. The module holds the
Triton source of each kernel and a `call(args)` function that allocates the
intermediate buffers and launches the kernels in order. `load_module` executes
that module unchanged, except that the object Inductor uses to compile and
launch kernels (AsyncCompile) is replaced by one that compiles each kernel with
the project's Vortex backend and launches it on timed SimX.

SimX allows one device lifetime per process, so every kernel launch runs in a
child process (this file with --launch). Buffers travel as .npy files.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


class Rejected(Exception):
    """The Vortex compiler refused the kernel with an explicit error."""


class VortexKernel:
    def __init__(self, session, name, source):
        self.session, self.name = session, name
        # Triton reads a kernel's source from its file, so the text Inductor
        # passed is written out exactly as received.
        self.path = session.directory/f'{name}.py'
        self.path.write_text(source)

    def run(self, *arguments, stream=None, **unused):
        import numpy as np
        import torch
        work = self.session.directory/f'launch{len(self.session.launches)}_{self.name}'
        work.mkdir(parents=True, exist_ok=True)
        spec, arrays = [], {}
        for index, value in enumerate(arguments):
            if isinstance(value, torch.Tensor):
                if not value.is_contiguous():
                    raise NotImplementedError('non-contiguous buffer')
                # Arguments that alias one buffer must stay one buffer on the device.
                key = value.data_ptr(), value.numel()
                if key not in arrays:
                    arrays[key] = len(arrays), value
                    np.save(work/f'buffer{arrays[key][0]}.npy', value.numpy())
                spec.append(dict(buffer=arrays[key][0]))
            else:
                spec.append(dict(scalar=int(value)))
        (work/'launch.json').write_text(json.dumps(dict(
            kernel=str(self.path), name=self.name, arguments=spec, xblock=self.session.xblock,
            extension=self.session.extension, output=str(work))))
        environment = dict(os.environ, TRITON_VORTEX_WORK=str(work/'compile'),
                           TRITON_CACHE_DIR=str(work/'triton_cache'))
        (work/'compile').mkdir(exist_ok=True)
        with (work/'child.log').open('w') as log:
            done = subprocess.run([sys.executable, str(HERE/'inductor_on_vortex.py'), '--launch', str(work/'launch.json')],
                                  env=environment, cwd=work, stdout=subprocess.PIPE, stderr=log, text=True, timeout=1800)
        lines = [line for line in done.stdout.splitlines() if line.startswith('{')]
        if not lines:
            raise RuntimeError(f'{self.name}: child failed, see {work}/child.log')
        result = json.loads(lines[-1])
        self.session.launches.append(result)
        if result['status'] == 'REJECTED':
            raise Rejected(f"{self.name}: {result['reason']}")
        for index, value in arrays.values():
            # reshape: a zero-dimensional buffer comes back as one element
            value.copy_(torch.from_numpy(np.load(work/f'buffer{index}.npy')).reshape(value.shape))


class Session:
    """Stands in for Inductor's AsyncCompile while one generated module is loaded."""
    def __init__(self, directory, xblock, extension=True):
        self.directory, self.xblock, self.extension = Path(directory), xblock, extension
        self.directory.mkdir(parents=True, exist_ok=True)
        self.launches = []

    def triton(self, kernel_name, source_code, device_str=None, **unused):
        return VortexKernel(self, kernel_name, source_code)

    def wait(self, scope):
        pass


def load_module(path, session):
    import torch._inductor.async_compile as async_compile
    original = async_compile.AsyncCompile
    async_compile.AsyncCompile = lambda: session
    try:
        spec = importlib.util.spec_from_file_location(Path(path).stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        async_compile.AsyncCompile = original
    return module


def launch(spec_path):
    """Child process: compile one kernel for Vortex and run it once."""
    import numpy as np
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from torch._inductor.runtime import triton_heuristics, triton_helpers
    sys.path.insert(0, str(HERE))
    import vortex_extension
    from backend.vortex.backend.driver import VortexDriver

    spec = json.loads(Path(spec_path).read_text())
    output = Path(spec['output'])
    recorded = {}

    # Inductor wraps each kernel in a decorator that autotunes and launches it
    # through PyTorch. This replacement only records the decorator's metadata,
    # so the @triton.jit function is exactly the one Inductor wrote.
    def record_only(**metadata):
        def decorator(function):
            recorded.update(metadata, function=function)
            return function
        return decorator

    for name in ['pointwise', 'reduction', 'persistent_reduction']:
        setattr(triton_heuristics, name, record_only)
    triton_helpers.set_driver_to_cpu = lambda: None
    module_spec = importlib.util.spec_from_file_location(spec['name'], spec['kernel'])
    module_spec.loader.exec_module(importlib.util.module_from_spec(module_spec))

    function = recorded['function']
    signature = dict(recorded['triton_meta']['signature'])
    result = dict(kernel=spec['name'], signature=signature, grid_type=recorded['inductor_meta']['grid_type'])

    def rejected(reason):
        result.update(status='REJECTED', reason=reason)
        print(json.dumps(result))

    # Inductor's call passes every parameter except the tuning constants, of
    # which the kernels handled here have only XBLOCK. A parameter can still be
    # a compile-time constant (xnumel is one when the output has one element).
    tuning = [name for name in signature if name in {'XBLOCK', 'YBLOCK', 'ZBLOCK', 'RBLOCK', 'R0_BLOCK'}]
    passed = [name for name in signature if name not in tuning]
    if not set(tuning) <= {'XBLOCK'} or result['grid_type'] != 'Grid1D' or len(passed) != len(spec['arguments']):
        return rejected(f'launcher handles 1-D grids with at most an XBLOCK constant; this kernel has '
                        f'{tuning} and {result["grid_type"]}')
    by_name = dict(zip(passed, spec['arguments']))
    xnumel = by_name['xnumel']['scalar']
    # As Inductor's tuner does, never use a block larger than the x dimension.
    xblock = min(spec['xblock'], 1 << (xnumel-1).bit_length())
    constants = {name: by_name[name]['scalar'] for name in passed if signature[name] == 'constexpr'}
    if tuning:
        constants['XBLOCK'] = xblock
    result['constants'] = constants
    if spec['extension']:
        vortex_extension.install()
    try:
        compiled = triton.compile(ASTSource(function, signature, constexprs=constants),
                                  target=GPUTarget('vortex', 'rv32', 4), options={})
    except NotImplementedError as error:
        return rejected(str(error))
    except Exception as error:
        # Raised by Triton's frontend before the Vortex lowering is reached.
        lines = [line for line in str(error).splitlines() if line.strip()]
        return rejected(f'Triton frontend: {type(error).__name__}: {lines[-1][:200] if lines else ""}')
    for stage, data in compiled.asm.items():
        path = output/f"{spec['name']}.{stage}"
        path.write_bytes(data) if isinstance(data, bytes) else path.write_text(data)

    buffers = {}
    values = []
    for name in passed:
        entry = by_name[name]
        if signature[name] == 'constexpr':
            continue
        if 'buffer' in entry:
            index = entry['buffer']
            if index not in buffers:
                buffers[index] = np.ascontiguousarray(np.load(output/f'buffer{index}.npy'))
            values.append(buffers[index])
        else:
            values.append(entry['scalar'])
    # Inductor's Grid1D: one program per XBLOCK elements of the x dimension.
    grid = (-(-xnumel//constants.get('XBLOCK', 1)),)
    performance = VortexDriver().launch(compiled, grid, values)
    for index, array in buffers.items():
        np.save(output/f'buffer{index}.npy', array)
    result.update(status='RAN', grid=grid, xnumel=xnumel, device_cycles=int(performance['device_cycles']))
    print(json.dumps(result))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--launch':
        launch(sys.argv[2])
    else:
        sys.exit('this file is a library; run run.py')
