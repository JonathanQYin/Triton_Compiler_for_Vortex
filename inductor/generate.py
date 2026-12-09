#!/usr/bin/env python3
"""Have TorchInductor compile one function from functions.py and keep its module.

    source env.sh && $python inductor/generate.py NAME

Inductor emits Triton only for GPU tensors. This machine has no GPU, so the
experimental `cpu_backend = "triton"` setting makes it emit Triton for CPU
tensors. Inductor also asks Triton for its active driver while generating code;
env.sh makes the Vortex driver of this repository that driver.

After writing the module, PyTorch tries to compile and launch the kernels
itself, for a "cpu" Triton target that does not exist here. That failure is
expected: this script only collects the generated module. run.py executes it
with the kernels compiled for Vortex.
"""
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
name = sys.argv[1]
cache = ROOT/'build/inductor_cache'/name
shutil.rmtree(cache, ignore_errors=True)
os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(cache)
if os.environ.get('TRITON_VORTEX') != '1':
    sys.exit('source env.sh first')

import torch
import torch._inductor.config as inductor
from torch._inductor.compile_fx import compile_fx

sys.path.insert(0, str(ROOT))
from functions import BY_NAME, make_inputs

inductor.cpu_backend = 'triton'
inductor.fx_graph_cache = False
inductor.compile_threads = 1
case = BY_NAME[name]
inputs = make_inputs(case)
orders = []


def recording_inductor(graph, example_inputs):
    # The generated call() takes the graph's inputs, whose order need not be the
    # order of the function's parameters. Record which parameter each one is.
    orders.append([next(i for i, value in enumerate(inputs) if value is example) for example in example_inputs])
    return compile_fx(graph, example_inputs)


try:
    torch.compile(case.function, backend=recording_inductor)(*inputs)
    print('PyTorch ran the compiled function itself (not expected here)')
except Exception as error:
    reason = [line for line in str(error).splitlines() if line.strip()][-1 if len(orders) != 1 else 1]
    print(f'PyTorch stopped after code generation, as expected: {reason[:160]}')

# Inductor embeds every kernel in the module that launches them, so the module
# alone is its complete output.
modules = [path for path in cache.rglob('*.py') if 'def call(args)' in path.read_text()]
if len(modules) != 1 or len(orders) != 1:
    sys.exit(f'expected one generated module and one graph, found {len(modules)} and {len(orders)}')
(HERE/'generated').mkdir(exist_ok=True)
# Inductor's output is kept as written, except for one comment: it records the
# absolute path of its cache file, which is made relative to the repository.
(HERE/'generated'/f'{name}_module.py').write_text(
    modules[0].read_text().replace(f'# kernel path: {ROOT}/', '# kernel path: '))
(HERE/'generated'/f'{name}.json').write_text(json.dumps(dict(
    name=name, input_order=orders[0], torch=torch.__version__), indent=1)+'\n')
print(f'saved inductor/generated/{name}_module.py')
