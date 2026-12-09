from dataclasses import asdict, dataclass
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from triton.backends.compiler import BaseBackend
from triton._C.libtriton import ir, passes

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from backend.vortex.lowering import Lowerer


@dataclass(frozen=True)
class VortexOptions:
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 1
    cluster_dims: tuple = (1, 1, 1)
    debug: bool = False
    sanitize_overflow: bool = False
    enable_fp_fusion: bool = True
    supported_fp8_dtypes: tuple = ()
    allowed_dot_input_precisions: tuple = ('ieee',)
    default_dot_input_precision: str = 'ieee'
    max_num_imprecise_acc_default: int = 0
    enable_wgmma: bool = False
    enable_dxa: bool = False
    reuse_local_buffers: bool = False
    enable_fast_math: bool = False
    pack_dot_b: bool = False
    direct_b_views: bool = False
    relax_readonly_sync: bool = False
    wgmma_nrc: int = 8
    promote_launch_args: bool = False
    direct_dot_a: bool = False
    reuse_pointwise_state: bool = False
    repack_kmajor_b: bool = False
    inline_fp16_casts: bool = False
    specialize_exp_range: bool = False
    stream_outer_a: bool = False
    pipeline_first_load_only: bool = False
    paired_b_loads: bool = False
    direct_b_loads: bool = False
    paired_fp16_loads: bool = False

    def hash(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


class VortexBackend(BaseBackend):
    @staticmethod
    def supports_target(target):
        return target.backend == 'vortex' and target.arch == 'rv32' and target.warp_size == 4

    def __init__(self, target):
        super().__init__(target)
        self.binary_ext = 'vxbin'

    def hash(self):
        digest = hashlib.sha256()
        for path in sorted(path for path in (PROJECT/'backend/vortex').rglob('*')
                           if path.suffix in {'.py', '.h'}):
            digest.update(path.read_bytes())
        digest.update((PROJECT/'environment.lock').read_bytes())
        return digest.hexdigest()

    def parse_options(self, options):
        unknown = set(options)-set(VortexOptions.__dataclass_fields__)
        if unknown: raise ValueError(f'unknown Vortex options: {unknown}')
        result = VortexOptions(**{key: value for key, value in options.items() if value is not None})
        if result.num_warps not in {1, 2, 4, 8, 16} or result.num_ctas != 1:
            raise ValueError('unsupported CTA configuration')
        if result.enable_dxa and not result.enable_wgmma:
            raise ValueError('DXA currently requires the tensor path')
        if result.num_stages not in {1, 2}:
            raise ValueError('only serial and two-stage DXA schedules are supported')
        if result.num_stages == 2 and not (result.enable_dxa and result.reuse_local_buffers):
            raise ValueError('two-stage scheduling requires DXA and local buffer reuse')
        if result.pack_dot_b and not result.enable_wgmma:
            raise ValueError('B packing requires the tensor path')
        if result.direct_dot_a and not result.enable_wgmma:
            raise ValueError('direct A fragments require the tensor path')
        if result.stream_outer_a and not result.enable_wgmma:
            raise ValueError('outer A streaming requires the tensor path')
        if result.pipeline_first_load_only and result.num_stages != 2:
            raise ValueError('first-load pipelining requires two-stage scheduling')
        if result.paired_b_loads and not result.pack_dot_b:
            raise ValueError('paired B reads require packed B lowering')
        if result.direct_b_loads and not result.enable_wgmma:
            raise ValueError('direct B loads require the tensor path')
        if result.repack_kmajor_b and not result.enable_wgmma:
            raise ValueError('B layout packing requires the tensor path')
        if result.wgmma_nrc not in {8, 16}:
            raise ValueError('supported WGMMA accumulator register counts are 8 and 16')
        return result

    def pack_metadata(self, metadata):
        return metadata.num_warps, metadata.shared, metadata.block_threads

    def load_dialects(self, context):
        pass

    def get_module_map(self):
        return {}

    def get_codegen_implementation(self, options):
        return {'min_dot_size': lambda left, right: (1, 1, 1)}

    @staticmethod
    def make_ttir(module, metadata):
        manager = ir.pass_manager(module.context)
        passes.common.add_inliner(manager)
        passes.common.add_canonicalizer(manager)
        passes.common.add_cse(manager)
        passes.common.add_symbol_dce(manager)
        manager.run(module)
        return module

    @staticmethod
    def make_cpp(module, metadata, options):
        lowering = Lowerer(str(module), options.num_warps, options.enable_wgmma,
                           options.enable_dxa, options.reuse_local_buffers, options.enable_fast_math,
                           options.pack_dot_b, options.num_stages,
                           options.direct_b_views, options.relax_readonly_sync, options.wgmma_nrc,
                           options.promote_launch_args, options.direct_dot_a,
                           options.reuse_pointwise_state, options.repack_kmajor_b,
                           options.inline_fp16_casts, options.specialize_exp_range,
                           options.stream_outer_a, options.pipeline_first_load_only, options.paired_b_loads,
                           options.direct_b_loads, options.paired_fp16_loads)
        source = lowering.lower()
        metadata.update(lowering.metadata)
        return source

    @staticmethod
    def paths():
        build = Path(os.environ['TRITON_VORTEX_BUILD']).resolve()
        # TRITON_VORTEX_LOCAL=1 lifts the cluster-only path rule for a workstation build.
        local = os.environ.get('TRITON_VORTEX_LOCAL') == '1'
        scratch = os.environ.get('TRITON_VORTEX_SCRATCH', '/scratch/triton-vortex').rstrip('/')+'/'
        if not local and not str(build).startswith(scratch):
            raise ValueError('Vortex builds must live in project scratch')
        config = (build/'config.mk').read_text()
        match = re.search(r'^VORTEX_HOME \?= (.+)$', config, re.MULTILINE)
        source = Path(match[1])
        tools = Path(os.environ.get('TRITON_VORTEX_TOOLS', Path.home()/'tools/vortex'))
        return build, source, tools

    @classmethod
    def flags(cls):
        build, source, tools = cls.paths()
        hardware = json.loads((PROJECT/'experiments/configs/vortex.json').read_text())
        configs = shlex.split(hardware['variants']['tensor_dxa']['resolved_flags'])
        return [
            '--target=riscv32-unknown-elf', '-march=rv32imaf', '-mabi=ilp32f',
            f'--sysroot={tools}/riscv32-gnu-toolchain/riscv32-unknown-elf',
            f'--gcc-toolchain={tools}/riscv32-gnu-toolchain',
            '-Xclang', '-target-feature', '-Xclang', '+xvortex',
            '-Xclang', '-target-feature', '-Xclang', '+zicond',
            '-mllvm', '-disable-loop-idiom-all', '-O3', '-mcmodel=medany',
            '-fno-rtti', '-fno-exceptions', '-nostdlib', '-fdata-sections', '-ffunction-sections',
            '-Wall', '-Wextra', '-Werror', '-Wno-unused-command-line-argument',
            f'-I{source}/sw/kernel/include', f'-I{source}/sw/common',
            f'-I{build}/sw', f'-I{build}/hw', '-D__VORTEX__', '-DNDEBUG', *configs]

    @classmethod
    def run_tool(cls, command, directory):
        with (directory/'commands.jsonl').open('a') as log:
            log.write(json.dumps(command)+'\n')
        result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
        with (directory/'tools.log').open('a') as log:
            log.write(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError(f'Vortex tool failed ({result.returncode}), artifacts: {directory}\n{result.stderr}')
        return result.stdout

    @classmethod
    def make_llir(cls, source_text, metadata):
        work = Path(os.environ['TRITON_VORTEX_WORK']).resolve()
        work.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix='compile_', dir=work))
        metadata['artifact_directory'] = str(directory)
        source = directory/'kernel.cpp'
        source.write_text(source_text)
        if 'fp32_math.h' in source_text:
            (directory/'fp32_math.h').write_bytes((PROJECT/'backend/vortex/runtime/fp32_math.h').read_bytes())
        if 'b_pack.h' in source_text:
            (directory/'b_pack.h').write_bytes((PROJECT/'backend/vortex/runtime/b_pack.h').read_bytes())
        if 'fp16_round.h' in source_text:
            (directory/'fp16_round.h').write_bytes((PROJECT/'backend/vortex/runtime/fp16_round.h').read_bytes())
        _, _, tools = cls.paths()
        cls.run_tool([str(tools/'llvm-vortex/bin/clang++'), *cls.flags(), '-std=c++17',
                      '-ffp-contract='+('fast' if metadata['enable_fp_fusion'] else 'off'),
                      '-S', '-emit-llvm', str(source), '-o', 'kernel.ll'], directory)
        return (directory/'kernel.ll').read_text()

    @classmethod
    def make_asm(cls, llvm_text, metadata):
        directory = Path(metadata['artifact_directory'])
        (directory/'kernel.ll').write_text(llvm_text)
        _, _, tools = cls.paths()
        cls.run_tool([str(tools/'llvm-vortex/bin/clang++'), *cls.flags(), '-S', '-x', 'ir',
                      'kernel.ll', '-o', 'kernel.s'], directory)
        return (directory/'kernel.s').read_text()

    @classmethod
    def make_binary(cls, assembly, metadata):
        directory = Path(metadata['artifact_directory'])
        (directory/'kernel.s').write_text(assembly)
        build, source, tools = cls.paths()
        clang = str(tools/'llvm-vortex/bin/clang++')
        flags = cls.flags()
        cls.run_tool([clang, *flags, '-c', 'kernel.s', '-o', 'kernel.o'], directory)
        startup = str(source/'sw/kernel/src/vx_start.S')
        cls.run_tool([clang, *flags, '-DKMU_ENABLE', '-DNEED_GP', '-DNEED_TLS', '-DNEED_INITFINI',
                      '-c', startup, '-o', 'startup.o'], directory)
        libs = [str(build/'sw/kernel/libvortex2.a'), f'-L{tools}/libc32/lib', '-lm', '-lc',
                str(tools/'libcrt32/lib/baremetal/libclang_rt.builtins-riscv32.a')]
        linker = ['-Wl,-Bstatic,--gc-sections,-T,'+str(source/'sw/kernel/scripts/link32.ld')+',--defsym=STARTUP_ADDR=0x80000000']
        cls.run_tool([clang, *flags, 'startup.o', 'kernel.o', *linker, *libs, '-o', 'initial.elf'], directory)
        startup_flags = cls.run_tool([str(source/'sw/kernel/scripts/kernel_startup.sh'),
                                      str(tools/'llvm-vortex/bin/llvm-objdump'), 'initial.elf'], directory)
        cls.run_tool([clang, *flags, '-DKMU_ENABLE', *shlex.split(startup_flags),
                      '-c', startup, '-o', 'startup.o'], directory)
        cls.run_tool([clang, *flags, 'startup.o', 'kernel.o', *linker, *libs, '-o', 'kernel.elf'], directory)
        cls.run_tool(['env', f'OBJCOPY={tools}/llvm-vortex/bin/llvm-objcopy',
                      str(source/'sw/kernel/scripts/vxbin.py'), 'kernel.elf', 'kernel.vxbin'], directory)
        dump = cls.run_tool([str(tools/'llvm-vortex/bin/llvm-objdump'), '-D', 'kernel.elf'], directory)
        (directory/'kernel.dump').write_text(dump)
        return (directory/'kernel.vxbin').read_bytes()

    def add_stages(self, stages, options):
        stages['ttir'] = self.make_ttir
        stages['vxcpp'] = lambda module, metadata: self.make_cpp(module, metadata, options)
        stages['llir'] = self.make_llir
        stages['asm'] = self.make_asm
        stages['vxbin'] = self.make_binary
