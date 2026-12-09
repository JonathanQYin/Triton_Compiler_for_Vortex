"""Time one cold Triton-to-Vortex compilation, stage by stage. No simulation.

Usage (after `source scripts/local_env.sh`):
    $python scripts/compile_time/measure.py gemm|attention_d64|attention_d128 CACHE_DIR
Each call compiles one kernel with the options of the reported T2 runs, into an empty
Triton cache, and appends one record to experiments/local/compile_time/records.jsonl.
"""
import json
import os
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
case, cache = sys.argv[1], Path(sys.argv[2]).resolve()
if cache.exists() and any(cache.iterdir()):
    raise SystemExit('the cache directory must be empty: this measures a cold compilation')
os.environ['TRITON_CACHE_DIR'] = str(cache)
os.environ['TRITON_VORTEX_WORK'] = str(cache.parent/(cache.name+'_work'))

import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from backend.vortex.backend.driver import VortexDriver  # noqa: F401  (registers the target as the worker does)
from kernels.attention import attention_transposed
from kernels.gemm import gemm

COMMON = dict(enable_wgmma=True, enable_dxa=True, num_stages=1, reuse_local_buffers=True,
              promote_launch_args=True, direct_dot_a=True, reuse_pointwise_state=True,
              inline_fp16_casts=True, specialize_exp_range=True)
ATTENTION = dict(COMMON, direct_b_views=True, relax_readonly_sync=True, wgmma_nrc=16, enable_fast_math=True)
ATTENTION_SIGNATURE = dict(q='*fp16', k='*fp16', v='*fp16', output='*fp32', S='constexpr', D='constexpr',
                           HEADS='constexpr', BM='constexpr', BN='constexpr', BO='constexpr')
CASES = dict(
    gemm=(gemm, dict(a='*fp16', b='*fp16', c='*fp32', M='i32', N='i32', K='i32',
                     BM='constexpr', BN='constexpr', BK='constexpr'),
          dict(BM=16, BN=8, BK=64), dict(COMMON, wgmma_nrc=8)),
    attention_d64=(attention_transposed, ATTENTION_SIGNATURE,
                   dict(S=256, D=64, HEADS=8, BM=16, BN=32, BO=64), ATTENTION),
    attention_d128=(attention_transposed, ATTENTION_SIGNATURE,
                    dict(S=256, D=128, HEADS=8, BM=16, BN=8, BO=128), ATTENTION),
)
function, signature, constants, options = CASES[case]

stage_seconds = {}
compiler = backends['vortex'].compiler
original = compiler.add_stages


def add_timed_stages(self, stages, stage_options):
    original(self, stages, stage_options)
    for name, stage in list(stages.items()):
        def timed(module, metadata, stage=stage, name=name):
            started = time.perf_counter()
            result = stage(module, metadata)
            stage_seconds[name] = time.perf_counter()-started
            return result
        stages[name] = timed


compiler.add_stages = add_timed_stages
started = time.perf_counter()
compiled = triton.compile(ASTSource(function, signature, constexprs=constants),
                          target=GPUTarget('vortex', 'rv32', 4), options=options)
total = time.perf_counter()-started
if set(stage_seconds) != {'ttir', 'vxcpp', 'llir', 'asm', 'vxbin'}:
    raise SystemExit(f'not a cold compilation: stages run were {sorted(stage_seconds)}')
record = dict(
    case=case, constants=constants, options=options, total_ms=round(total*1000, 1),
    frontend_ms=round((total-sum(stage_seconds.values()))*1000, 1),
    stage_ms={name: round(seconds*1000, 1) for name, seconds in stage_seconds.items()},
    ttir_lines=len(compiled.asm['ttir'].splitlines()), cpp_lines=len(compiled.asm['vxcpp'].splitlines()),
    binary_bytes=len(compiled.kernel), shared_bytes=compiled.metadata.shared,
    triton_version=triton.__version__, node=os.uname().nodename, time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
output = PROJECT/'experiments/local/compile_time/records.jsonl'
output.parent.mkdir(parents=True, exist_ok=True)
with output.open('a') as log:
    log.write(json.dumps(record)+'\n')
print(json.dumps(record))
