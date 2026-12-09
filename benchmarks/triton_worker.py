"""One isolated Triton compilation/device execution for the common runner."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from backend.vortex.backend.driver import VortexDriver
from backend.vortex.binary import wgmma_instructions
from kernels.gemm import gemm
from kernels.attention import attention, attention_transposed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case-json', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--implementation', choices=['triton_t0', 'triton_t1', 'triton_t2', 'triton_t3'], required=True)
    parser.add_argument('--attention-config', choices=['split32', 'full', 'full_fast'], default='full_fast')
    parser.add_argument('--gemm-bk', type=int, default=16)
    parser.add_argument('--reuse-local-buffers', action='store_true')
    parser.add_argument('--pack-dot-b', action='store_true')
    parser.add_argument('--direct-b-views', action='store_true')
    parser.add_argument('--relax-readonly-sync', action='store_true')
    parser.add_argument('--attention-layout', choices=['legacy', 'k_major'], default='legacy')
    parser.add_argument('--attention-bn', type=int, default=8)
    parser.add_argument('--attention-bo', type=int, default=0)
    parser.add_argument('--wgmma-nrc', type=int, choices=[8, 16], default=8)
    parser.add_argument('--promote-launch-args', action='store_true')
    parser.add_argument('--direct-dot-a', action='store_true')
    parser.add_argument('--reuse-pointwise-state', action='store_true')
    parser.add_argument('--repack-kmajor-b', action='store_true')
    parser.add_argument('--inline-fp16-casts', action='store_true')
    parser.add_argument('--specialize-exp-range', action='store_true')
    parser.add_argument('--stream-outer-a', action='store_true')
    parser.add_argument('--pipeline-first-load-only', action='store_true')
    parser.add_argument('--paired-b-loads', action='store_true')
    parser.add_argument('--direct-b-loads', action='store_true')
    parser.add_argument('--paired-fp16-loads', action='store_true')
    args = parser.parse_args()
    case = json.loads(args.case_json.read_text())
    workload, shape = case['workload'], case['shape']
    if workload == 'gemm':
        m, n, k = (shape[key] for key in ['M', 'N', 'K'])
        a = np.fromfile(args.work/'a.bin', dtype='<f2').reshape(m, k)
        b = np.fromfile(args.work/'b.bin', dtype='<f2').reshape(k, n)
        c = np.full((m, n), np.nan, dtype=np.float32)
        function = gemm
        signature = dict(a='*fp16', b='*fp16', c='*fp32', M='i32', N='i32', K='i32',
                         BM='constexpr', BN='constexpr', BK='constexpr')
        constants, tile = dict(BM=16, BN=8, BK=args.gemm_bk), dict(BM=16, BN=8, BK=args.gemm_bk)
        grid, arguments = ((m+15)//16, (n+7)//8), [a, b, c, m, n, k]
        key_tiles = math.ceil(m/16)*math.ceil(n/8)*math.ceil(k/args.gemm_bk)
        expected_tcu = key_tiles*(args.gemm_bk//8)*4*16
        expected_dxa = key_tiles*2
    else:
        batch, heads, sequence, dimension = (shape[key] for key in ['B', 'H', 'S', 'D'])
        arrays = [np.fromfile(args.work/f'{name}.bin', dtype='<f2').reshape(batch, heads, sequence, dimension)
                  for name in ['q', 'k', 'v']]
        c = np.full(arrays[0].shape, np.nan, dtype=np.float32)
        function = attention_transposed if args.attention_layout == 'k_major' else attention
        signature = dict(q='*fp16', k='*fp16', v='*fp16', output='*fp32',
                         S='constexpr', D='constexpr', HEADS='constexpr',
                         BM='constexpr', BN='constexpr', BO='constexpr')
        output_width = args.attention_bo or (32 if args.attention_config == 'split32' else dimension)
        key_width = args.attention_bn
        constants = dict(S=sequence, D=dimension, HEADS=batch*heads, BM=16, BN=key_width, BO=output_width)
        tile = dict(BM=16, BN=key_width, BO=output_width)
        query_tiles, output_tiles = math.ceil(sequence/16), math.ceil(dimension/output_width)
        grid, arguments = (query_tiles, batch*heads, output_tiles), [*arrays, c]
        key_tiles = sum(math.ceil(min((i+1)*16, sequence)/key_width) for i in range(query_tiles))
        expected_tcu = 64*((key_width//8)*(dimension//8)+(key_width//8)*(output_width//8))*batch*heads*output_tiles*key_tiles
        expected_dxa = batch*heads*output_tiles*((0 if args.stream_outer_a else query_tiles)
                        +(2 if args.attention_layout == 'k_major' else 1)*key_tiles)
    options = dict(enable_wgmma=args.implementation != 'triton_t0',
                   enable_dxa=args.implementation in {'triton_t2', 'triton_t3'},
                   num_stages=2 if args.implementation == 'triton_t3' else 1,
                   reuse_local_buffers=args.reuse_local_buffers or args.implementation == 'triton_t3', pack_dot_b=args.pack_dot_b,
                   direct_b_views=args.direct_b_views, relax_readonly_sync=args.relax_readonly_sync,
                   wgmma_nrc=args.wgmma_nrc, promote_launch_args=args.promote_launch_args,
                   direct_dot_a=args.direct_dot_a, reuse_pointwise_state=args.reuse_pointwise_state,
                   repack_kmajor_b=args.repack_kmajor_b, inline_fp16_casts=args.inline_fp16_casts,
                   specialize_exp_range=args.specialize_exp_range, stream_outer_a=args.stream_outer_a,
                   pipeline_first_load_only=args.pipeline_first_load_only, paired_b_loads=args.paired_b_loads,
                   direct_b_loads=args.direct_b_loads, paired_fp16_loads=args.paired_fp16_loads)
    if workload == 'attention':
        options.update(reuse_local_buffers=args.attention_config != 'split32' or args.implementation == 'triton_t3',
                       enable_fast_math=args.attention_config == 'full_fast')
    started = time.monotonic()
    compiled = triton.compile(ASTSource(function, signature, constexprs=constants),
                              target=GPUTarget('vortex', 'rv32', 4), options=options)
    metrics = dict(compile_time_ms=(time.monotonic()-started)*1000,
                   code_size_bytes=len(compiled.kernel), compilation_hash=compiled.hash,
                   shared_bytes=compiled.metadata.shared, tile=tile,
                   warp_count=4, cache_policy='shared_within_slurm_job',
                   cache_directory=os.environ.get('TRITON_CACHE_DIR'))
    metrics['compiler_options'] = options
    metrics['direct_a_sites'] = compiled.metadata.direct_a_sites
    metrics['direct_a_full_sites'] = compiled.metadata.direct_a_full_sites
    metrics['cached_pointwise_values'] = compiled.metadata.cached_pointwise_values
    metrics['reused_pointwise_buffers'] = compiled.metadata.reused_pointwise_buffers
    metrics['elided_loop_yields'] = compiled.metadata.elided_loop_yields
    metrics['repacked_b_tiles'] = compiled.metadata.repacked_b_tiles
    metrics['inline_fp16_sites'] = compiled.metadata.inline_fp16_sites
    metrics['specialized_exp_sites'] = compiled.metadata.specialized_exp_sites
    metrics['streamed_outer_a_sites'] = compiled.metadata.streamed_outer_a_sites
    metrics['outer_a_region_safe'] = compiled.metadata.outer_a_region_safe
    metrics['paired_b_sites'] = compiled.metadata.paired_b_sites
    metrics['direct_b_load_sites'] = compiled.metadata.direct_b_load_sites
    metrics['paired_fp16_sites'] = compiled.metadata.paired_fp16_sites
    if workload == 'attention' and args.stream_outer_a and compiled.metadata.streamed_outer_a_sites != 1:
        raise RuntimeError('attention requested outer Q streaming but its proof did not match')
    for extension, value in compiled.asm.items():
        output = args.logs/f'{workload}.{extension}'
        if isinstance(value, bytes): output.write_bytes(value)
        else: output.write_text(value)
    artifacts = Path(compiled.metadata.artifact_directory)
    for name in ['kernel.elf', 'kernel.dump', 'commands.jsonl', 'tools.log', 'fp32_math.h', 'b_pack.h', 'fp16_round.h']:
        if (artifacts/name).exists(): shutil.copy2(artifacts/name, args.logs/name)
    metadata = compiled.metadata._asdict()
    metadata['target'] = vars(metadata['target'])
    (args.logs/'compiled_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    if args.implementation == 'triton_t3' and not compiled.metadata.pipelined_loops:
        raise RuntimeError('T3 requested but compiler produced no staged loop')
    metrics['pipelined_loops'] = compiled.metadata.pipelined_loops
    if options['enable_wgmma']:
        encoded = wgmma_instructions((args.logs/'kernel.elf').read_bytes())
        if not encoded: raise RuntimeError('T1 binary has no WGMMA instructions')
        metrics['wgmma_static_instructions'] = len(encoded)
        metrics['wgmma_formats'] = compiled.metadata.wgmma_formats
        expected_formats = {0 if f['nrc'] == 8 else 2 for f in compiled.metadata.wgmma_formats}
        if {word['flags'] & 6 for word in encoded} != expected_formats:
            raise RuntimeError('encoded accumulator widths disagree with lowering metadata')
        metrics['expected_tcu_retired_uops'] = expected_tcu
    path = args.logs/'worker_metrics.json'
    path.write_text(json.dumps(metrics, indent=2)+'\n')
    # The parent owns the process deadline and kills the whole simulator group.
    os.environ['TRITON_VORTEX_EVENT_TIMEOUT_NS'] = str((1 << 64)-1)
    measured = VortexDriver().launch(compiled, grid, arguments)
    metrics.update(measured)
    if options['enable_wgmma'] and measured['tcu_retired_uops'] != metrics['expected_tcu_retired_uops']:
        raise RuntimeError(f'TCU counter disagrees with tile expansion: {metrics}')
    if not options['enable_wgmma'] and measured['tcu_retired_uops'] != 0:
        raise RuntimeError('T0 unexpectedly executed tensor instructions')
    expected_descriptors = (3 if workload == 'attention' and args.attention_layout == 'k_major' else 2)
    expected_descriptors -= int(workload == 'attention' and args.stream_outer_a)
    if options['enable_dxa'] and len(compiled.metadata.dxa_descriptors) != expected_descriptors:
        raise RuntimeError('DXA descriptor count disagrees with the selected schedule')
    expected_dxa = expected_dxa if options['enable_dxa'] else 0
    metrics['expected_dxa_transfers'] = expected_dxa
    if measured['dxa_transfers'] != expected_dxa:
        raise RuntimeError(f'DXA counter disagrees with tile expansion: {metrics}')
    c.tofile(args.work/'output.bin')
    path.write_text(json.dumps(metrics, indent=2)+'\n')
    measurement = {key: metrics[key] for key in ['device_cycles', 'retired_instructions', 'tcu_retired_uops',
                                               'lsu_retired_traces', 'dxa_transfers', 'dxa_gmem_reads', 'dxa_lmem_writes',
                                               'dxa_gmem_latency_cycles', 'dxa_noslot_stall_cycles', 'sched_idle_cycles',
                                               'active_warp_cycles', 'stalled_warp_cycles', 'issued_warp_cycles',
                                               'tcu_dispatch_stall_cycles', 'tcu_tbuf_stall_cycles']}
    measurement['simulator_wall_time_ms'] = metrics['driver_wall_time_ms']
    print('MEASUREMENT '+json.dumps(measurement), flush=True)


if __name__ == '__main__':
    main()
