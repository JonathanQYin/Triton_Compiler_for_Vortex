#!/usr/bin/env python3
"""Execute fixed cases, preserving timeouts and numerical failures as records."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT/'scripts'))
from baselines.cpu.reference import make_inputs, gemm_reference, attention_reference
from baselines.cpu.correctness import compare
from benchmarks.parse_perf import parse_measurement
from record_p0 import append
from benchmarks.records import load_records


def source_hash():
    digest = hashlib.sha256()
    for directory in ['baselines', 'benchmarks', 'backend', 'kernels']:
        for path in sorted((PROJECT/directory).rglob('*')):
            if path.is_file() and (path.suffix in {'.py', '.cpp', '.h', '.json'} or path.name == 'Makefile'):
                digest.update(str(path.relative_to(PROJECT)).encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def run_process(command, cwd, log, timeout):
    started = time.monotonic()
    with log.open('w') as output:
        process = subprocess.Popen(command, cwd=cwd, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
            status = 'OK' if code == 0 else 'FAIL'
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code, status = None, 'TIMEOUT'
    return status, code, (time.monotonic()-started)*1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--pattern', default='random',
                        choices=['random', 'zeros', 'structured', 'constant', 'wide', 'peaked', 'extreme'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--implementation', default='auto',
                        choices=['auto', 'native_unfused', 'native_unfused_tcu', 'native_wgmma_dxa',
                                 'native_wgmma_dxa_k64', 'native_unfused_tcu_fastexp', 'native_unfused_tcu_fastmath',
                                 'triton_t0', 'triton_t1', 'triton_t2', 'triton_t3'])
    parser.add_argument('--phase', default='P1')
    parser.add_argument('--simulation-mode', choices=['timed', 'functional'], default='timed')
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
    tuning = dict(gemm_bk=args.gemm_bk, reuse_local_buffers=args.reuse_local_buffers, pack_dot_b=args.pack_dot_b,
                  direct_b_views=args.direct_b_views, relax_readonly_sync=args.relax_readonly_sync,
                  attention_layout=args.attention_layout, attention_bn=args.attention_bn, attention_bo=args.attention_bo,
                  wgmma_nrc=args.wgmma_nrc, promote_launch_args=args.promote_launch_args,
                  direct_dot_a=args.direct_dot_a, reuse_pointwise_state=args.reuse_pointwise_state,
                  repack_kmajor_b=args.repack_kmajor_b, inline_fp16_casts=args.inline_fp16_casts,
                  specialize_exp_range=args.specialize_exp_range, stream_outer_a=args.stream_outer_a,
                  pipeline_first_load_only=args.pipeline_first_load_only, paired_b_loads=args.paired_b_loads,
                  direct_b_loads=args.direct_b_loads, paired_fp16_loads=args.paired_fp16_loads)
    node = socket.gethostname().split('.')[0]
    local = os.environ.get('TRITON_VORTEX_LOCAL') == '1'
    if not local and node not in {f'c0{i}' for i in range(6)}:
        parser.error('benchmark execution requires c00–c05')
    scratch = args.scratch.resolve()
    if not local and not scratch.is_relative_to(Path(os.environ.get('TRITON_VORTEX_SCRATCH', '/scratch/triton-vortex'))):
        parser.error('scratch must be a directory owned by this project')
    if args.timeout <= 0 or args.repeats < 1 or args.warmup < 0:
        parser.error('invalid timeout/repetition count')
    scratch.mkdir(parents=True, exist_ok=True)
    functional_build = '-DSIMX_FUNCTIONAL' in (args.build/'sw/runtime/simx_rt_config.stamp').read_text()
    if functional_build != (args.simulation_mode == 'functional'):
        parser.error('simulation mode disagrees with the selected runtime build')
    os.environ['TRITON_VORTEX_SIMULATION'] = args.simulation_mode
    lock = json.loads((PROJECT/'environment.lock').read_text())
    hardware = json.loads((PROJECT/'experiments/configs/vortex.json').read_text())
    hardware_hash = hardware['variants']['tensor_dxa']['sha256']
    revision = subprocess.check_output(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], text=True).strip()
    digest = source_hash()
    cases = []
    for name in ['gemm', 'attention']:
        cases.extend(json.loads((PROJECT/f'benchmarks/cases/{name}.json').read_text())['cases'])
    selected = set(args.case or [c['id'] for c in cases if not c.get('retired', False)])
    if selected - {c['id'] for c in cases}:
        parser.error('unknown case: '+str(selected - {c['id'] for c in cases}))
    previous = []
    # Workstation runs keep their own evidence tree and native registry so the
    # archived cluster ledger is never appended to or overwritten.
    evidence = Path(os.environ.get('TRITON_VORTEX_EVIDENCE', PROJECT/'experiments')).resolve()
    registry_path = Path(os.environ.get('TRITON_VORTEX_NATIVE_REGISTRY',
                                        PROJECT/'experiments/configs/native_artifacts.json'))
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    results_path = evidence/'results.jsonl'
    if results_path.exists():
        previous = load_records(results_path)
    for case in cases:
        if case['id'] not in selected:
            continue
        implementation = args.implementation
        if implementation == 'auto':
            implementation = 'native_wgmma_dxa' if case['workload'] == 'gemm' else 'native_unfused'
        for repeat in range(-args.warmup, args.repeats):
            key = json.dumps([args.phase, args.simulation_mode, args.attention_config, tuning, case['id'], implementation, args.pattern, args.seed, repeat, hardware_hash, digest])
            if args.resume and any(r.get('resume_key') == key and r['status'] in {'PASS', 'UNSUPPORTED'}
                                   for r in previous):
                continue
            stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            run_id = f'{case["id"]}_{stamp}_{uuid.uuid4().hex[:8]}'
            logs = evidence/'runs'/args.phase/run_id
            logs.mkdir(parents=True)
            work = scratch/run_id
            work.mkdir()
            workload, shape = case['workload'], case['shape']
            target = 'attention_tcu' if implementation.startswith('native_unfused_tcu') else workload
            binary_dir = args.build/'tests/regression'/f'project_{target}'
            executable = binary_dir/f'native_{target}'
            artifact = registry.get(implementation)
            if artifact:
                binary_dir = Path(artifact['directory'])
                executable = binary_dir/artifact['executable']
            record = {'run_id': run_id, 'phase': args.phase, 'case_id': case['id'],
                'workload': workload, 'shape': shape, 'dtype': 'fp16_accfp32',
                'implementation': implementation,
                'layout': 'row_major' if workload == 'gemm' else 'BHSD',
                'algorithm': 'gemm' if workload == 'gemm' else ('streaming_online' if implementation.startswith('triton') else 'unfused'),
                'attention_config': args.attention_config if workload == 'attention' and implementation.startswith('triton') else None,
                'intermediate_precision': ({'scores': 'fp32', 'probabilities': 'fp16' if target == 'attention_tcu' or implementation.startswith('triton') else 'fp32'}
                                           if workload == 'attention' else {}),
                'requested_timeout_seconds': args.timeout, 'tuning': tuning,
                'seed': args.seed, 'pattern': args.pattern, 'repeat': repeat, 'warmup': repeat < 0,
                'simulator': 'simx_'+args.simulation_mode, 'vortex_commit': lock['vortex']['commit'],
                'triton_commit': lock['triton']['commit'], 'backend_commit': revision,
                'source_sha256': digest, 'hw_config_hash': hardware_hash,
                'node': node, 'job_id': os.environ.get('SLURM_JOB_ID'), 'resume_key': key,
                'host_resources': {'requested_cpus': os.environ.get('SLURM_CPUS_PER_TASK'),
                    'requested_memory_mb': os.environ.get('SLURM_MEM_PER_NODE'),
                    'affinity': sorted(os.sched_getaffinity(0)),
                    'array_job_id': os.environ.get('SLURM_ARRAY_JOB_ID'),
                    'array_task_id': os.environ.get('SLURM_ARRAY_TASK_ID'),
                    'simx_flags_sha256': hashlib.sha256((args.build/'sw/runtime/simx_config.stamp').read_bytes()).hexdigest()},
                'status': 'NOT_RUN', 'correctness': {'max_abs_error': None, 'max_rel_error': None, 'nrmse': None},
                'performance': {'device_cycles': None, 'retired_instructions': None,
                                'tcu_utilization': None, 'dxa_utilization': None,
                                'compile_time_ms': None, 'simulator_wall_time_ms': None},
                'artifacts': {'log': str(logs/'run.log'), 'binary': None if implementation.startswith('triton') else str(binary_dir/'kernel.vxbin')}}
            if artifact:
                record['native_build'] = artifact
            try:
                if ((workload == 'gemm' and implementation not in {'native_wgmma_dxa', 'native_wgmma_dxa_k64', 'triton_t0', 'triton_t1', 'triton_t2', 'triton_t3'})
                        or (workload == 'attention' and implementation.startswith('native_wgmma_dxa'))):
                    record.update(status='UNSUPPORTED', reason='implementation does not implement this workload')
                elif workload == 'gemm' and implementation == 'native_wgmma_dxa_k64' and (shape['M'] % 64 or shape['N'] % 8 or shape['K'] % 64):
                    record.update(status='UNSUPPORTED', reason='deep-tile multicast requires M%64=N%8=K%64=0')
                elif workload == 'gemm' and implementation == 'native_wgmma_dxa' and (shape['M'] % 64 or shape['N'] % 8 or shape['K'] % 8):
                    record.update(status='UNSUPPORTED', reason='upstream multicast requires M%64=N%8=K%8=0')
                else:
                    inputs = make_inputs(workload, shape, args.seed, args.pattern)
                    for name, values in inputs.items():
                        values.tofile(work/f'{name}.bin')
                    reference_start = time.monotonic()
                    reference = (gemm_reference(inputs['a'], inputs['b']) if workload == 'gemm'
                                 else attention_reference(inputs['q'], inputs['k'], inputs['v']))
                    record['reference_wall_time_ms'] = (time.monotonic()-reference_start)*1000
                    dims = [shape[k] for k in (['M', 'N', 'K'] if workload == 'gemm' else ['B', 'H', 'S', 'D'])]
                    if implementation.startswith('triton'):
                        (work/'case.json').write_text(json.dumps(case))
                        command = [sys.executable, str(PROJECT/'benchmarks/triton_worker.py'),
                                   '--case-json', str(work/'case.json'), '--work', str(work),
                                   '--logs', str(logs), '--implementation', implementation,
                                   '--attention-config', args.attention_config, '--gemm-bk', str(args.gemm_bk)]
                        if args.reuse_local_buffers: command.append('--reuse-local-buffers')
                        if args.pack_dot_b: command.append('--pack-dot-b')
                        if args.direct_b_views: command.append('--direct-b-views')
                        if args.relax_readonly_sync: command.append('--relax-readonly-sync')
                        if args.promote_launch_args: command.append('--promote-launch-args')
                        if args.direct_dot_a: command.append('--direct-dot-a')
                        if args.reuse_pointwise_state: command.append('--reuse-pointwise-state')
                        if args.repack_kmajor_b: command.append('--repack-kmajor-b')
                        if args.inline_fp16_casts: command.append('--inline-fp16-casts')
                        if args.specialize_exp_range: command.append('--specialize-exp-range')
                        if args.stream_outer_a: command.append('--stream-outer-a')
                        if args.pipeline_first_load_only: command.append('--pipeline-first-load-only')
                        if args.paired_b_loads: command.append('--paired-b-loads')
                        if args.direct_b_loads: command.append('--direct-b-loads')
                        if args.paired_fp16_loads: command.append('--paired-fp16-loads')
                        command.extend(['--attention-layout', args.attention_layout, '--attention-bn', str(args.attention_bn),
                                        '--attention-bo', str(args.attention_bo), '--wgmma-nrc', str(args.wgmma_nrc)])
                    else:
                        command = [str(executable), str(binary_dir/'kernel.vxbin'),
                                   str(work), str(work/'output.bin'), *map(str, dims)]
                    record['command'], record['cwd'] = command, str(work)
                    if not implementation.startswith('triton'):
                        record['binary_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                                   for path in [executable, binary_dir/'kernel.vxbin']}
                    state, code, wall = run_process(command, work, logs/'run.log', args.timeout)
                    record['returncode'] = code
                    record['process_wall_time_ms'] = wall
                    record['performance']['simulator_wall_time_ms'] = None if implementation.startswith('triton') else wall
                    if (logs/'worker_metrics.json').exists():
                        worker = json.loads((logs/'worker_metrics.json').read_text())
                        record['compiler_metrics'] = worker
                        record['performance']['compile_time_ms'] = worker['compile_time_ms']
                        record['artifacts']['binary'] = str(logs/f'{workload}.vxbin')
                    if state != 'OK':
                        record.update(status=state, reason='benchmark process timed out' if state == 'TIMEOUT' else 'benchmark process failed; see log')
                    else:
                        actual = np.fromfile(work/'output.bin', dtype='<f4').reshape(reference.shape)
                        metrics = compare(actual, reference)
                        metrics.update(compared_elements=int(actual.size), output_shape=list(actual.shape),
                                       output_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                                       reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                                       reference_dtype=str(reference.dtype))
                        record['correctness'] = metrics
                        record['performance'].update(parse_measurement((logs/'run.log').read_text()))
                        if args.simulation_mode == 'functional':
                            record['functional_step_count'] = record['performance']['device_cycles']
                            record['performance']['device_cycles'] = None
                        record['status'] = 'PASS' if metrics['passed'] else 'FAIL'
                        if not metrics['passed']:
                            np.savez_compressed(logs/'failure.npz', **inputs, actual=actual, reference=reference)
                            record['artifacts']['failure'] = str(logs/'failure.npz')
                    record['input_sha256'] = {name: hashlib.sha256(value.tobytes()).hexdigest()
                                               for name, value in inputs.items()}
            except Exception as error:
                record.update(status='FAIL', reason=f'{type(error).__name__}: {error}')
                (logs/'exception.txt').write_text(record['reason']+'\n')
            (logs/'result.json').write_text(json.dumps(record, indent=2)+'\n')
            append([record], results_path)
            print(f'{run_id}: {record["status"]}', flush=True)
            # Inputs are deterministic; retain failure evidence, discard disposable I/O.
            for path in work.glob('*.bin'):
                path.unlink()
            if (work/'case.json').exists(): (work/'case.json').unlink()
            if not any(work.iterdir()):
                work.rmdir()


if __name__ == '__main__':
    main()
