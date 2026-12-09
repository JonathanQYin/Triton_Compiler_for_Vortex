"""Append P0 command outcomes without changing previously recorded evidence."""

import fcntl
import json
from pathlib import Path
import re


PROJECT = Path(__file__).resolve().parents[1]


def append(records, path=None):
    path = path or PROJECT/'experiments/results.jsonl'
    with path.open('a+') as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.seek(0)
        known = {json.loads(line)['run_id'] for line in output if line.strip()}
        output.seek(0, 2)
        for record in records:
            if record['run_id'] not in known:
                output.write(json.dumps(record, sort_keys=True)+'\n')
                known.add(record['run_id'])


def main():
    records = []
    for path in sorted((PROJECT/'experiments/runs/P0').glob('p0_*/manifest.json')):
        manifest = json.loads(path.read_text())
        for step in manifest['steps']:
            native = step['name'].endswith('_smoke')
            log = Path(step['log']).read_text(errors='replace')
            status = step['status']
            if native and status == 'PASS' and 'PASSED!' not in log:
                status = 'FAIL'
            record = {
                'run_id': manifest['run_id']+'_'+step['name'], 'phase': 'P0',
                'workload': 'gemm' if native else 'environment_setup',
                'implementation': ('native_wgmma_dxa' if step['name'].startswith('tensor')
                                   else 'native_simt') if native else step['name'],
                'shape': {'M': 64, 'N': 64, 'K': 64} if native else None,
                'dtype': ('fp16_accfp32' if step['name'].startswith('tensor')
                          else 'fp32') if native else None,
                'seed': 50 if native else None, 'simulator': 'simx_timed' if native else None,
                'vortex_commit': manifest['vortex_commit'], 'status': status,
                'correctness': {'max_abs_error': None, 'max_rel_error': None, 'nrmse': None},
                'performance': {'device_cycles': None, 'tcu_utilization': None,
                                'dxa_utilization': None, 'compile_time_ms': None,
                                'simulator_wall_time_ms': None},
                'command_wall_time_ms': step['wall_time_seconds']*1000,
                'command': step['command'], 'cwd': step['cwd'],
                'node': manifest['host'], 'job_id': manifest['job_id'],
                'artifacts': {'log': step['log']}, 'returncode': step['returncode'],
            }
            # blackbox includes build time; it is not simulator-only wall time.
            if native:
                matches = re.findall(r'PERF: instrs=(\d+), cycles=(\d+)', log)
                if matches:
                    record['performance']['retired_instructions'] = int(matches[-1][0])
                    record['performance']['device_cycles'] = int(matches[-1][1])
            records.append(record)
    append(records)


if __name__ == '__main__':
    main()
