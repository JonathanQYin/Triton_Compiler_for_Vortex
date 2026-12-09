"""Summarize status without treating missing/failed measurements as zero cycles."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.records import load_records


def matched_speedup(native, triton):
    if native.get('simulator') != 'simx_timed' or triton.get('simulator') != 'simx_timed':
        raise ValueError('speedup requires timed simulation')
    for field in ['shape', 'dtype', 'seed', 'pattern', 'hw_config_hash', 'input_sha256']:
        if (field not in native or field not in triton or native[field] is None
                or triton[field] is None or native[field] != triton[field]):
            raise ValueError(f'incomparable {field}')
    if not native['input_sha256']:
        raise ValueError('input identity is unavailable')
    if native.get('workload') == 'attention':
        for field in ['layout', 'intermediate_precision']:
            if field not in native or field not in triton or native[field] != triton[field]:
                raise ValueError(f'incomparable {field}')
    if native['status'] != 'PASS' or triton['status'] != 'PASS':
        raise ValueError('speedup requires two passing cases')
    n = native['performance']['device_cycles']
    t = triton['performance']['device_cycles']
    if not n or not t:
        raise ValueError('missing device cycles')
    return n/t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', default='P1')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cases = []
    for name in ['gemm', 'attention']:
        cases.extend(json.loads((root/f'benchmarks/cases/{name}.json').read_text())['cases'])
    rows = load_records(root/'experiments/results.jsonl')
    destination = root/'experiments/summaries'
    destination.mkdir(exist_ok=True)
    with (destination/f'{args.phase}_native.csv').open('w') as output:
        writer = csv.DictWriter(output, fieldnames=['case_id', 'implementation', 'status',
                'pass_count', 'fail_count', 'timeout_count', 'random_seed0_cycles', 'run_ids', 'reason'])
        writer.writeheader()
        for case in cases:
            matching = [r for r in rows if r.get('case_id') == case['id']
                        and r['phase'] == args.phase and not r.get('warmup')]
            default = 'native_wgmma_dxa' if case['workload'] == 'gemm' else 'native_unfused'
            implementations = sorted({r['implementation'] for r in matching}) or [default]
            for implementation in implementations:
                found = [r for r in matching if r['implementation'] == implementation]
                statuses = sorted({r['status'] for r in found})
                passing = [r for r in found if r['status'] == 'PASS']
                measured = [r for r in passing if r.get('pattern') == 'random' and r.get('seed') == 0]
                if measured:
                    latest = max(measured, key=lambda r: r['run_id'])['source_sha256']
                    measured = [r for r in measured if r['source_sha256'] == latest]
                cycles = [r['performance']['device_cycles'] for r in measured
                          if r['performance']['device_cycles'] is not None]
                writer.writerow({'case_id': case['id'], 'implementation': implementation,
                    'status': '/'.join(statuses) or 'NOT_RUN',
                    'pass_count': len(passing), 'fail_count': sum(r['status'] == 'FAIL' for r in found),
                    'timeout_count': sum(r['status'] == 'TIMEOUT' for r in found),
                    'random_seed0_cycles': statistics.median(cycles) if cycles else '',
                    'run_ids': ';'.join(r['run_id'] for r in found),
                    'reason': ';'.join(sorted({r.get('reason', '') for r in found if r.get('reason')}))})



if __name__ == '__main__':
    main()
