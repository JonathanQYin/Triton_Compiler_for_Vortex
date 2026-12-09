#!/usr/bin/env python3
"""Run a manifest of benchmark cells on a workstation, several at a time.

The manifest has the same shape as experiments/configs/R10_final.json: a phase
and a list of rows with case_id, implementation and runner arguments. Each row
is one invocation of benchmarks/run.py in its own scratch directory, exactly as
scripts/optimization_round.py does inside a Slurm allocation. Evidence goes to
$TRITON_VORTEX_EVIDENCE (see scripts/local_env.sh), never to the cluster ledger.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

PROJECT = Path(__file__).resolve().parents[1]


def run(row, phase, timeout, scratch_root):
    work = scratch_root/f'{phase.lower()}-{uuid.uuid4().hex[:10]}'
    for name in ['tmp', 'compile', 'triton-cache']:
        (work/name).mkdir(parents=True)
    environment = dict(os.environ, TMPDIR=str(work/'tmp'), TRITON_VORTEX_WORK=str(work/'compile'),
                       TRITON_CACHE_DIR=str(work/'triton-cache'), OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS='1')
    command = [sys.executable, str(PROJECT/'benchmarks/run.py'),
               '--build', os.environ['TRITON_VORTEX_BUILD'], '--scratch', str(work/'cases'),
               '--timeout', str(row.get('timeout_seconds', timeout)), '--phase', phase,
               '--case', row['case_id'], '--implementation', row['implementation'],
               *row.get('arguments', [])]
    started = time.monotonic()
    result = subprocess.run(command, cwd=work, env=environment, capture_output=True, text=True)
    shutil.rmtree(work, ignore_errors=True)
    line = (result.stdout.strip().splitlines() or ['<no output>'])[-1]
    print(f'[{time.monotonic()-started:7.0f}s] {row["case_id"]} {row["implementation"]} '
          f'{row.get("label", "")}: {line}', flush=True)
    if result.returncode:
        print(result.stderr[-2000:], flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--phase')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--timeout', type=int)
    parser.add_argument('--case', action='append', help='only these case ids')
    parser.add_argument('--implementation', action='append')
    parser.add_argument('--label', action='append')
    args = parser.parse_args()
    if os.environ.get('TRITON_VORTEX_LOCAL') != '1':
        parser.error('source scripts/local_env.sh first')
    manifest = json.loads(args.manifest.read_text())
    phase = args.phase or manifest['phase']
    timeout = args.timeout or manifest.get('timeout_seconds', 1200)
    rows = [row for row in manifest['cases']
            if (not args.case or row['case_id'] in args.case)
            and (not args.implementation or row['implementation'] in args.implementation)
            and (not args.label or row.get('label') in args.label)]
    scratch = PROJECT/'build/local/scratch'
    scratch.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        codes = list(pool.map(lambda row: run(row, phase, timeout, scratch), rows))
    print(f'{len(rows)} cells, {sum(1 for code in codes if code)} runner failures', flush=True)
    raise SystemExit(any(codes))


if __name__ == '__main__':
    main()
