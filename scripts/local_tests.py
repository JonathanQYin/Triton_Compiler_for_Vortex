#!/usr/bin/env python3
"""Run every unittest method under tests/ on a workstation.

SimX allows one device lifetime per process, so each method runs in a fresh
interpreter, as scripts/optimization_checks.py does on the cluster. Classes that
write reference files for later classes run first. Logs and a summary go to
$TRITON_VORTEX_EVIDENCE/tests/<stamp>/.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unittest

PROJECT = Path(__file__).resolve().parents[1]
FIRST = ['HalfReference', 'ExpReference']


def discover():
    checks = []
    for directory in ['baselines', 'compiler', 'attention']:
        sys.path.insert(0, str(PROJECT/'tests'/directory))
        for path in sorted((PROJECT/'tests'/directory).glob('test_*.py')):
            module = importlib.import_module(path.stem)
            for name, value in sorted(vars(module).items()):
                if (isinstance(value, type) and issubclass(value, unittest.TestCase)
                        and value.__module__ == module.__name__):
                    checks.extend((path, name, method) for method in sorted(dir(value))
                                  if method.startswith('test_'))
    return checks


def run(check, output, scratch, timeout, extra):
    path, cls, method = check
    name = f'{path.stem}.{cls}.{method}'
    work = scratch/name
    for part in ['tmp', 'compile', 'triton-cache', 'cwd']:
        (work/part).mkdir(parents=True)
    environment = dict(os.environ, TMPDIR=str(work/'tmp'), TRITON_VORTEX_WORK=str(work/'compile'),
                       TRITON_CACHE_DIR=str(work/'triton-cache'), OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS='1', TRITON_VORTEX_EVENT_TIMEOUT_NS='600000000000', **extra)
    started = time.monotonic()
    with (output/f'{name}.log').open('w') as log:
        try:
            code = subprocess.run([sys.executable, str(path), f'{cls}.{method}', '-v'], cwd=work/'cwd',
                                  env=environment, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode
            status = 'PASS' if code == 0 else 'FAIL'
        except subprocess.TimeoutExpired:
            status = 'TIMEOUT'
    if status == 'PASS' and 'skipped' in (output/f'{name}.log').read_text().splitlines()[-1]:
        status = 'SKIP'
    shutil.rmtree(work, ignore_errors=True)
    print(f'{name}: {status}', flush=True)
    return dict(name=name, status=status, seconds=time.monotonic()-started)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--phase', default='L1_TESTS')
    parser.add_argument('--match', help='substring filter on module.Class.method')
    parser.add_argument('--env', action='append', default=[], help='NAME=VALUE for the test processes')
    args = parser.parse_args()
    if os.environ.get('TRITON_VORTEX_LOCAL') != '1':
        parser.error('source scripts/local_env.sh first')
    extra = dict(item.split('=', 1) for item in args.env)
    extra['TRITON_OPT_PHASE'] = args.phase
    os.environ.update(extra)
    checks = [c for c in discover() if not args.match or args.match in f'{c[0].stem}.{c[1]}.{c[2]}']
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path(os.environ['TRITON_VORTEX_EVIDENCE'])/'tests'/f'{args.phase}_{stamp}'
    output.mkdir(parents=True)
    scratch = PROJECT/'build/local/scratch'/f'tests-{stamp}'
    first = [c for c in checks if c[1] in FIRST]
    rest = [c for c in checks if c[1] not in FIRST]
    results = [run(c, output, scratch, args.timeout, extra) for c in first]
    with ThreadPoolExecutor(args.jobs) as pool:
        results += list(pool.map(lambda c: run(c, output, scratch, args.timeout, extra), rest))
    shutil.rmtree(scratch, ignore_errors=True)
    counts = {}
    for result in results:
        counts[result['status']] = counts.get(result['status'], 0)+1
    summary = dict(phase=args.phase, environment=extra, counts=counts, results=results)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(counts), output, flush=True)
    raise SystemExit(any(r['status'] in {'FAIL', 'TIMEOUT'} for r in results))


if __name__ == '__main__':
    main()
