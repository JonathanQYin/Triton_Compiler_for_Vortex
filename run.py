#!/usr/bin/env python3
"""Small-size check of TorchInductor-generated code on Vortex (timed SimX).

    source env.sh && $python run.py [--only NAME ...] [--without-extension]

For each case in functions.py: Inductor generates its module
(inductor/generate.py), the module's own call() runs with its Triton kernels on
Vortex (inductor/inductor_on_vortex.py), and the output is compared with the same PyTorch
function evaluated in float64 on the CPU.

Status values:
  PASS           every operation ran on Vortex and the output matches
  PASS_PARTLY    the output matches, but some operations are library calls that
                 Inductor does not generate Triton for; those ran in PyTorch
  NOT_ON_VORTEX  Inductor generated no Triton kernel at all for this function
  REJECTED       the Vortex compiler refused a kernel with an explicit error
  FAIL           the output is wrong
  ERROR          anything else
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
HERE = ROOT/'inductor'            # generator, launcher, compiler additions, outputs
sys.path[:0] = [str(ROOT), str(HERE)]
from functions import BY_NAME, CASES, make_inputs
from inductor_on_vortex import Rejected, Session, load_module

TOLERANCE = 1e-4            # the project's bound for its small compiler tests


def run_case(case, label, extension):
    generated = HERE/'generated'/f'{case.name}_module.py'
    if not generated.exists():
        subprocess.run([sys.executable, str(HERE/'generate.py'), case.name],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    order = json.loads((HERE/'generated'/f'{case.name}.json').read_text())['input_order']
    directory = HERE/'results/runs'/label/case.name
    shutil.rmtree(directory, ignore_errors=True)
    session = Session(directory, case.xblock, extension=extension)
    module = load_module(generated, session)
    inputs = make_inputs(case)
    reference = case.function(*make_inputs(case, torch.float64)).numpy()
    expected = case.function(*inputs).numpy()
    # Library calls in call() are executed by PyTorch on the host, not by Vortex.
    host = sorted(set(re.findall(r'extern_kernels\.(\w+)\(', generated.read_text().split('def call(args)')[1])))
    record = dict(case=case.name, xblock=case.xblock, scale=case.scale, seed=case.seed, host_operations=host)
    try:
        output = module.call([inputs[index].clone() for index in order])[0].numpy()
    except Rejected as error:
        record.update(status='REJECTED', reason=str(error), kernels=session.launches)
        return record
    matches = bool(output.shape == reference.shape and np.all(np.isfinite(output))
                   and np.all(np.abs(output-reference) <= TOLERANCE+TOLERANCE*np.abs(reference)))
    status = ('FAIL' if not matches else 'NOT_ON_VORTEX' if not session.launches
              else 'PASS_PARTLY' if host else 'PASS')
    record.update(status=status, kernels=session.launches,
                  device_cycles=sum(k['device_cycles'] for k in session.launches),
                  max_abs_error_vs_float64=float(np.max(np.abs(output-reference))),
                  max_abs_error_vs_torch_float32=float(np.max(np.abs(output-expected))))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', action='append', help='case name; may be repeated')
    parser.add_argument('--without-extension', action='store_true',
                        help='use the project compiler alone, to record what it rejects')
    args = parser.parse_args()
    if os.environ.get('TRITON_VORTEX') != '1':
        sys.exit('source env.sh first')
    label = 'without_extension' if args.without_extension else 'with_extension'
    results = []
    for case in CASES if not args.only else [BY_NAME[name] for name in args.only]:
        try:
            record = run_case(case, label, not args.without_extension)
        except Exception as error:
            record = dict(case=case.name, status='ERROR', reason=f'{type(error).__name__}: {str(error)[:300]}')
        results.append(record)
        detail = (f"kernels={len(record['kernels'])} cycles={record['device_cycles']} "
                  f"max_error={record['max_abs_error_vs_float64']:.1e}"
                  + (f" host={','.join(record['host_operations'])}" if record['host_operations'] else '')
                  if 'device_cycles' in record else record.get('reason', ''))
        print(f"{case.name}: {record['status']}  {detail}", flush=True)
    if not args.only:
        summary = HERE/'results'/f'{label}.json'
        summary.write_text(json.dumps(results, indent=1)+'\n')
        print('wrote', summary.relative_to(ROOT))
    raise SystemExit(any(r['status'] in {'FAIL', 'ERROR'} for r in results))


if __name__ == '__main__':
    main()
