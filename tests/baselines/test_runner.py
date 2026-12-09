import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from benchmarks.run import run_process
from benchmarks.parse_perf import parse_measurement
from benchmarks.compare import matched_speedup
from benchmarks.records import load_records


class Runner(unittest.TestCase):
    def test_corrections_supersede_without_erasing_raw_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'results.jsonl'
            rows = [{'run_id': 'old', 'cycles': 30},
                    {'run_id': 'new', 'cycles': 20, 'supersedes_run_id': 'old'}]
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            self.assertEqual(load_records(path), [rows[1]])
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_timeout_kills_descendants(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = f'import time; from pathlib import Path; time.sleep(1); Path({str(root/"late")!r}).touch()'
            parent = ('import subprocess,sys,time; '
                      f'subprocess.Popen([sys.executable,"-c",{child!r}]); time.sleep(5)')
            status, code, _ = run_process([sys.executable, '-c', parent], root, root/'log', 0.2)
            self.assertEqual(status, 'TIMEOUT')
            self.assertIsNone(code)
            time.sleep(1.1)
            self.assertFalse((root/'late').exists())

    def test_exit_failure_is_not_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status, code, _ = run_process([sys.executable, '-c', 'raise SystemExit(7)'], root, root/'log', 2)
            self.assertEqual((status, code), ('FAIL', 7))

    def test_measurement_rejects_missing_duplicate_and_zero(self):
        for text in ['', 'MEASUREMENT {"device_cycles":0,"retired_instructions":10}',
                     '\n'.join(['MEASUREMENT '+json.dumps(dict(device_cycles=10, retired_instructions=20))]*2)]:
            with self.assertRaises(ValueError):
                parse_measurement(text)

    def test_speedup_requires_matching_inputs_and_machine(self):
        native = dict(shape={'M': 64}, dtype='fp16_accfp32', seed=0, pattern='random',
                      hw_config_hash='abc', input_sha256={'a': 'def'}, status='PASS', simulator='simx_timed',
                      performance={'device_cycles': 100})
        triton = dict(native, performance={'device_cycles': 50})
        self.assertEqual(matched_speedup(native, triton), 2)
        for field, value in [('dtype', 'fp32'), ('hw_config_hash', 'other'),
                             ('simulator', 'simx_functional'),
                             ('input_sha256', {'a': 'different'})]:
            with self.assertRaises(ValueError):
                matched_speedup(native, dict(triton, **{field: value}))


if __name__ == '__main__':
    unittest.main()
