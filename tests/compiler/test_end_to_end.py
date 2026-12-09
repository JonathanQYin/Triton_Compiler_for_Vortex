import json
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
import unittest
import uuid

import numpy as np
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT/'scripts'))
from backend.vortex.backend.driver import VortexDriver
from kernels.copy import copy_kernel, copy_grid
from kernels.vector_add import vector_add, affine, integer_add
from kernels.gemm import gemm_one_k_tile
from baselines.cpu.reference import gemm_reference
from baselines.cpu.correctness import compare
from record_p0 import append
from backend.vortex.binary import wgmma_instructions


class EndToEnd(unittest.TestCase):
    phase = 'P2'
    implementation = 'triton_t0'
    options = {}

    def compile_and_run(self, function, signature, constants, grid, args, expected, output,
                        seed=None, expected_tcu=None, expected_probes=None, validator=None):
        phase = os.environ.get('TRITON_OPT_PHASE', self.phase)
        run_id = f'{phase.lower()}_{function.__name__}_{uuid.uuid4().hex}'
        evidence = Path(os.environ.get('TRITON_VORTEX_EVIDENCE', PROJECT/'experiments'))
        logs = evidence/'runs'/phase/run_id
        logs.mkdir(parents=True)
        lock = json.loads((PROJECT/'environment.lock').read_text())
        hardware = json.loads((PROJECT/'experiments/configs/vortex.json').read_text())
        revision = subprocess.check_output(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], text=True).strip()
        record = dict(run_id=run_id, phase=phase, workload=function.__name__,
                      implementation=self.implementation, options=self.options, status='NOT_RUN', grid=grid,
                      signature=signature, constants=constants, seed=seed,
                      simulator='simx_timed', vortex_commit=lock['vortex']['commit'],
                      triton_commit=lock['triton']['commit'], backend_commit=revision,
                      hw_config_hash=hardware['variants']['tensor_dxa']['sha256'],
                      node=socket.gethostname(), job_id=os.environ.get('SLURM_JOB_ID'),
                      output_shape=output.shape,
                      input_sha256={str(i): hashlib.sha256(value.tobytes()).hexdigest()
                                    for i, value in enumerate(args) if isinstance(value, np.ndarray)},
                      performance=dict(device_cycles=None, retired_instructions=None, compile_time_ms=None,
                                       tcu_utilization=None, dxa_utilization=None), artifacts={})
        try:
            start = time.monotonic()
            compiled = triton.compile(ASTSource(function, signature, constexprs=constants),
                                      target=GPUTarget('vortex', 'rv32', 4), options=self.options)
            record['performance']['compile_time_ms'] = (time.monotonic()-start)*1000
            for extension, data in compiled.asm.items():
                path = logs/f'{function.__name__}.{extension}'
                if isinstance(data, bytes): path.write_bytes(data)
                else: path.write_text(data)
                record['artifacts'][extension] = str(path)
            source = Path(compiled.metadata.artifact_directory)
            for name in ['kernel.elf', 'kernel.dump', 'commands.jsonl', 'tools.log', 'fp32_math.h', 'b_pack.h', 'fp16_round.h']:
                if (source/name).exists(): shutil.copy2(source/name, logs/name)
            record['metadata'] = compiled.metadata._asdict()
            record['compilation_hash'] = compiled.hash
            record['metadata']['target'] = vars(compiled.metadata.target)
            record['performance'].update(VortexDriver().launch(compiled, grid, args))
            metrics = (validator(output, expected) if validator is not None else
                       compare(output, expected, atol=0.0001, rtol=0.0001))
            record['correctness'] = metrics
            record['status'] = 'PASS' if metrics['passed'] else 'FAIL'
            if not metrics['passed']:
                failure = logs/'failure.npz'
                arrays = {f'arg{i}': value for i, value in enumerate(args) if isinstance(value, np.ndarray)}
                np.savez_compressed(failure, expected=expected, actual=output, **arrays)
                record['artifacts']['failure'] = str(failure)
            self.assertTrue(metrics['passed'], metrics)
            self.assertGreater(record['performance']['device_cycles'], 0)
            if compiled.metadata.wgmma_call_sites:
                words = wgmma_instructions((logs/'kernel.elf').read_bytes())
                record['wgmma_encoding'] = words
                self.assertGreater(len(words), 0)
                self.assertTrue(all(w['input_format'] == 2 and w['output_format'] == 0 for w in words))
                if expected_probes is not None and expected_probes.get('tcu_retired_uops') == 0:
                    self.assertEqual(record['performance']['tcu_retired_uops'], 0)
                else:
                    self.assertGreater(record['performance']['tcu_retired_uops'], 0)
            else:
                self.assertEqual(record['performance']['tcu_retired_uops'], 0)
            if expected_tcu is not None:
                record['expected_wgmma_warp_instructions'] = expected_tcu
                expected_uops = expected_tcu*compiled.metadata.wgmma_uops_per_warp_instruction
                record['expected_tcu_retired_uops'] = expected_uops
                self.assertEqual(record['performance']['tcu_retired_uops'], expected_uops)
            if compiled.metadata.dxa_descriptors:
                if expected_probes is not None and expected_probes.get('dxa_transfers') == 0:
                    self.assertEqual(record['performance']['dxa_transfers'], 0)
                else:
                    self.assertGreater(record['performance']['dxa_transfers'], 0)
                if expected_tcu is not None:
                    k_steps = constants['BK']//8
                    expected_transfers = expected_tcu//(4*k_steps)*len(compiled.metadata.dxa_descriptors)
                    record['expected_dxa_transfers'] = expected_transfers
                    self.assertEqual(record['performance']['dxa_transfers'], expected_transfers)
            else:
                self.assertEqual(record['performance']['dxa_transfers'], 0)
            required = getattr(self, 'required_dxa_descriptors', None)
            if required is not None and compiled.metadata.wgmma_call_sites:
                self.assertEqual(len(compiled.metadata.dxa_descriptors), required)
            if expected_probes is not None:
                record['expected_probes'] = expected_probes
                for key, value in expected_probes.items():
                    self.assertEqual(record['performance'][key], value, key)
        except Exception as error:
            record['status'] = 'TIMEOUT' if 'VX_ERR_TIMEOUT' in str(error) else 'FAIL'
            (logs/'error.log').write_text(traceback.format_exc())
            record['artifacts']['error'] = str(logs/'error.log')
            raise
        finally:
            (logs/'result.json').write_text(json.dumps(record, indent=2, default=str)+'\n')
            append([record], evidence/'results.jsonl')
        return record

    def test_01_copy_and_tail(self):
        x = np.arange(54, dtype=np.float32)
        y = np.full(54, -999, dtype=np.float32)
        expected = y.copy(); expected[:37] = x[:37]
        self.compile_and_run(copy_kernel, dict(x='*fp32', y='*fp32', count='i32', BLOCK='constexpr'),
                             dict(BLOCK=32), (2,), [x, y, 37], expected, y)
        np.testing.assert_array_equal(x, np.arange(54, dtype=np.float32))

    def test_04_empty_mask(self):
        x, y = np.ones(32, dtype=np.float32), np.full(32, -999, dtype=np.float32)
        self.compile_and_run(copy_kernel, dict(x='*fp32', y='*fp32', count='i32', BLOCK='constexpr'),
                             dict(BLOCK=32), (1,), [x, y, 0], y.copy(), y)

    def test_02_vector_add(self):
        rng = np.random.default_rng(42)
        x, y = (rng.uniform(-1, 1, 73).astype(np.float32) for _ in range(2))
        z = np.full_like(x, np.nan)
        self.compile_and_run(vector_add, dict(x='*fp32', y='*fp32', output='*fp32', count='i32', BLOCK='constexpr'),
                             dict(BLOCK=32), (3,), [x, y, z, 73], x+y, z, seed=42)

    def test_03_inplace_affine(self):
        x = np.arange(47, dtype=np.float32)/16
        expected = x*1.5+2.0
        self.compile_and_run(affine, dict(x='*fp32', output='*fp32', count='i32', BLOCK='constexpr'),
                             dict(BLOCK=32), (2,), [x, x, 47], expected, x)

    def test_05_three_dimensional_grid(self):
        x, y = np.arange(379, dtype=np.float32), np.full(379, np.nan, dtype=np.float32)
        self.compile_and_run(copy_grid, dict(x='*fp32', y='*fp32', count='i32', BLOCK='constexpr'),
                             dict(BLOCK=32), (3, 2, 2), [x, y, 379], x, y)

    def test_06_masked_gemm(self):
        rng = np.random.default_rng(17)
        a = rng.uniform(-0.5, 0.5, (19, 13)).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, (13, 11)).astype(np.float16)
        c = np.full((19, 11), np.nan, dtype=np.float32)
        signature = dict(a='*fp16', b='*fp16', c='*fp32', M='i32', N='i32', K='i32',
                         BM='constexpr', BN='constexpr', BK='constexpr')
        self.compile_and_run(gemm_one_k_tile, signature, dict(BM=16, BN=8, BK=16),
                             (2, 2), [a, b, c, 19, 11, 13], gemm_reference(a, b), c, seed=17)

    def test_07_integer_wrap(self):
        x = np.array([2147483647, -2147483648, -2, -1, 0, 1, 7, -9], dtype=np.int32)
        y = np.array([1, -1, 4, -7, 9, 5, -3, 2], dtype=np.int32)
        expected = (x.view(np.uint32)+y.view(np.uint32)).view(np.int32)
        output = np.zeros_like(x)
        self.compile_and_run(integer_add,
            dict(x='*i32', y='*i32', output='*i32', count='i32', BLOCK='constexpr'),
            dict(BLOCK=32), (1,), [x, y, output, 8], expected, output)
        np.testing.assert_array_equal(output, expected)


if __name__ == '__main__':
    unittest.main()
