from pathlib import Path
import sys
import unittest

import numpy as np
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_end_to_end as baseline
import test_pipeline as pipeline
import test_view_lifetime as views
import test_wgmma as wgmma


@triton.jit
def alias_store_then_load(source, alias, output, count, scale, bias, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    mask = offsets < count
    original = tl.load(source+offsets, mask, other=0)
    tl.store(alias+offsets, original*scale+bias, mask)
    # An identical source/alias pointer must observe this write on the next load.
    observed = tl.load(source+offsets, mask, other=0)
    tl.store(output+offsets, original+observed, mask)


@triton.jit
def launch_coordinates(output):
    x, y, z = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    nx, ny, nz = tl.num_programs(0), tl.num_programs(1), tl.num_programs(2)
    offset = x+nx*(y+ny*z)
    tl.store(output+offset, x+10*y+100*z+1000*nx+10000*ny+100000*nz)


class LaunchArgs(baseline.EndToEnd):
    phase = 'R6_CHECK'
    implementation = 'triton_t1'
    options = dict(enable_wgmma=True, reuse_local_buffers=True, direct_b_views=True,
                   promote_launch_args=True)
    run_gemm = wgmma.Wgmma.run_gemm
    test_source_observed_after_dot = views.ViewLifetime.test_source_observed_after_dot

    def test_alias_store_then_load(self):
        source = np.arange(54, dtype=np.float32)/16
        before = source.copy()
        output = np.full_like(source, -999)
        expected = output.copy()
        expected[:37] = before[:37]*2.5+0.25
        expected_source = before.copy()
        expected_source[:37] = before[:37]*1.5+0.25
        self.compile_and_run(alias_store_then_load,
            dict(source='*fp32', alias='*fp32', output='*fp32', count='i32',
                 scale='fp32', bias='fp32', BLOCK='constexpr'), dict(BLOCK=64),
            (1,), [source, source, output, 37, 1.5, 0.25], expected, output,
            expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))
        np.testing.assert_array_equal(source, expected_source)

    def test_all_grid_coordinates(self):
        output = np.full(24, -1, np.int32)
        expected = np.array([x+10*y+100*z+432000
                             for z in range(4) for y in range(3) for x in range(2)],
                            dtype=np.int32)
        self.compile_and_run(launch_coordinates, dict(output='*i32'), {}, (2, 3, 4),
                             [output], expected, output,
                             expected_probes=dict(tcu_retired_uops=0, dxa_transfers=0))
        np.testing.assert_array_equal(output, expected)

    def test_loop_wgmma(self):
        self.options = dict(self.options, pack_dot_b=True)
        self.run_gemm(19, 11, 31, 64)


class LaunchArgsPipeline(pipeline.Pipeline):
    phase = 'R6_CHECK'
    options = dict(pipeline.Pipeline.options, promote_launch_args=True)


if __name__ == '__main__':
    unittest.main()
