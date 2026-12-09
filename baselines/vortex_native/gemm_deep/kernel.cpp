// Hand-written WGMMA+DXA GEMM with a deep DXA tile.
//
// This is the upstream tests/regression/sgemm_tcu_wg_dxa_mcast kernel with one
// change: each DXA transfer brings TILE_KD columns of A and TILE_KD rows of B
// (TILE_KD/8 WGMMA steps) instead of one 8-deep step. Barriers, multicast of B
// across the co-resident CTAs and the accumulator handling are unchanged. It is
// the equal-tile-depth control for the Triton GEMM, whose selected BK is 64.

#include "common.h"
#include <vx_spawn2.h>
#include <vx_tensor.h>
#include <vx_intrinsics.h>
#include <vx_dxa.h>
#include <vx_barrier.h>

#ifndef TILE_KD
#define TILE_KD 64
#endif

namespace vt = vortex::tensor;
using ctx = vt::wgmma_context<VX_CFG_NUM_THREADS, vt::ITYPE, vt::OTYPE, false, WGMMA_NRC>;
static_assert(TILE_KD % ctx::tileK == 0, "tile depth must be a whole number of WGMMA steps");

constexpr uint32_t kDescA = 0;
constexpr uint32_t kDescB = 1;

__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  auto pC = reinterpret_cast<ctx::output_t *>(arg->C_addr);

  const uint32_t N = arg->N;
  const uint32_t K = arg->K;
  const uint32_t mc_group_size = arg->mc_group_size;

  const uint32_t tid          = threadIdx.x;
  const uint32_t num_threads  = blockDim.x;
  const uint32_t warp_rank    = tid / VX_CFG_NUM_THREADS;
  const uint32_t num_warps    = num_threads / VX_CFG_NUM_THREADS;

  const uint32_t cta_M    = num_warps * ctx::xtileM;
  const uint32_t tile_row = blockIdx.y * cta_M;
  const uint32_t tile_col = blockIdx.x * ctx::xtileN;

  auto smem   = reinterpret_cast<ctx::input_t *>(__local_mem());
  auto A_smem = smem;                       // row-major cta_M x TILE_KD
  auto B_smem = smem + cta_M * TILE_KD;     // block-major: one 8x8 block per WGMMA step

  ctx::fragment_acc fragC;
  ctx::fill_fragment(fragC, 0);

  vortex::barrier       local_A(0);
  vortex::barrier       local_B(1);
  vortex::group_barrier group_B(2, mc_group_size);
  const bool is_loader_warp = (get_sub_group_id() == 0);

  for (uint32_t k = 0; k < K; k += TILE_KD) {
    if (is_loader_warp) {
      local_A.expect_tx(1);
      vortex::dxa_multicast_2d mc_B(kDescB, mc_group_size, local_B, group_B);
      vx_dxa_issue_2d_wg(kDescA, local_A.id(), A_smem, k, tile_row);
      mc_B.sync_and_issue(B_smem, /*coord0=*/tile_col, /*coord1=*/k);
    }

    local_A.arrive_and_wait();
    local_B.arrive_and_wait();

    auto A_warp = A_smem + warp_rank * ctx::xtileM * TILE_KD;
    for (uint32_t ki = 0; ki < TILE_KD; ki += ctx::tileK) {
      auto desc_a = vt::vx_make_smem_desc(A_warp + ki, TILE_KD * sizeof(ctx::input_t));
      auto desc_b = vt::vx_make_smem_desc(B_smem + ki * ctx::xtileN, 0);
      ctx::wgmma_sync(fragC, desc_a, desc_b, fragC);
    }

    // Sync before the next iteration's DXA can overwrite SMEM.
    local_A.arrive_and_wait();
    local_B.arrive_and_wait();
  }

  auto pTileC = pC + (tile_row + warp_rank * ctx::xtileM) * N + tile_col;
  ctx::store_matrix_sync(pTileC, fragC, N);
}
