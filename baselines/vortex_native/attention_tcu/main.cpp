#include "../session.h"
#include <dxa.h>
#include <tensor_cfg.h>
#include "common.h"
#include "abi.h"

static void gemm(Session& session, uint32_t m, uint32_t n, uint32_t k,
                 uint64_t a, uint64_t b, uint64_t c) {
  using cfg = vortex::tensor::wgmma_config_t<VX_CFG_NUM_THREADS,
                vortex::tensor::fp16, vortex::tensor::fp32, 8>;
  constexpr uint32_t cta_m = VX_CFG_ISSUE_WIDTH * cfg::xtileM;
  constexpr uint32_t group = VX_CFG_NUM_WARPS / VX_CFG_ISSUE_WIDTH;
  if (m % (cta_m*group) || n % cfg::xtileN || k % cfg::tileK)
    throw std::runtime_error("unsupported tensor attention shape");
  kernel_arg_t arg{m, n, k, group, a, b, c};
  check(vortex::dxa::program_2d(session.device, 0, a, k, m, k*2, cfg::tileK, cta_m, 2));
  check(vortex::dxa::program_2d(session.device, 1, b, n, k, n*2, cfg::xtileN, cfg::tileK, 2));
  check(vortex::dxa::set_layout(session.device, 1, vortex::dxa::Layout::BlockMajor, 2, 2));
  check(vortex::dxa::set_tile_geometry(session.device, 1, cfg::tcN, cfg::b_blk_k));
  vx_launch_info_t info{};
  info.struct_size = sizeof(info); info.args_host = &arg; info.args_size = sizeof(arg);
  info.ndim = 2;
  info.grid_dim[0] = n / cfg::xtileN; info.grid_dim[1] = m / cta_m;
  info.block_dim[0] = VX_CFG_ISSUE_WIDTH * VX_CFG_NUM_THREADS; info.block_dim[1] = 1;
  info.cluster_dim[0] = 1; info.cluster_dim[1] = group;
  info.lmem_size = (cta_m + cfg::xtileN)*cfg::tileK*2;
  check(vortex::dxa::set_multicast(session.device, 1, info.lmem_size));
  session.launch("gemm_stage", info);
}

int main(int argc, char** argv) {
  try {
    if (argc != 8) throw std::runtime_error("usage: driver kernel input output B H S D");
    Session session(argv[1]);
    attention_tcu_args arg{};
    arg.B = std::stoul(argv[4]); arg.H = std::stoul(argv[5]);
    arg.S = std::stoul(argv[6]); arg.D = std::stoul(argv[7]);
    size_t elements = size_t(arg.B)*arg.H*arg.S*arg.D;
    size_t scores = size_t(arg.B)*arg.H*arg.S*arg.S;
    std::string input = argv[2];
    auto q = read_input(input+"/q.bin", elements*2);
    auto k = read_input(input+"/k.bin", elements*2);
    auto v = read_input(input+"/v.bin", elements*2);
    auto qb = session.allocate(elements*2, VX_MEM_READ | VX_MEM_PHYS, arg.Q);
    auto kb = session.allocate(elements*2, VX_MEM_READ, arg.K);
    auto vb = session.allocate(elements*2, VX_MEM_READ | VX_MEM_PHYS, arg.V);
    session.upload(qb, q); session.upload(kb, k); session.upload(vb, v);
    session.allocate(elements*2, VX_MEM_READ_WRITE | VX_MEM_PHYS, arg.K_transposed);
    session.allocate(scores*4, VX_MEM_READ_WRITE, arg.scores);
    session.allocate(scores*4, VX_MEM_READ_WRITE, arg.probabilities);
    session.allocate(scores*2, VX_MEM_READ_WRITE | VX_MEM_PHYS, arg.P_half);
    auto output = session.allocate(elements*4, VX_MEM_WRITE, arg.output);
    vx_launch_info_t info{};
    info.struct_size = sizeof(info); info.args_host = &arg; info.args_size = sizeof(arg);
    info.ndim = 1; info.block_dim[0] = VX_CFG_NUM_THREADS * VX_CFG_ISSUE_WIDTH;
    info.grid_dim[0] = (elements+info.block_dim[0]-1)/info.block_dim[0];
    session.launch("transpose_k", info);
    for (uint32_t h = 0; h < arg.B*arg.H; ++h) {
      uint64_t offset = uint64_t(h)*arg.S*arg.D*2;
      gemm(session, arg.S, arg.S, arg.D, arg.Q+offset, arg.K_transposed+offset,
           arg.scores+uint64_t(h)*arg.S*arg.S*4);
    }
    info.grid_dim[0] = (arg.B*arg.H*arg.S+info.block_dim[0]-1)/info.block_dim[0];
    session.launch("softmax_tcu", info);
    for (uint32_t h = 0; h < arg.B*arg.H; ++h)
      gemm(session, arg.S, arg.D, arg.S, arg.P_half+uint64_t(h)*arg.S*arg.S*2,
           arg.V+uint64_t(h)*arg.S*arg.D*2, arg.output+uint64_t(h)*arg.S*arg.D*4);
    session.download(output, argv[3], elements);
    session.measurement();
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
}
