#pragma once
#include <array>
#include <stdint.h>
#include <vx_spawn2.h>

template <typename Tcu, uint32_t K>
struct VortexBPackGeometry {
  static constexpr uint32_t rows = 8, cols = K/Tcu::b_blk_k;
  static constexpr uint32_t square = cols < rows ? cols : rows;
  static constexpr uint32_t aspect = (cols > rows ? cols : rows)/square;
  static constexpr uint32_t unit_words = Tcu::b_blk_k/Tcu::i_ratio;
  static constexpr uint32_t block_words = square*unit_words;
  static constexpr uint32_t blocks = rows*cols/square;
  static_assert(Tcu::i_ratio == 2 && Tcu::n_steps*Tcu::tcN == rows, "FP16 B geometry");
  static_assert(block_words % 4 == 0 && blocks <= 32, "cooperative B tile bounds");

  static constexpr uint32_t block_dest(uint32_t index) {
    if constexpr (cols >= rows)
      return (index%aspect)*square+index/aspect;
    else
      return (index%square)*aspect+index/square;
  }

  struct Cycles {
    std::array<uint8_t,32> starts{};
    uint32_t count=0, covered=0;
  };
  static constexpr Cycles make_cycles() {
    Cycles result{};
    for (uint32_t i=0; i<blocks; ++i) {
      uint32_t next=block_dest(i);
      if (next==i) { ++result.covered; continue; }
      while (next>i) next=block_dest(next);
      if (next==i) {
        result.starts[result.count++]=uint8_t(i);
        do { ++result.covered; next=block_dest(next); } while (next!=i);
      }
    }
    return result;
  }

  struct Pairs {
    std::array<uint16_t,28> packed{};
    uint32_t count=0;
  };
  static constexpr Pairs make_pairs() {
    Pairs result{};
    for (uint32_t r=0; r<square; ++r)
      for (uint32_t c=r+1; c<square; ++c)
        result.packed[result.count++]=uint16_t((r*square+c)|((c*square+r)<<6));
    return result;
  }
};

template <typename Tcu, uint32_t K, uint32_t Warps>
static inline __attribute__((always_inline)) void vortex_pack_b(void* data, uint32_t tid) {
  using G = VortexBPackGeometry<Tcu,K>;
  static constexpr auto cycles=G::make_cycles();
  static constexpr auto pairs=G::make_pairs();
  static_assert(cycles.covered==G::blocks, "B block permutation coverage");
  auto words=static_cast<float*>(data);
  const uint32_t warp=tid/4, lane=tid%4;

  // One warp owns each block cycle. Words at a fixed lane offset never overlap.
  auto permute_blocks = [&]() __attribute__((always_inline)) {
    for (uint32_t c=warp; c<cycles.count; c+=Warps) {
      uint32_t start=cycles.starts[c], current=start;
      float saved[G::block_words/4];
      #pragma unroll
      for (uint32_t r=0; r<G::block_words/4; ++r)
        saved[r]=words[current*G::block_words+lane+4*r];
      do {
        uint32_t next=G::block_dest(current);
        float incoming[G::block_words/4];
        #pragma unroll
        for (uint32_t r=0; r<G::block_words/4; ++r)
          incoming[r]=words[next*G::block_words+lane+4*r];
        #pragma unroll
        for (uint32_t r=0; r<G::block_words/4; ++r) {
          words[next*G::block_words+lane+4*r]=saved[r];
          saved[r]=incoming[r];
        }
        current=next;
      } while (current!=start);
    }
    __syncthreads();
  };

  auto transpose_squares = [&]() __attribute__((always_inline)) {
    for (uint32_t tile=warp; tile<G::aspect; tile+=Warps)
      for (uint32_t p=lane; p<pairs.count; p+=4) {
        uint32_t packed=pairs.packed[p];
        uint32_t a=(tile*G::square*G::square+(packed&63u))*G::unit_words;
        uint32_t b=(tile*G::square*G::square+(packed>>6))*G::unit_words;
        #pragma unroll
        for (uint32_t w=0; w<G::unit_words; ++w) {
          float av=words[a+w], bv=words[b+w];
          words[a+w]=bv; words[b+w]=av;
        }
      }
    __syncthreads();
  };

  // Wide and tall rectangular transposes use opposite orders of the two steps.
  if constexpr (G::cols >= G::rows) {
    if constexpr (G::aspect > 1) permute_blocks();
    if constexpr (G::square > 1) transpose_squares();
  } else {
    if constexpr (G::square > 1) transpose_squares();
    if constexpr (G::aspect > 1) permute_blocks();
  }
}
