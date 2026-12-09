#pragma once
#include <stdint.h>

struct attention_tcu_args {
  uint32_t B, H, S, D;
  uint64_t Q, K, V, scores, probabilities, output;
  uint64_t K_transposed, P_half;
};
