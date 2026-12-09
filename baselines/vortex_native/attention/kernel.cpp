#include <vx_spawn2.h>
#include <math.h>
#include "abi.h"

__kernel void qk_main(attention_args* __UNIFORM__ arg) {
  uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t S = arg->S, D = arg->D;
  if (id >= arg->B * arg->H * S * S) return;
  uint32_t col = id % S, row = (id / S) % S, head = id / (S * S);
  auto out = reinterpret_cast<float*>(arg->scores);
  if (col > row) {
    out[id] = -INFINITY;
    return;
  }
  auto q = reinterpret_cast<const _Float16*>(arg->Q) + (head * S + row) * D;
  auto k = reinterpret_cast<const _Float16*>(arg->K) + (head * S + col) * D;
  float sum = 0;
  for (uint32_t d = 0; d < D; ++d) sum += float(q[d]) * float(k[d]);
  out[id] = sum / sqrtf(float(D));
}

__kernel void softmax_main(attention_args* __UNIFORM__ arg) {
  uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t S = arg->S;
  if (id >= arg->B * arg->H * S) return;
  auto scores = reinterpret_cast<const float*>(arg->scores) + id * S;
  auto probabilities = reinterpret_cast<float*>(arg->probabilities) + id * S;
  uint32_t row = id % S;
  float maximum = -INFINITY, denominator = 0;
  for (uint32_t j = 0; j <= row; ++j) maximum = fmaxf(maximum, scores[j]);
  for (uint32_t j = 0; j <= row; ++j) {
    float value = expf(scores[j] - maximum);
    probabilities[j] = value;
    denominator += value;
  }
  for (uint32_t j = 0; j <= row; ++j) probabilities[j] /= denominator;
  for (uint32_t j = row + 1; j < S; ++j) probabilities[j] = 0;
}

__kernel void pv_main(attention_args* __UNIFORM__ arg) {
  uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t S = arg->S, D = arg->D;
  if (id >= arg->B * arg->H * S * D) return;
  uint32_t d = id % D, row = (id / D) % S, head = id / (S * D);
  auto p = reinterpret_cast<const float*>(arg->probabilities) + (head * S + row) * S;
  auto v = reinterpret_cast<const _Float16*>(arg->V) + head * S * D;
  float sum = 0;
  for (uint32_t j = 0; j <= row; ++j) sum += p[j] * float(v[j * D + d]);
  reinterpret_cast<float*>(arg->output)[id] = sum;
}
