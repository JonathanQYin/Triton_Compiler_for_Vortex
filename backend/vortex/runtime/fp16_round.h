#pragma once
#include <stdint.h>

static inline __attribute__((always_inline)) _Float16 vortex_half_rne(float x) {
  union { float f; uint32_t u; } input;
  union { _Float16 f; uint16_t u; } output;
  input.f=x;
  uint32_t magnitude=input.u&0x7fffffffu;
  uint32_t sign=(input.u>>16)&0x8000u;

  // Half-normal exponents: round discarded bits, breaking ties with the kept LSB.
  if (magnitude-0x38800000u < 0x0f000000u) {
    uint32_t rounded=magnitude-0x38000000u+0xfffu+((magnitude>>13)&1u);
    output.u=uint16_t(sign|(rounded>>13));
    return output.f;
  }
  // Magnitudes at or below half the smallest subnormal round to signed zero.
  if (magnitude <= 0x33000000u) {
    output.u=uint16_t(sign);
    return output.f;
  }
  if (magnitude < 0x38800000u) {
    uint32_t exponent=magnitude>>23;
    uint32_t shift=126-exponent;
    uint32_t significand=(magnitude&0x7fffffu)|0x800000u;
    uint32_t rounded=significand+((1u<<(shift-1))-1u)+((significand>>shift)&1u);
    output.u=uint16_t(sign|(rounded>>shift));
    return output.f;
  }
  // Preserve the pinned runtime's sign and upper NaN payload bits; quiet sNaNs.
  uint32_t special=0x7c00u;
  if (magnitude > 0x7f800000u)
    special|=0x200u|((magnitude>>13)&0x3ffu);
  output.u=uint16_t(sign|special);
  return output.f;
}
