// IEEE binary16 <-> float conversions for the benchmarks' test data, without
// the _Float16 type (GCC and Clang have it, MSVC does not). Rounds to nearest
// even, like the cast.
#pragma once

#include <cstdint>
#include <cstring>

inline float half_to_float(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
  uint32_t out;
  if (exp == 0) {
    if (man == 0) {
      out = sign;
    } else { // subnormal: normalize
      uint32_t m = man, e = 113;
      while (!(m & 0x400u)) {
        m <<= 1;
        --e;
      }
      out = sign | (e << 23) | ((m & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (man << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

inline uint16_t float_to_half(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u, mag = x & 0x7FFFFFFFu;
  if (mag > 0x7F800000u)
    return uint16_t(sign | 0x7E00u | ((mag >> 13) & 0x3FFu)); // NaN
  if (mag >= 0x477FF000u)
    return uint16_t(sign | 0x7C00u); // rounds to 2^16 or beyond: infinity
  if (mag <= 0x33000000u)
    return uint16_t(sign); // at most 2^-25: rounds to zero
  const int exp = int(mag >> 23) - 127;
  const uint32_t man = (mag & 0x7FFFFFu) | 0x800000u;
  const uint32_t shift = exp >= -14 ? 13u : uint32_t(13 + (-14 - exp)); // bits dropped
  uint32_t half = man >> shift;
  const uint32_t rem = man & ((1u << shift) - 1u), mid = 1u << (shift - 1u);
  if (rem > mid || (rem == mid && (half & 1u)))
    ++half; // a carry runs into the exponent, which is the right result
  const uint32_t out = exp >= -14 ? (uint32_t(exp + 15) << 10) + (half - 0x400u) : half;
  return uint16_t(sign | out);
}
