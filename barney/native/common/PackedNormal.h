// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/common/math.h"

namespace BARNEY_NS {
  namespace native {

    /*! a unit vector in 32 bits, using octahedral mapping; or the zero
        vector, which is what volume hits have for a normal */
    struct PackedNormal {
      /*! uses a value that no unit vector maps to */
      static constexpr uint32_t ZERO = 0x80008000u;

      uint32_t bits;

      inline __rtc_both PackedNormal &operator=(vec3f n)
      {
        const float sum = fabsf(n.x)+fabsf(n.y)+fabsf(n.z);
        // also catches NaNs
        if (!(sum > 0.f)) { bits = ZERO; return *this; }
        float u = n.x / sum;
        float v = n.y / sum;
        if (n.z < 0.f) {
          const float _u = u;
          u = (1.f-fabsf( v)) * (_u >= 0.f ? 1.f : -1.f);
          v = (1.f-fabsf(_u)) * ( v >= 0.f ? 1.f : -1.f);
        }
        bits = quantize(u) | (quantize(v) << 16);
        return *this;
      }

      /*! returns either a normalized vector, or zero */
      inline __rtc_both operator vec3f() const
      {
        if (bits == ZERO) return vec3f(0.f);
        float x = int16_t(bits & 0xffff) / 32767.f;
        float y = int16_t(bits >> 16)    / 32767.f;
        const float z = 1.f - fabsf(x) - fabsf(y);
        const float t = max(-z,0.f);
        x += x >= 0.f ? -t : t;
        y += y >= 0.f ? -t : t;
        return normalize(vec3f(x,y,z));
      }

    private:
      static inline __rtc_both uint32_t quantize(float f)
      {
        f = min(max(f,-1.f),1.f) * 32767.f;
        return uint32_t(int(f + (f >= 0.f ? .5f : -.5f))) & 0xffffu;
      }
    };

  }
}
