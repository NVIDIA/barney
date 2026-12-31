// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/common/barney-common.h"

namespace BARNEY_NS {
  namespace native {

    struct MergedRay;

    /*! optional parts of a hit, for whatever only some materials (or
        volumes) need. Each of them makes every hit larger, and hits go
        over the network, so hits only contain those that anything in
        any rank's world actually uses. */
    typedef enum {
      /*! base normal of the material is not the shading normal */
      HIT_HAS_MAPPED_NORMAL = (1<<0),
      HIT_HAS_TRANSMISSION  = (1<<1),
      HIT_HAS_CLEARCOAT     = (1<<2),
      HIT_HAS_SHEEN         = (1<<3),
      HIT_HAS_IRIDESCENCE   = (1<<4),
      HIT_HAS_EMISSION      = (1<<5)
    } HitFeatures;

    /*! an array of hits, in a layout that depends on which
        HitFeatures those need to have. This is only a reference to
        that array, and gets passed by value.

        Every hit is a sequence of 32-bit words: first the base part:

          0     : distance (for misses: the ray's tMax)
          1-3   : hit position
          4,5   : shading and geometric normal (PackedNormal)
          6     : type of BSDF (0-15), and opacity (16-31)
          7-10  : first 16 bytes of the packed BSDF

        ... and then whichever of the optional parts there are, in the
        order of the HitFeatures bits. For misses only distance and
        type are valid. */
    struct Hits {
      enum { numBaseWords = 11 };

      /*! number of bytes per hit, for given set of features */
      static inline __rtc_both int strideOf(uint32_t features)
      {
        return sizeof(uint32_t)
          * (numBaseWords
             + ((features & HIT_HAS_MAPPED_NORMAL) ? 1 : 0)
             + ((features & HIT_HAS_TRANSMISSION)  ? 2 : 0)
             + ((features & HIT_HAS_CLEARCOAT)     ? 2 : 0)
             + ((features & HIT_HAS_SHEEN)         ? 2 : 0)
             + ((features & HIT_HAS_IRIDESCENCE)   ? 2 : 0)
             + ((features & HIT_HAS_EMISSION)      ? 3 : 0));
      }

      /*! the same array, but starting with the ofs'th hit */
      inline __rtc_both Hits operator+(size_t ofs) const
      { return { data+ofs*stride, features, stride }; }

      inline __rtc_both explicit operator bool() const { return data != nullptr; }

#if RTC_DEVICE_CODE
      inline __rtc_device float getDistance(size_t i) const;
      inline __rtc_device bool  isMiss(size_t i) const;

      /*! write a miss for a ray with given tMax */
      inline __rtc_device void setMiss(size_t i, float tMax) const;

      /*! copy j'th hit of another array with the same features */
      inline __rtc_device void copy(size_t i, const Hits &from, size_t j) const;

      /*! write the hit part of a merged ray (after trace) */
      inline __rtc_device void store(size_t i, const MergedRay &ray) const;

      /*! read a hit into the hit part of given merged ray */
      inline __rtc_device void load(size_t i, MergedRay &ray) const;

      inline __rtc_device uint32_t *wordsOf(size_t i) const
      { return (uint32_t *)(data+i*stride); }
#endif

      uint8_t *data     = nullptr;
      uint32_t features = 0;
      /*! size of each hit, in bytes */
      int      stride   = 0;
    };

  }
}
