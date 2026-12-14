// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/common/barney-common.h"
#include "native/common/math.h"
#include <helium/helium_math.h>
#include <anari/anari_cpp.hpp>
// std
#include <cmath>
#include <cstring> // for std::memcpy()
#include <iostream>

#ifndef BARNEY_NS
# error "BARNEY_NS not defined"
#endif

namespace BARNEY_NS {
  namespace anari {
  
    // namespace math = ::anari::math;
    namespace math { using namespace ::anari::math; }
    using ::anari::DataType;
    using ::anari::sizeOf;
    using ::anari::toString;
    using ::anari::radians;
    using ::anari::degrees;
    using ::anari::isObject;
    using namespace owl::common;
    
    /*! banari-only helper function to set a anari vector type */
    inline void bnSetVec(BNObject o, const char *n, math::int3 v)
    { bnSet3i(o,n,v.x,v.y,v.z); }
  
    /*! banari-only helper function to set a anari vector type */
    inline void bnSetVec(BNObject o, const char *n, math::float3 v)
    { bnSet3f(o,n,v.x,v.y,v.z); }

    /*! banari-only helper function to set a anari vector type */
    inline void bnSetVec(BNObject o, const char *n, math::float4 v)
    { bnSet4f(o,n,v.x,v.y,v.z,v.w); }

  
    struct box1
    {
      float lower, upper;
      box1 &insert(float v)
      {
        lower = fminf(lower, v);
        upper = fmaxf(upper, v);
        return *this;
      }
    };

    struct box3
    {
      math::float3 lower, upper;

      box3() { invalidate(); }
      box3(const math::float3 &l, const math::float3 &u) : lower(l), upper(u) {}

      void invalidate()
      {
        lower = math::float3(BARNEY_INF, BARNEY_INF, BARNEY_INF);
        upper = math::float3(-BARNEY_INF, -BARNEY_INF, -BARNEY_INF);
      }

      box3 &insert(math::float3 v)
      {
        lower.x = fminf(lower.x, v.x);
        lower.y = fminf(lower.y, v.y);
        lower.z = fminf(lower.z, v.z);
        upper.x = fmaxf(upper.x, v.x);
        upper.y = fmaxf(upper.y, v.y);
        upper.z = fmaxf(upper.z, v.z);
        return *this;
      }

      box3 &insert(const box3 b)
      {
        // note inserting b.lower and b.upper as points would produce an
        // infinitely large box if b is empty
        lower = linalg::min(lower, b.lower);
        upper = linalg::max(upper, b.upper);
        return *this;
      }
    };

    struct box3i
    {
      math::int3 lower, upper;
    };

    inline std::ostream &operator<<(std::ostream &o, bn_float3 v)
    {
      o << "(" << v.x << "," << v.y << "," << v.z << ")";
      return o;
    }
    inline std::ostream &operator<<(std::ostream &o, bn_float4 v)
    {
      o << "(" << v.x << "," << v.y << "," << v.z << "," << v.w << ")";
      return o;
    }
    inline std::ostream &operator<<(std::ostream &o, anari::math::float3 v)
    {
      o << "(" << v.x << "," << v.y << "," << v.z << ")";
      return o;
    }
    inline std::ostream &operator<<(std::ostream &o, anari::math::float4 v)
    {
      o << "(" << v.x << "," << v.y << "," << v.z << "," << v.w << ")";
      return o;
    }

    ///////////////////////////////////////////////////////////////////////////////
    // ANARITypeFor type trait mappings ///////////////////////////////////////////
    ///////////////////////////////////////////////////////////////////////////////
  }
}

namespace anari {
  ANARI_TYPEFOR_SPECIALIZATION(BARNEY_NS::anari::box1, ANARI_FLOAT32_BOX1);
  ANARI_TYPEFOR_SPECIALIZATION(BARNEY_NS::anari::box3, ANARI_FLOAT32_BOX3);
  ANARI_TYPEFOR_SPECIALIZATION(BARNEY_NS::anari::box3i, ANARI_INT32_BOX3);
}

// #ifdef ANARI_BARNEY_MATH_DEFINITIONS
// BARNEY_ANARI_TYPEFOR_DEFINITION(BARNEY_NS::anari::box1);
// BARNEY_ANARI_TYPEFOR_DEFINITION(BARNEY_NS::anari::box3);
// BARNEY_ANARI_TYPEFOR_DEFINITION(BARNEY_NS::anari::box3i);
// #endif
