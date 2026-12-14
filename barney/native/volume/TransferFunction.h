// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/DeviceGroup.h"
#include "native/Object.h"

namespace BARNEY_NS {
  namespace native {

    struct TransferFunction : public Object {
      struct DD {
        /*! maps given scalar through this trnasfer function, and
          returns /opacity-times-density value for that scalar. scalars
          outside the specified domain get mapped to the boundary
          values; values inside the domain get linearly interpolated
          from the array of values.  Mind: 'w' component of returned
          value is a *density*, not a alpha-opacity! */
        inline __rtc_device
        vec4f map(float s, bool dbg=false) const;

        /*! compute the majorant (max opacity times baseDensity) for
          given range of scalar values */
        inline __rtc_device
        float majorant(range1f r, bool dbg = false) const;

        rtc::float4  *values;
        range1f  domain;
        float    baseDensity;
        int      numValues;
      };

      TransferFunction(Device *device);
      // Context *context,
      //                  const DevGroup::SP &devices);
      ~TransferFunction() override;

      /*! get cuda-usable device-data for given device ID (relative to
        devices in the devgroup that this gris is in */
      DD getDD();
    
      void set(const range1f &domain,
               const std::vector<vec4f> &values,
               float baseDensity);

      // struct PLD {
      struct {
        rtc::Buffer        *valuesBuffer = 0;
      } rtc;
    // };
      // PLD *getPLD(Device *device);
      // std::vector<PLD> perLogical;
    
      range1f             domain = { 0.f, 1.f };
      std::vector<vec4f>  values;
      float               baseDensity;
    };



    /*! maps given scalar through this trnasfer function, and returns
      opacity-times-density value for that scalar. scalars outside the
      specified domain get mapped to the boundary values; values inside
      the domain get linearly interpolated from the array of values.
      Mind: 'w' component of returned value is a *density*, not a
      alpha-opacity! */
    inline __rtc_device
    vec4f TransferFunction::DD::map(float s, bool dbg) const
    {
      // if (dbg) printf("mapping %f into %f %f\n",
      //                 s,domain.lower,domain.upper);
      float f = (s-domain.lower)/domain.span();
      f = clamp(f,0.f,1.f);
      f *= (numValues-1);

      // if (dbg) printf("rel %f\n",f);
    
      // (there may be only a single value)
      int idx = max(0,min(int(f),numValues-2));
      f -= idx;

                    
      vec4f v0 = rtc::load(values[idx]);
      vec4f v1 = rtc::load(values[min(idx+1,numValues-1)]);
      vec4f r = (1.f-f)*v0 + f*v1;
      r.w *= baseDensity;
      return r;
    }


    /*! compute the majorant (max opacity times baseDensity) for
      given range of scalar values */
    inline __rtc_device
    float TransferFunction::DD::majorant(range1f r, bool dbg) const
    {
      if (r.lower > r.upper) return 0.f;
    
      float f_lo = (r.lower-domain.lower)/domain.span();
      float f_hi = (r.upper-domain.lower)/domain.span();
      f_lo = clamp(f_lo,0.f,1.f);
      f_hi = clamp(f_hi,0.f,1.f);
      f_lo *= (numValues-1);
      f_hi *= (numValues-1);
      // (there may be only a single value)
      int idx0_lo = max(0,min(int(f_lo),numValues-2));
      int idx0_hi = max(0,min(int(f_hi),numValues-2));
      int idx1_lo = min(idx0_lo+1,numValues-1);
      int idx1_hi = min(idx0_hi+1,numValues-1);
      f_lo -= idx0_lo;
      f_hi -= idx0_hi;

      float lerp_lo = (1.f-f_lo)*values[idx0_lo].w + f_lo*values[idx1_lo].w;
      float lerp_hi = (1.f-f_hi)*values[idx0_hi].w + f_hi*values[idx1_hi].w;
    
      float m = 0.f;
      m = max(m,lerp_lo);
      m = max(m,lerp_hi);
      for (int i=idx0_lo+1;i<=idx0_hi;i++)
        m = max(m,values[i].w);
      return m * baseDensity;
    }

  }
}
