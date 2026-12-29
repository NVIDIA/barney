// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/material/DeviceMaterial.h"
#include "native/render/Sampler.h"
#include "native/render/HitAttributes.h"
#include "barney_rtc.h"
#include "native/render/World.h"
#include "native/render/HitIDs.h"

namespace BARNEY_NS {
  namespace native {

    /*! defines all constant global launch parameter data. The struct
      type itself is also defined on the host (so its contents can
      be marshalled there, but the 'get()' method can only be
      available in device programs

      note: the optixgloals *struct* shuld be visible on the host so
      host knows how to marshal data for device; but the
      implementation parts (asking for pointer to globals) should only
      be able in device programs
    */
    struct OptixGlobals {
#if BARNEY_DEVICE_PROGRAM
// #if RTC_DEVICE_CODE
      static inline __rtc_device
      const OptixGlobals &get(const rtc::TraceInterface &dev);

      /*! Returns true if a hit at parameter hit_t is on the invisible
        side of the cutting plane and should be rejected. */
      static inline __rtc_device
      bool hitOnInvisibleSide(const OptixGlobals &globals,
                              float hit_t,
                              const rtc::TraceInterface &ti)
      {
        const vec4f &cp = globals.cutPlane;
        if (cp.w <= -1e28f) return false;
        vec3f hitPos = (vec3f)ti.getWorldRayOrigin()
          + hit_t * (vec3f)ti.getWorldRayDirection();
        return dot(vec3f(cp.x, cp.y, cp.z), hitPos) + cp.w < 0.f;
      }

      /*! has to be called for every hit that gets written to the ray, to
          also record that hit's IDs (if this ray needs them) */
      static inline __rtc_device
      void recordHitIDs(const OptixGlobals &globals,
                        const MergedRay &ray,
                        const rtc::TraceInterface &ti,
                        int primID, int instID, int userID)
      {
        if (!globals.hitIDs || !ray.writesAuxChannels) return;
        const int rayID
          = ti.getLaunchIndex().x
          + ti.getLaunchDims().x
          * ti.getLaunchIndex().y;
        HitIDs &out = globals.hitIDs[rayID];
        out.primID = primID;
        out.instID
          = globals.world.instIDToUserInstID
          ? globals.world.instIDToUserInstID[instID]
          : instID;
        out.objID  = userID;
      }
#endif

      /*! the rays for the traceRays() kernel to trace */
      Ray             *rays;
      /*! the hits for these rays; trace writes the closest hit it
          found into these */
      Hit             *hits;
      /*! if true, trace starts every ray with no hit yet (and ignores
          what's in hits[]); if false, trace starts from the hit
          already in hits[], and only replaces it with a closer one
          (this is what the ray-cycling methods use for all but the
          first trace) */
      int              initHits;
      /*! IDs for each of the hits; null if no ray needs them */
      HitIDs          *hitIDs;

      /*! number of ryas in the queue */
      int              numRays;

      /*! this device's world to trace rays into */
      rtc::AccelHandle accel;
      World::DD        world;

      /*! cutting plane (nx,ny,nz,d); disabled when w <= -1e28 */
      vec4f            cutPlane{0.f, 0.f, 0.f, -1e30f};

#if BARNEY_RTC_CUDA
      /*! which trace kernel(s) to use */
      rtc::TraceMode   traceMode = rtc::TRACE_GENERAL;
      /*! whether shadow rays can stop at the first hit they find,
          rather than looking for the closest one */
      int              shadowAnyHit = 0;
#endif
    };

#if BARNEY_DEVICE_PROGRAM
// #if RTC_DEVICE_CODE
    inline __rtc_device
    const OptixGlobals &OptixGlobals::get(const rtc::TraceInterface &ti)
    {
      return *(OptixGlobals*)ti.getLPData();
    }
#endif
    
  }
}
