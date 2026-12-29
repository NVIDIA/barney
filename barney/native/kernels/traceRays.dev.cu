// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/render/OptixGlobals.h"
#include "native/Context.h"
#include "native/GlobalModel.h"
#include "native/ModelSlot.h"
#include "native/render/SamplerRegistry.h"
#include "native/render/MaterialRegistry.h"
#include "native/geometry/TrianglesPrograms.h"

RTC_DECLARE_GLOBALS(BARNEY_NS::native::OptixGlobals);

namespace BARNEY_NS {
  namespace native {

    struct TraceRays {
#if RTC_DEVICE_CODE
      inline __rtc_device static 
      void run(rtc::TraceInterface &ti);
#endif
      
#if BARNEY_RTC_CUDA
      /*! which kernel(s) to use for the given (host-side) launch params */
      static rtc::TraceMode getTraceMode(const void *h_lpData)
      { return ((const OptixGlobals *)h_lpData)->traceMode; }

# if RTC_DEVICE_CODE
      /*! triangles-only worlds: find each ray's closest hit ... */
      template<bool haveCutPlane>
      static inline __rtc_device
      void traverse(const void *lpData, rtc::TriangleHit *triangleHits);

      /*! same, but for worlds with materials that aren't opaque; with
          or without cut plane */
      static inline __rtc_device
      void traverseAlpha(const void *lpData, rtc::TriangleHit *triangleHits);

      template<bool haveCutPlane, typename Filter>
      static inline __rtc_device
      void traverseWith(const OptixGlobals &lp,
                        int rayID,
                        rtc::TriangleHit *triangleHits,
                        const Filter &filter);
      
      /*! ... and then write that hit's data */
      static inline __rtc_device
      void resolve(const void *lpData, const rtc::TriangleHit *triangleHits);
# endif
#endif
    };

#if RTC_DEVICE_CODE
    inline __rtc_device  
    void TraceRays::run(rtc::TraceInterface &ti)
    {
      const int rayID
        = ti.getLaunchIndex().x
        + ti.getLaunchDims().x
        * ti.getLaunchIndex().y;

      auto &lp = OptixGlobals::get(ti);

      if (rayID >= lp.numRays)
        return;
      
      /* the device programs still operate on merged rays, so build
         one from this ray (and, if we're continuing a previous
         trace, from the closest hit found so far) */
      MergedRay ray
        = lp.initHits
        ? makeMergedRay(lp.rays[rayID])
        : makeMergedRay(lp.rays[rayID],lp.hits[rayID]);
      
      if (lp.initHits && lp.hitIDs && ray.writesAuxChannels)
        lp.hitIDs[rayID] = HitIDs();
      
      vec3f dir = ray.dir;
      if (dir.x == 0.f) dir.x = 1e-6f;
      if (dir.y == 0.f) dir.y = 1e-6f;
      if (dir.z == 0.f) dir.z = 1e-6f;
      ti.traceRay(lp.accel,
                  ray.org,
                  dir,
                  0.f,
                  ray.tMax,
                  /* PRD */
                  (void *)&ray);

      lp.hits[rayID] = getHit(ray);
      /* volumes and other stochastic geometry advance the ray's
         random number seed during trace; keep that, so shading (and
         any further trace) doesn't re-use the same random numbers */
      lp.rays[rayID].rngSeed = ray.rngSeed;
    }

# if BARNEY_RTC_CUDA
    template<bool haveCutPlane, typename Filter>
    inline __rtc_device
    void TraceRays::traverseWith(const OptixGlobals &lp,
                                 int rayID,
                                 rtc::TriangleHit *triangleHits,
                                 const Filter &filter)
    {
      const Ray &ray = lp.rays[rayID];
      const vec3f org = ray.org;
      // same as what run() and traceRay() do
      vec3f dir = ray.dir;
      if (fabsf(dir.x) < 1e-6f) dir.x = 1e-6f;
      if (fabsf(dir.y) < 1e-6f) dir.y = 1e-6f;
      if (fabsf(dir.z) < 1e-6f) dir.z = 1e-6f;
      float t0 = 0.f;
      float t1 = lp.initHits ? ray.tMax : lp.hits[rayID].tHit;
      const bool anyHit = lp.shadowAnyHit && ray.isShadowRay;
      if (anyHit && !lp.initHits
          && lp.hits[rayID].bsdfType != PackedBSDF::INVALID)
        // already know this one is occluded
        t1 = 0.f;
      
      vec4f cutPlane = lp.cutPlane;
      if (haveCutPlane) {
        // a disabled plane must not reject anything
        if (cutPlane.w <= -1e28f)
          cutPlane = vec4f(0.f);
        // clip the ray to the visible side, so we don't have to
        // traverse what is on the other one. Still have to test the
        // hits, because of precision.
        const vec3f n(cutPlane.x,cutPlane.y,cutPlane.z);
        const float side = dot(n,org) + cutPlane.w;
        const float s = dot(n,dir);
        if (side < 0.f) {
          if (s <= 0.f) t1 = 0.f;
          else t0 = -side/s;
        } else if (s < 0.f)
          t1 = min(t1,-side/s);
      }
      if (t1 <= t0)
        triangleHits[rayID].primID = -1;
      else
        triangleHits[rayID]
          = rtc::tri::trace<haveCutPlane>(lp.accel,org,dir,t0,t1,
                                          anyHit,cutPlane,filter);
    }

    template<bool haveCutPlane>
    inline __rtc_device
    void TraceRays::traverse(const void *lpData, rtc::TriangleHit *triangleHits)
    {
      const OptixGlobals &lp = *(const OptixGlobals *)lpData;
      const int rayID = threadIdx.x + blockIdx.x * blockDim.x;
      if (rayID < lp.numRays)
        traverseWith<haveCutPlane>(lp,rayID,triangleHits,
                                   rtc::tri::AcceptAll());
    }

    inline __rtc_device
    void TraceRays::traverseAlpha(const void *lpData,
                                  rtc::TriangleHit *triangleHits)
    {
      const OptixGlobals &lp = *(const OptixGlobals *)lpData;
      const int rayID = threadIdx.x + blockIdx.x * blockDim.x;
      if (rayID >= lp.numRays)
        return;

      Ray &ray = lp.rays[rayID];
      const bool isShadowRay = ray.isShadowRay;
      const bool canReportTransparency = ray.canReportTransparency;
      RNGSeed rngSeed = ray.rngSeed;
      auto filter = [&](const rtc::TriangleHit &hit) -> bool {
        rtc::TraceInterface ti;
        ti.lpData = lpData;
        ti.setCurrentHit(lp.accel,hit);
        return TrianglesPrograms::acceptHit(ti,isShadowRay,
                                            canReportTransparency,rngSeed);
      };
      traverseWith<true>(lp,rayID,triangleHits,filter);
      // same as in run(): don't re-use the same random numbers
      ray.rngSeed = rngSeed;
    }

    inline __rtc_device
    void TraceRays::resolve(const void *lpData,
                            const rtc::TriangleHit *triangleHits)
    {
      const OptixGlobals &lp = *(const OptixGlobals *)lpData;
      const int rayID = threadIdx.x + blockIdx.x * blockDim.x;
      if (rayID >= lp.numRays)
        return;

      const rtc::TriangleHit triangleHit = triangleHits[rayID];
      const bool foundHit = triangleHit.primID >= 0;
      // if we were continuing a previous trace, and found nothing
      // closer, then the hit we already have stays valid.
      if (!foundHit && !lp.initHits)
        return;
      
      MergedRay ray = makeMergedRay(lp.rays[rayID]);
      if (lp.initHits && lp.hitIDs && ray.writesAuxChannels)
        lp.hitIDs[rayID] = HitIDs();
      if (foundHit) {
        rtc::TraceInterface ti;
        ti.lpData = lpData;
        ti.setCurrentHit(lp.accel,triangleHit);
        TrianglesPrograms::processHit<false>(ti,ray);
      }
      lp.hits[rayID] = getHit(ray);
    }
# endif
#endif
  
    RTC_EXPORT_TRACE2D(traceRays,native::TraceRays);
  }
}

