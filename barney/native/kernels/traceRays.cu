// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/render/OptixGlobals.h"
#include "native/Context.h"
#include "native/GlobalModel.h"
#include "native/ModelSlot.h"
#include "native/render/SamplerRegistry.h"
#include "native/render/MaterialRegistry.h"
#include "native/render/RayQueue.h"
#include "native/FromEnv.h"
#include <chrono>

namespace BARNEY_NS {
  namespace native {

    __rtc_global
    void initHits(const rtc::ComputeInterface &ci,
                  const Ray *rays,
                  Hit       *hits,
                  HitIDs    *hitIDs,
                  int        numRays)
    {
#if RTC_DEVICE_CODE
      const int tid = ci.getLaunchIndex().x;
      if (tid >= numRays) return;
      hits[tid] = getHit(makeMergedRay(rays[tid]));
      if (hitIDs)
        hitIDs[tid] = HitIDs();
#endif
    }

    void Context::traceRaysLocally(const std::vector<World *> &worlds,
                                   const std::vector<RaysToTrace> &raysToTrace,
                                   uint32_t rngSeed,
                                   bool initHits)
    {
      // ------------------------------------------------------------------
      // launch all in parallel ...
      // ------------------------------------------------------------------
      OptixGlobals dd;

      for (auto device : devices) {
        SetActiveGPU forDuration(device);
        const RaysToTrace &work = raysToTrace[device->deviceIdx];
        dd.rays      = work.rays;
        dd.hits      = work.hits;
        dd.initHits  = initHits;
        dd.hitIDs    = work.hitIDs;
        dd.numRays   = work.numRays;
        World *world = worlds[device->deviceIdx];
        dd.world     = world->getDD();//,rngSeed);
        dd.accel     = world->getInstanceAccel();
        dd.cutPlane  = activeCutPlane;
#if BARNEY_RTC_CUDA
        // use the (much faster) triangles-only kernels if possible;
        // these can't reject any hits other than for a cut plane
        dd.traceMode = rtc::TRACE_GENERAL;
        if (world->instanceGroup
            && rtc::canUseWideBVH(world->instanceGroup)
            && world->allMaterialsOpaque()) {
          const vec4f &cp = activeCutPlane;
          const bool haveCutPlane
            =  cp.w > -1e28f
            && (cp.x != 0.f || cp.y != 0.f || cp.z != 0.f || cp.w < 0.f);
          dd.traceMode
            = haveCutPlane
            ? rtc::TRACE_TRIANGLES_CUT
            : rtc::TRACE_TRIANGLES;
        }
        dd.shadowAnyHit = !FromEnv::explicitlyDisabled("shadowAnyHit");
#endif

        if (FromEnv::logQueues) {
          std::stringstream ss;
          ss << "#bn(" << myRank() << "): ## ray queue kernel TRACE rays " << dd.rays << std::endl;
          ss << "#bn(" << myRank() << "): ## ray queue kernel TRACE hit ids " << dd.hitIDs << std::endl;
          std::cout << ss.str();
        }
        
        if (dd.numRays == 0 || dd.accel == 0) {
          /* iw - it's perfectly valid for an app to 'render' a model
             that's empty, so it's possible that dd.world is 0. Just
             skip calling the trace kernel, which may not like getting
             called with size 0. But the rays' hits still have to be
             valid. */
          if (dd.numRays > 0 && initHits)
            __rtc_launch(device->rtc,
                         native::initHits,
                         divRoundUp(dd.numRays,1024),1024,
                         (const Ray *)work.rays,
                         work.hits,
                         work.hitIDs,
                         work.numRays);
        } else {
          int bs = 256;
          int nb = divRoundUp(dd.numRays,bs);
          if (nb)
            device->traceRays->launch(/* bs,nb intentionally inverted:
                                         always have 1024 in width: */
                                      vec2i(bs,nb),
                                      &dd);
        }
      }

      // ------------------------------------------------------------------
      // now also emit all whole-wave kernels. these have to run
      // _after_ the trace launch above has completed, since they read
      // and write the same rays (they clip against, and may shorten,
      // ray.tMax). note the trace launch may not be on the same stream
      // as __rtc_launch'ed compute kernels (eg, on optix it runs on
      // the launch params' own stream), so we have to explicitly sync
      // first - but only on devices that actually have any whole-wave
      // kernels to run. also note this has to happen even if the
      // world has no instance accel (dd.accel==0): a world may
      // consist only of whole-wave-kernel objects.
      // ------------------------------------------------------------------
      for (auto device : devices) {
        World *world = worlds[device->deviceIdx];
        if (!world || world->wholeWaveInstances.empty()) continue;
        
        const RaysToTrace &work = raysToTrace[device->deviceIdx];
        const int numRays = work.numRays;
        if (numRays == 0) continue;
        
        SetActiveGPU forDuration(device);
        device->rtc->sync();
        for (auto &wwi : world->wholeWaveInstances)
          wwi.second->run(device,wwi.first,work.rays,work.hits,numRays);
      }
      
      // ------------------------------------------------------------------
      // ... and sync 'til all are done
      // ------------------------------------------------------------------
      for (auto device : devices) {
        SetActiveGPU forDuration(device);
        device->rtc->sync();
      }
      if (FromEnv::logQueues) {
        std::stringstream ss;
        ss << "#bn(" << myRank() << "): ## ray queue kernel TRACE DONE" << std::endl;
        std::cout << ss.str();
      }
    }

  }
} // ::BARNEY_NS

 
