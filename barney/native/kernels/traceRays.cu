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

    void Context::traceRaysLocally(const std::vector<World *> &worlds,
                                   uint32_t rngSeed,
                                   bool needHitIDs,
                                   bool initHits)
    {
      // ------------------------------------------------------------------
      // launch all in parallel ...
      // ------------------------------------------------------------------
      OptixGlobals dd;

      for (auto device : devices) {
        SetActiveGPU forDuration(device);
        dd.rays      = device->rayQueue->traceAndShadeReadQueue.rays;
        dd.hits      = device->rayQueue->traceAndShadeReadQueue.hits;
        dd.initHits  = initHits;
        dd.hitIDs
          = needHitIDs
          ? device->rayQueue->traceAndShadeReadQueue.hitIDs
          : 0;
        dd.numRays   = device->rayQueue->numActive;
        World *world = worlds[device->deviceIdx];
        dd.world     = world->getDD();//,rngSeed);
        dd.accel     = world->getInstanceAccel();
        dd.cutPlane  = activeCutPlane;

        if (FromEnv::logQueues) {
          std::stringstream ss;
          ss << "#bn(" << myRank() << "): ## ray queue kernel TRACE rays " << dd.rays << std::endl;
          ss << "#bn(" << myRank() << "): ## ray queue kernel TRACE hit ids " << dd.hitIDs << " need = " << int(needHitIDs) << std::endl;
          std::cout << ss.str();
        }
        
        if (dd.numRays == 0 || dd.accel == 0) {
          /* iw - it's perfectly valid for an app to 'render' a model
             that's empty, so it's possible that dd.world is 0. Just
             skip calling the trace kernel, which may not like getting
             called with size 0 */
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
        
        int numRays = device->rayQueue->numActive;
        if (numRays == 0) continue;
        
        SetActiveGPU forDuration(device);
        device->rtc->sync();
        Ray *d_rays = device->rayQueue->traceAndShadeReadQueue.rays;
        Hit *d_hits = device->rayQueue->traceAndShadeReadQueue.hits;
        for (auto &wwi : world->wholeWaveInstances)
          wwi.second->run(device,wwi.first,d_rays,d_hits,numRays);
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

 
