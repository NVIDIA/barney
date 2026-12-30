// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/render/RayQueue.h"
#include "native/Context.h"
#include "native/FromEnv.h"

namespace BARNEY_NS {
  namespace native {
    
    RayQueue::RayQueue(Device *device)
      : device(device)
    {
      h_counters
        = (QueueCounters*)device->rtc->allocHost(sizeof(QueueCounters));
    }
    
    RayQueue::~RayQueue()
    {
      freeArray(device,emitRays);
      freeArray(device,emitStates);
      freeArray(device,tracedStates);
      freeArray(device,d_counters);
      device->rtc->freeHost(h_counters);
    }

    void RayQueue::alloc(int newSize)
    {
      if (newSize == size) return;
      
      SetActiveGPU forDuration(device);
      freeArray(device,emitRays);
      freeArray(device,emitStates);
      freeArray(device,tracedStates);
      allocArray(device,emitRays,newSize);
      allocArray(device,emitStates,newSize);
      allocArray(device,tracedStates,newSize);
      if (!d_counters)
        allocArray(device,d_counters,1);
      size = newSize;
    }
    
    RayQueue::DD RayQueue::getDD() const
    {
      RayQueue::DD dd;
      dd.rays          = traced.rays;
      dd.hits          = traced.hits;
      dd.hitIDs        = traced.hitIDs;
      dd.states        = tracedStates;
      dd.numRays       = numActive;
      dd.emit.rays     = emitRays;
      dd.emit.states   = emitStates;
      dd.emit.counters = d_counters;
      return dd;
    }

    void RayQueue::beginEmit()
    {
      SetActiveGPU forDuration(device);
      std::swap(emitStates,tracedStates);
      device->rtc->memsetAsync(d_counters,0,sizeof(QueueCounters));
    }

    void RayQueue::finishEmit()
    {
      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      rtc->copyAsync(h_counters,d_counters,sizeof(QueueCounters));
      rtc->sync();
      numActive  = h_counters->numActive;
      sumWeights = h_counters->sumWeights;
      assert(numActive  <= size);
      assert(sumWeights <= size);
      if (FromEnv::logQueues)
        printf("#bn(%i): ## ray queue: shade emitted %i rays, weight %i\n",
               device->globalRank(),numActive,sumWeights);
    }

    int RayQueue::numPrimaryRaysWeCanAdd(bool canBlend) const
    {
      return std::min(size-numActive,
                      (size-sumWeights)
                      / weightOfStraightRay(canBlend
                                            ? maxTransparencySteps : 0));
    }
    
  }
}
