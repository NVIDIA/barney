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
      auto rtc = device->rtc;
      h_counters = (QueueCounters*)rtc->allocHost(sizeof(QueueCounters));

      // resize(rayQueueSize);
    }
    
    RayQueue::~RayQueue()
    {
      auto rtc = device->rtc;
      traceAndShadeReadQueue.free(rtc);
      receiveAndShadeWriteQueue.free(rtc);
      if (d_counters) rtc->freeMem(d_counters);
      rtc->freeHost(h_counters);
    }

    void SingleQueue::alloc(rtc::Device *rtc, int size)
    {
      rays = (Ray *)rtc->allocMem(size*sizeof(Ray));
      hits = (Hit *)rtc->allocMem(size*sizeof(Hit));
      states = (PathState *)rtc->allocMem(size*sizeof(PathState));
      hitIDs = (HitIDs *)rtc->allocMem(size*sizeof(HitIDs));
    }
  
    void SingleQueue::free(rtc::Device *rtc)
    {
      if (rays) rtc->freeMem(rays);
      if (hits) rtc->freeMem(hits);
      if (hitIDs) rtc->freeMem(hitIDs);
      if (states) rtc->freeMem(states);
      rays   = 0;
      hits   = 0;
      hitIDs = 0;
      states = 0;
    }
  
    RayQueue::DD RayQueue::getDD() const
    {
      RayQueue::DD dd;

      dd.currentGen.hitIDs
        = traceAndShadeReadQueue.hitIDs;
      dd.currentGen.rays
        = traceAndShadeReadQueue.rays;
      dd.currentGen.hits
        = traceAndShadeReadQueue.hits;
      dd.currentGen.states
        = traceAndShadeReadQueue.states;
      dd.currentGen.numActive
        = numActive;

      dd.nextGen.rays
        = receiveAndShadeWriteQueue.rays;
      dd.nextGen.states
        = receiveAndShadeWriteQueue.states;
      dd.nextGen.counters
        = d_counters;
      
      return dd;
    }

    void RayQueue::readCounters()
    {
      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      rtc->copyAsync(h_counters,d_counters,sizeof(QueueCounters));
      rtc->sync();
      numActive                = h_counters->numActive;
      numCanReportTransparency = h_counters->numCanReportTransparency;
      numShadow                = h_counters->numShadow;
      if (FromEnv::logQueues)
        printf("#bn: ## ray queue read numactive %i\n",numActive);
    }
    
    /*! how many rays are active in the *READ* queue */
    int RayQueue::numActiveRays() const
    {
      return numActive;
    }
    
    void RayQueue::resetWriteQueue()
    {
      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      rtc->memsetAsync(d_counters,0,sizeof(QueueCounters));
      rtc->sync();
    }
    
    void RayQueue::swapAfterGeneration()
    {
      if (FromEnv::logQueues)
        printf("#bn(%i): ## ray queue swap (after generation)\n",
               device->globalRank());
      std::swap(receiveAndShadeWriteQueue.rays, traceAndShadeReadQueue.rays);
      std::swap(receiveAndShadeWriteQueue.hits, traceAndShadeReadQueue.hits);
      std::swap(receiveAndShadeWriteQueue.states, traceAndShadeReadQueue.states);
      std::swap(receiveAndShadeWriteQueue.hitIDs, traceAndShadeReadQueue.hitIDs);
    }

    void RayQueue::swapAfterCycle(int cycleID, int numCycles)
    {
      if (FromEnv::logQueues)
        printf("#bn(%i): ## ray queue swap after cycle (cycle %i/%i)\n",
               device->globalRank(),cycleID,numCycles);
      std::swap(receiveAndShadeWriteQueue.rays, traceAndShadeReadQueue.rays);
      std::swap(receiveAndShadeWriteQueue.hits, traceAndShadeReadQueue.hits);
      std::swap(receiveAndShadeWriteQueue.hitIDs, traceAndShadeReadQueue.hitIDs);
    }
    void RayQueue::swapAfterShade()
    {
      if (FromEnv::logQueues)
        printf("#bn(%i): ## ray queue swap after cycle (after shade)\n",
               device->globalRank());
      std::swap(receiveAndShadeWriteQueue.rays, traceAndShadeReadQueue.rays);
      std::swap(receiveAndShadeWriteQueue.hits, traceAndShadeReadQueue.hits);
      std::swap(receiveAndShadeWriteQueue.states, traceAndShadeReadQueue.states);
      std::swap(receiveAndShadeWriteQueue.hitIDs, traceAndShadeReadQueue.hitIDs);
    }
  
    void RayQueue::resize(int newSize)
    {
      if (newSize <= size) return;
    
      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      traceAndShadeReadQueue.free(rtc);
      receiveAndShadeWriteQueue.free(rtc);

      // if (traceAndShadeReadQueue.rays) 
      //   rtc->freeMem(traceAndShadeReadQueue);
      // if (receiveAndShadeWriteQueue)
      //   rtc->freeMem(receiveAndShadeWriteQueue);

      if (!d_counters) 
        d_counters = (QueueCounters*)rtc->allocMem(sizeof(QueueCounters)); 

      traceAndShadeReadQueue.alloc(rtc,newSize);
      receiveAndShadeWriteQueue.alloc(rtc,newSize);
        
      size = newSize;

      resetWriteQueue();
    }

    /*! re-allocate given array with new size, and copy over the first
        'numToKeep' elements */
    template<typename T>
    static void growArray(rtc::Device *rtc, T *&array,
                          int numToKeep, int newSize)
    {
      T *newArray = (T*)rtc->allocMem(newSize*sizeof(T));
      if (numToKeep > 0) {
        rtc->copyAsync(newArray,array,numToKeep*sizeof(T));
        rtc->sync();
      }
      rtc->freeMem(array);
      array = newArray;
    }
    
    void RayQueue::growAndKeepActiveRays(int newSize)
    {
      if (newSize <= size) return;

      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      rtc->sync();
      if (FromEnv::logQueues)
        printf("#bn(%i): ## growing ray queue from %i to %i\n",
               device->globalRank(),size,newSize);
      
      /* nothing of value in the write queue; free it first to keep peak
         memory usage down */
      receiveAndShadeWriteQueue.free(rtc);
      growArray(rtc,traceAndShadeReadQueue.rays,  numActive,newSize);
      growArray(rtc,traceAndShadeReadQueue.hits,  numActive,newSize);
      growArray(rtc,traceAndShadeReadQueue.states,numActive,newSize);
      growArray(rtc,traceAndShadeReadQueue.hitIDs,numActive,newSize);
      receiveAndShadeWriteQueue.alloc(rtc,newSize);
      
      size = newSize;
    }
    
  }
}

    
