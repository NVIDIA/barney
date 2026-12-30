// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/DeviceGroup.h"
#include "native/render/Ray.h"
#include "native/render/HitIDs.h"

namespace BARNEY_NS {
  namespace native {

    /*! allocate, or free, an array of given type on given device;
        freeing also sets the pointer to null, and accepts null */
    template<typename T>
    inline void allocArray(Device *device, T *&array, size_t count)
    { array = (T*)device->rtc->allocMem(count*sizeof(T)); }
    
    template<typename T>
    inline void freeArray(Device *device, T *&array)
    { if (array) device->rtc->freeMem(array); array = nullptr; }
    
    /*! device-side (atomically incremented) counters for the rays
        written into the emit queue */
    struct QueueCounters {
      /*! number of rays written, of any kind; ie, next write position */
      int numActive;
      /*! sum of all these rays' weights, see RayQueue */
      int sumWeights;
    };

    /*! the rays (and their paths' states) that a given device is
        currently working on.

        Every wave works as follows: shade (which only writes secondary
        rays) and then ray gen (which adds new primary rays) write into
        the 'emit' queue. The global trace then traces those rays, in
        whichever way it wants to, and with whatever other buffers that
        takes; and then tells shade where to find those rays and their
        hits. By then the emit queue has to be available for shade to
        write new rays into.

        Queues never grow within a frame, see Context::allocRayQueues().
        BARNEY_MAX_RAY_QUEUE_SIZE is the maximum number of rays for an
        entire island, because in all2all every device has to receive
        the rays from all devices in its island; every device gets the
        same share of that.

        To make sure that queues cannot overflow, every ray has a
        weight that says how many rays its path can turn into at any
        time in the future: a straight-visibility ray that can still go
        through k transparent surfaces can become up to k+1 paths, with
        up to two rays (bounce and shadow) each; bounce rays are a
        single such path; and shadow rays never spawn anything:

          straight ray : 2*(k+1),  bounce ray : 2,  shadow ray : 0

        Shading a ray never creates rays of more total weight than that
        ray had, and also never creates more _rays_ than that. So if
        the weights of all rays do not exceed the queue size then no
        future wave can ever overflow, and whatever is left can be used
        for new primary rays. */
    struct RayQueue {
      
      static constexpr int weightOfBounceRay = 2;
      static inline __rtc_both int weightOfStraightRay(int numStepsLeft)
      { return 2*(numStepsLeft+1); }
      
      /*! what shade needs to know about the queue */
      struct DD {
        /*! rays to be shaded; read only */
        const Ray       *rays;
        Hits             hits;
        /*! may be null if no ray in this wave needs them */
        const HitIDs    *hitIDs;
        const PathState *states;
        int              numRays;

        /*! where to write secondary rays to */
        struct {
          Ray           *rays;
          PathState     *states;
          QueueCounters *counters;
        } emit;
      };
      
      RayQueue(Device *device);
      ~RayQueue();

      DD getDD() const;

      /*! allocate queues of given size; does nothing if that's already
          the case */
      void alloc(int size);
      
      /*! to be called before shade writes into the emit queue: makes
          the emitted rays' states the ones that shade will read, and
          resets the counters */
      void beginEmit();
      
      /*! read back how many rays got emitted */
      void finishEmit();

      /*! how many new primary rays can be added to the emit queue
          without any risk of ever overflowing. canBlend says whether
          any of those may be for a pixel's first sample, the only one
          that can turn into more than one path */
      int numPrimaryRaysWeCanAdd(bool canBlend) const;

      // ------------------------------------------------------------------
      // the emit queue: where ray gen and shade write to, and where
      // global trace gets its rays from
      // ------------------------------------------------------------------
      Ray       *emitRays   = nullptr;
      PathState *emitStates = nullptr;
      /*! how many rays are in the emit queue */
      int        numActive  = 0;
      /*! sum of weights of all rays that shade wrote */
      int        sumWeights = 0;

      // ------------------------------------------------------------------
      // what shade reads from
      // ------------------------------------------------------------------
      /*! rays, hits, and hit IDs (the latter only if requested) of the
          emitted rays, in the same order they got emitted in. these are
          not ours, but point to wherever the global trace has them */
      struct {
        const Ray    *rays   = nullptr;
        Hits          hits;
        const HitIDs *hitIDs = nullptr;
      } traced;
      PathState *tracedStates = nullptr;
      
      /*! max number of rays; the same for all devices in an island */
      int size = 0;

      QueueCounters *d_counters = nullptr;
      QueueCounters *h_counters = nullptr;

      Device *const device;
    };

  }
}
