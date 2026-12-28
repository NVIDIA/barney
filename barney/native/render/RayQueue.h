// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/DeviceGroup.h"
#include "native/render/Ray.h"
#include "native/render/HitIDs.h"

namespace BARNEY_NS {
  namespace native {
    
    struct SingleQueue {
      void alloc(rtc::Device *rtc, int size);
      void free(rtc::Device *rtc);
    
      /*! the actual rays, will all need to be sent every cycle */
      Ray    *rays   = nullptr;

      /*! the (closest so far) hit for each ray; written by trace,
          and also sent every cycle */
      Hit    *hits   = nullptr;
    
      /*! must be sent over the network, but only for generation 0 */
      HitIDs *hitIDs = nullptr;
    
      /*! information we track per ray, but which will NOT be sent over
        the network */
      PathState *states = nullptr;
    };
  
    /*! device-side (atomically incremented) counters for the rays
        written into a queue */
    struct QueueCounters {
      /*! number of rays written, of any kind; ie, next write position */
      int numActive;
      /*! how many of those have MergedRay::canReportTransparency set */
      int numCanReportTransparency;
      /*! how many of those are shadow rays */
      int numShadow;
      /*! used by computeExactShadeOutputBound() */
      int shadeOutputBound;
    };
    
    struct RayQueue {
      
      /*! device data for a given ray queue, tracking both current ray
          queue (the one we're currently shading and/or tracing) as
          well as a secondary queue to write newly generated rays into
          (for raygen or shade output) */
      struct DD {
        struct {
          /*! depth and inst/prim/obj IDs of closest surface or volume
              _irrespective of opacity or stochastic sampling. during
              distributed trace these do need to get tracked/reduced
              across all GPUs */
          HitIDs    *hitIDs;
          
          /*! the actual rays. during distributed trace these do
              need to get sent to all GPUs */
          Ray       *rays;

          /*! the hits for these rays. during distributed trace these
              do need to get tracked/reduced across all GPUs */
          Hit       *hits;
          
          /*! hit-independent shading state that is _only_ relevant to
              shading, not during trace or intersection - and which
              thus does _not_ have to be tracked/reduced across
              different gpus */
          PathState *states;
          
          /*! number of rays in this queue */
          int numActive;
        } /* !current generation of rays; the one we're currently
             tracing or shading */currentGen;
        
        struct {
          /*! only rays; ray gen and shade never write hits */
          Ray       *rays;
          PathState *states;
          /*! atomically writable counters that track what got written
              into this queue */
          QueueCounters *counters;
        } nextGen;
      };
      
      RayQueue(Device *device);
      ~RayQueue();

      DD getDD() const;
      
      /*! read back the device-side counters, and set numActive etc
          accordingly */
      void readCounters();

      /*! upper bound for how many rays shading the current rays can
          generate, using only the ray counts we already have: shadow
          rays never spawn anything, other rays can spawn a bounce and a
          shadow ray, and those that can report transparency also a
          transparency ray */
      int cheapShadeOutputBound() const
      {
        return 2*(numActive-numShadow) + numCanReportTransparency;
      }
      /*! same, but looks at the actual hits, which for most frames is a
          lot less; can only be called between trace and shade */
      int computeExactShadeOutputBound();

      /*! how many rays are active in the *READ* queue */
      int numActiveRays() const;
    
      QueueCounters *h_counters = 0;

      /*! the read queue, where local kernels operating on rays (trace
        and shade) can read rays from. this is actually a misnomer
        becasue both shade and trace can actually modify trays (and
        thus, strictly speaking, are 'writing' to those rays), but
        haven't yet found a better name */
      SingleQueue traceAndShadeReadQueue;

      /*! the queue where local kernels that write *new* rays
        (ie, ray gen and shading) will write their rays into */
      SingleQueue receiveAndShadeWriteQueue;

      /*! counters (including current write position) for the write
        queue (during shading and ray generation) */
      QueueCounters *d_counters = 0;
    
      /*! how many rays are active in the *READ* queue */
      int  numActive = 0;
      /*! how many of the active rays can report transparency */
      int  numCanReportTransparency = 0;
      /*! how many of the active rays are shadow rays */
      int  numShadow = 0;
      int  size      = 0;

      Device *device = 0;

      void resetWriteQueue();

      /*! swap the two ray queues, where the just received queue becomes
        the new trace queue, etc

        - primID/instID/objID need ONLY be sent along for the first generation

        - shade info will always remain on the rank that generated.
      */
      void swapAfterShade();
      void swapAfterGeneration();
      void swapAfterCycle(int cycleID, int numCycles);

      /*! make sure queues are at least this large; discards all rays */
      void resize(int newSize);

      /*! make sure queues are at least this large, but keep all rays,
          hits, etc in the *READ* queue. */
      void growAndKeepActiveRays(int newSize);
    };

  }
}
