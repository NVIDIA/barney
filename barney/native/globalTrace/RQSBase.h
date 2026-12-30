// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/Context.h"
#include "native/render/Ray.h"
#include "native/render/HitIDs.h"

namespace BARNEY_NS {
  namespace native {

    /*! implements global tracing using ray queue cycling, but leaving
      it abstract how exactly a ray queue is cycled to another device
      (allowing to instantiate that for both cudamemcpy and mpi
      send/recv */
    struct RQSBase : public GlobalTraceImpl
    {
      struct PLD {
        const WorkerTopo::Device *myDev;
        const WorkerTopo::Device *sendPartner;
        const WorkerTopo::Device *recvPartner;

        /*! the rays, hits, and hit IDs (if required) that this device
            is currently tracing */
        Ray    *rays   = nullptr;
        Hit    *hits   = nullptr;
        HitIDs *hitIDs = nullptr;
        int     numRays = 0;

        /*! where to receive those that get forwarded to us. for rays
            we use the emit queue for that, which isn't otherwise used
            during trace */
        Hit    *recvHits   = nullptr;
        HitIDs *recvHitIDs = nullptr;
        int     numRecv    = 0;
      };
      PLD *getPLD(Device *device);

      std::vector<PLD> perLogical;
    
      RQSBase(Context *context);
      ~RQSBase() override;

      void freeBuffers() override;

      void traceRays(const std::vector<World *> &worlds,
                     uint32_t rngSeed,
                     bool needHitIDs) override;

      /*! have every device send its current rays and hits (and hit
        IDs, if required) to its sendPartner's emitRays, recvHits, and
        recvHitIDs, and set that device's numRecv accordingly. only
        called if there's more than one device per island */
      virtual void forwardRays(bool needHitIDs) = 0;

    private:
      void allocBuffers(bool needHitIDs);
    };
  
  }
}

