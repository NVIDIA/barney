// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "barney/native/Context.h"
#include "barney/native/render/Ray.h"
#include "barney/native/render/HitIDs.h"

namespace BARNEY_NS {
  namespace native {

    struct MPIContext;
  
    struct MPIAll2all : public GlobalTraceImpl
    {
      struct PLD {
        struct Buffers {
          /*! rays received from peers (recv only; we send our own
              rays straight out of our ray queue) */
          Ray *raysOnly = 0;
          /*! hits of the rays we traced (send; trace writes these
              directly), or that peers found for our rays (recv) */
          Hits hitsOnly;
          /*! hit IDs that go with these hits; only allocated once
              trace first gets asked for those */
          HitIDs  *hitIDs   = 0;
        } send, recv;
        struct {
          std::vector<int> rayCount;
          // std::vector<int> rayOffset;
        } perIslandPeer;
        int numRemoteRaysReceived;
      };
    
      PLD *getPLD(Device *device);

      std::vector<PLD> perLogical;
    
      MPIAll2all(MPIContext *context);
      ~MPIAll2all() override;

      void freeBuffers() override;
      void traceRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs) override;

      // ====================== helper fcts ======================

      // step 1: have all ranks exchange which (global) device has how
      // many rays (needed to set up the send/receives)
      void exchangeHowManyRaysEachDeviceHas();
    
      // step 2: 'broadcast' all rays to resp every other (global)
      // device within the same island as the broadcasting device. at
      // end of this stage every device shold have a local copy of all
      // the rays that any other device on the same island has.
      void sendAndReceiveRays();

      // step 3: trace all rays on each device
      void traceAllReceivedRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs);

      // step 4: send all traced hits back to devices that originally
      // sent the rays, and correspondingly receive those from others
      void sendAndReceiveHits(bool needHitIDs);

      /*! helper for sendAndReceiveHits: exchanges one kind of
          per-ray hit data (hits, or hit IDs) of given size.
          getBuffer(buffers) returns where given send or recv buffers
          have those */
      template<typename GetBuffer>
      void exchangeHitData(const GetBuffer &getBuffer, size_t bytesPerHit);

      // step 5: reduce the hits we received to the closest ones, and
      // tell shade where to find those (and the rays they belong to)
      void reduceReceivedHits(bool needHitIDs);

      // make sure all buffers we need are allocated
      void allocBuffers(bool needHitIDs);
      MPIContext *const context;
      // if set, we'll do all sends/recvs within a single mpi_all2all
      // call, instead of doing N indiviusal isends and N
      // indiv. irecvs. only works for one gpu per rank.
      bool opt_mpi;
    };

  }
}

