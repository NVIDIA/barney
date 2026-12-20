// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "barney/native/Context.h"
#include "barney/native/render/Ray.h"
#include "barney/native/render/HitIDs.h"

#if BARNEY_GALAXY
namespace BARNEY_NS {
  namespace native {

    struct MPIContext;

    /*! experimental 'galaxy' global trace: every rank knows the world
        bounds of every other rank (see MPIContext::render()); each
        rank sends each of its rays only to those ranks whose world
        bounds that ray overlaps, those ranks trace them, send the
        hits back, and the ray's owner keeps the closest hit.

        currently only for a single device per rank, and only for
        the cuda backend (it needs the cuda backend's group bounds) */
    struct Galaxy : public GlobalTraceImpl
    {
      Galaxy(MPIContext *context);
      ~Galaxy();

      void traceRays(const std::vector<World *> &worlds,
                     uint32_t rngSeed,
                     bool needHitIDs) override;

      /*! make sure the rank-major buffers (numRanks slots of our
          queue size each) are large enough for our ray queue */
      void ensureAllOurQueuesAreLargeEnough();
      /*! make sure the buffers that hold the rays we received (and
          the hits we produce for them) can hold the given number of
          rays; other ranks' queues may be larger than ours, so this
          gets checked every trace */
      void ensureReceiveBuffersAreLargeEnough(size_t numRaysReceived);

      struct Buffers {
        Ray    *raysOnly = 0;
        Hit    *hitsOnly = 0;
        HitIDs *hitIDs   = 0;
      };
      /*! send.raysOnly, and recv.hitsOnly/recv.hitIDs are
          'rank-major': the rays we send to rank r (and the hits we
          get back for them) live at [r*numRays,r*numRays+count[r]);
          recv.raysOnly and send.hitsOnly/send.hitIDs hold the rays we
          received (and the hits we found for them), packed in rank
          order */
      Buffers send, recv;
      /*! for each slot in send.raysOnly, which of our rays went
          there; same rank-major layout */
      int *rayIDs     = 0;
      /*! device-side: how many of our rays go to each rank */
      int *rankCounts = 0;

      /*! capacity (in rays) of the rank-major buffers */
      size_t currentSize = 0;
      /*! capacity (in rays) of the received-rays buffers */
      size_t currentRecvSize = 0;

      MPIContext *const context;
      Device     *const device;
    };

  }
}
#endif
