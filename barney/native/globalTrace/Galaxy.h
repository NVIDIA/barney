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

      void freeBuffers() override;

      void traceRays(const std::vector<World *> &worlds,
                     uint32_t rngSeed,
                     bool needHitIDs) override;

      /*! make sure all buffers we need are allocated */
      void allocBuffers(bool needHitIDs);

      /*! our own rays, and the closest hits (and, only if required, hit
          IDs) found for those */
      Ray    *rays   = 0;
      Hit    *hits   = 0;
      HitIDs *hitIDs = 0;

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

      MPIContext *const context;
      Device     *const device;
    };

  }
}
#endif
