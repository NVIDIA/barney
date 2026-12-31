// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "barney/native/MPIContext.h"
#include "barney/native/globalTrace/Galaxy.h"
#include "barney/native/DeviceGroup.h"
#include "barney/native/render/RayQueue.h"
#include "barney/native/FromEnv.h"

#if BARNEY_GALAXY
namespace BARNEY_NS {
  namespace native {

    /* defined in traceRays.cu; sets all hits to 'no hit yet' */
    __rtc_global
    void initHits(const rtc::ComputeInterface &ci,
                  const Ray *rays,
                  Hits       hits,
                  HitIDs    *hitIDs,
                  int        numRays);

    /*! for one destination rank: test each of our rays against that
        rank's world bounds, and append those that overlap it to that
        rank's part of the send buffer (remembering which ray each
        one was) */
    __rtc_global
    void galaxySelectRays(const rtc::ComputeInterface &ci,
                          const Ray *rays,
                          int        numRays,
                          box3f      rankBounds,
                          int       *rankCount,
                          int       *rayIDs,
                          Ray       *sendRays)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= numRays) return;

      const Ray ray = rays[tid];
      /* same as in the trace kernel, to not get NaNs in the slab test */
      vec3f dir = ray.dir;
      if (dir.x == 0.f) dir.x = 1e-6f;
      if (dir.y == 0.f) dir.y = 1e-6f;
      if (dir.z == 0.f) dir.z = 1e-6f;
      float t0 = 0.f, t1 = ray.tMax;
      if (!boxTest(ray.org,dir,t0,t1,rankBounds))
        return;

      int sendIdx = ci.atomicAdd(rankCount,1);
      rayIDs[sendIdx]   = tid;
      sendRays[sendIdx] = ray;
#endif
    }

    /*! reduce the hits one rank sent back for our rays into our hit
        queue. the received hits are in the order we sent the rays
        to that rank, so rayIDs[] says which ray each one belongs
        to. within one rank's hits each ray appears at most once, so
        as long as the per-rank launches run one after another there
        is no race on hits[rayID] */
    __rtc_global
    void galaxyReduceHits(const rtc::ComputeInterface &ci,
                          Hits       hits,
                          /*! both hit IDs may be null if not required */
                          HitIDs    *hitIDs,
                          const int *rayIDs,
                          Hits       receivedHits,
                          const HitIDs *receivedHitIDs,
                          int        count)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= count) return;
      const int rayID = rayIDs[tid];
      if (receivedHits.getDistance(tid) < hits.getDistance(rayID)) {
        hits.copy(rayID,receivedHits,tid);
        if (hitIDs)
          hitIDs[rayID] = receivedHitIDs[tid];
      }
#endif
    }

    Galaxy::Galaxy(MPIContext *context)
      : GlobalTraceImpl(context),
        context(context),
        device(context->devices.size() == 1 ? context->devices[0] : nullptr)
    {
      if (context->devices.size() != 1)
        throw std::runtime_error
          ("galaxy global trace currently only works for one device per rank");
    }

    Galaxy::~Galaxy()
    {
      freeBuffers();
    }

    void Galaxy::freeBuffers()
    {
      SetActiveGPU forDuration(device);
      for (auto buffers : { &send, &recv }) {
        freeArray(device,buffers->raysOnly);
        freeHits(device,buffers->hitsOnly);
        freeArray(device,buffers->hitIDs);
      }
      freeArray(device,rays);
      freeHits(device,hits);
      freeArray(device,hitIDs);
      freeArray(device,rayIDs);
      freeArray(device,rankCounts);
    }

    void Galaxy::allocBuffers(bool needHitIDs)
    {
      const int numRanks = context->workers.size;
      const size_t queueSize = device->rayQueue->size;
      /* every rank has the same queue size, so we can neither send nor
         receive more rays than this */
      const size_t N = queueSize * numRanks;
      if (!rays) {
        allocArray(device,rays,queueSize);
        hits = allocHits(device,queueSize);
        allocArray(device,send.raysOnly,N);
        allocArray(device,recv.raysOnly,N);
        send.hitsOnly = allocHits(device,N);
        recv.hitsOnly = allocHits(device,N);
        allocArray(device,rayIDs,N);
        allocArray(device,rankCounts,numRanks);
      }
      if (needHitIDs && !hitIDs) {
        allocArray(device,hitIDs,queueSize);
        allocArray(device,send.hitIDs,N);
        allocArray(device,recv.hitIDs,N);
      }
    }

    void Galaxy::traceRays(const std::vector<World *> &worlds,
                           uint32_t rngSeed,
                           bool needHitIDs)
    {
      auto &comm = context->workers;
      const int numRanks = comm.size;
      const std::vector<box3f> &rankBounds = context->galaxyRankBounds;
      if ((int)rankBounds.size() != numRanks)
        throw std::runtime_error("#bn.galaxy: no (or outdated) rank bounds");

      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      RayQueue *rayQueue = device->rayQueue;
      const int numRays = rayQueue->numActive;

      allocBuffers(needHitIDs);
      /* take the rays that got emitted, and leave the emit queue
         available for shade to write to */
      std::swap(rays,rayQueue->emitRays);
      HitIDs *ourHitIDs = needHitIDs ? hitIDs : nullptr;

      // ------------------------------------------------------------------
      // sort our rays into per-rank send buffers
      // ------------------------------------------------------------------
      rtc->memsetAsync(rankCounts,0,numRanks*sizeof(int));
      if (numRays > 0) {
        const int bs = 128, nb = divRoundUp(numRays,bs);
        for (int r=0;r<numRanks;r++) {
          /* an empty box would pass the slab test; no rays for ranks
             without any content */
          if (rankBounds[r].empty()) continue;
          __rtc_launch(rtc,galaxySelectRays,nb,bs,
                       (const Ray *)rays,numRays,rankBounds[r],
                       rankCounts+r,
                       rayIDs+size_t(r)*numRays,
                       send.raysOnly+size_t(r)*numRays);
        }
        /* rays nobody traces must still come out as misses */
        __rtc_launch(rtc,initHits,nb,bs,
                     (const Ray *)rays,hits,ourHitIDs,numRays);
      }
      std::vector<int> sendCounts(numRanks), recvCounts(numRanks);
      rtc->copyAsync(sendCounts.data(),rankCounts,numRanks*sizeof(int));
      rtc->sync();

      // ------------------------------------------------------------------
      // exchange counts, so every rank knows how many rays it gets
      // from every other rank
      // ------------------------------------------------------------------
      BN_MPI_CALL(Alltoall(sendCounts.data(),1,MPI_INT,
                           recvCounts.data(),1,MPI_INT,
                           comm.comm));
      /* rank-major: where in our send (and later, hit-receive)
         buffers each rank's part starts, in rays */
      std::vector<int> rankMajorOfs(numRanks), packedOfs(numRanks);
      size_t numRaysReceived = 0;
      for (int r=0;r<numRanks;r++) {
        rankMajorOfs[r] = r*numRays;
        packedOfs[r]    = (int)numRaysReceived;
        numRaysReceived += recvCounts[r];
      }
      if (FromEnv::logQueues) {
        std::stringstream ss;
        ss << "#bn.galaxy(" << comm.rank << "): of our " << numRays
           << " rays, sending";
        for (int r=0;r<numRanks;r++) ss << " " << sendCounts[r] << "->r" << r;
        ss << "; receiving " << numRaysReceived << std::endl;
        std::cout << ss.str();
      }

      /*! alltoallv for T's; counts and offsets in T's (not bytes) */
      auto alltoallv = [&](const void *sendBuf,
                           const std::vector<int> &sendCnt,
                           const std::vector<int> &sendOfs,
                           void *recvBuf,
                           const std::vector<int> &recvCnt,
                           const std::vector<int> &recvOfs,
                           size_t sizeOfT)
      {
        /* note: BN_MPI_CALL declares its own 'rc' */
        std::vector<int> sendBytes(numRanks), sendByteOfs(numRanks);
        std::vector<int> recvBytes(numRanks), recvByteOfs(numRanks);
        for (int r=0;r<numRanks;r++) {
          sendBytes[r]   = int(sendCnt[r]*sizeOfT);
          sendByteOfs[r] = int(sendOfs[r]*sizeOfT);
          recvBytes[r]   = int(recvCnt[r]*sizeOfT);
          recvByteOfs[r] = int(recvOfs[r]*sizeOfT);
        }
        BN_MPI_CALL(Alltoallv(sendBuf,sendBytes.data(),sendByteOfs.data(),MPI_BYTE,
                              recvBuf,recvBytes.data(),recvByteOfs.data(),MPI_BYTE,
                              comm.comm));
      };

      // ------------------------------------------------------------------
      // send rays to the ranks whose bounds they overlap
      // ------------------------------------------------------------------
      alltoallv(send.raysOnly,sendCounts,rankMajorOfs,
                recv.raysOnly,recvCounts,packedOfs,
                sizeof(Ray));

      // ------------------------------------------------------------------
      // trace the rays we received; trace writes hits (and hit IDs)
      // straight into the buffers we send back
      // ------------------------------------------------------------------
      context->traceRaysLocally(worlds,
                                {{recv.raysOnly,
                                  send.hitsOnly,
                                  needHitIDs?send.hitIDs:nullptr,
                                  (int)numRaysReceived}},
                                rngSeed,/*initHits*/true);
      rtc->sync();

      // ------------------------------------------------------------------
      // send hits back to the rays' owners; they come back in the
      // same rank-major layout we sent the rays in
      // ------------------------------------------------------------------
      alltoallv(send.hitsOnly.data,recvCounts,packedOfs,
                recv.hitsOnly.data,sendCounts,rankMajorOfs,
                hits.stride);
      if (needHitIDs)
        alltoallv(send.hitIDs,recvCounts,packedOfs,
                  recv.hitIDs,sendCounts,rankMajorOfs,
                  sizeof(HitIDs));

      // ------------------------------------------------------------------
      // reduce the received hits into our hit queue - one launch per
      // rank, so no two threads ever touch the same ray
      // ------------------------------------------------------------------
      for (int r=0;r<numRanks;r++) {
        const int count = sendCounts[r];
        if (count == 0) continue;
        const size_t ofs = size_t(r)*numRays;
        __rtc_launch(rtc,galaxyReduceHits,divRoundUp(count,128),128,
                     hits,ourHitIDs,
                     (const int *)rayIDs+ofs,
                     recv.hitsOnly+ofs,
                     (const HitIDs *)(needHitIDs?recv.hitIDs+ofs:nullptr),
                     count);
      }
      rtc->sync();
      
      rayQueue->traced = { rays, hits, ourHitIDs };
    }

  }
}
#endif
