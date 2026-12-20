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

    /* defined in All2all.cu */
    __rtc_global
    void initHitIDs(const rtc::ComputeInterface &ci,
                    HitIDs *hitIDs,
                    int N);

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

    /*! set all our hits to 'no hit yet'; rays that didn't overlap any
        rank's bounds never get any hit back */
    __rtc_global
    void galaxyInitHits(const rtc::ComputeInterface &ci,
                        const Ray *rays,
                        Hit       *hits,
                        int        numRays)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= numRays) return;
      hits[tid] = getHit(makeMergedRay(rays[tid]));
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
                          Hit       *hits,
                          const int *rayIDs,
                          const Hit *receivedHits,
                          int        count)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= count) return;
      const int rayID = rayIDs[tid];
      const Hit hit = receivedHits[tid];
      if (hit.tHit < hits[rayID].tHit)
        hits[rayID] = hit;
#endif
    }

    /*! same as galaxyReduceHits, for hit IDs (closest by depth) */
    __rtc_global
    void galaxyReduceHitIDs(const rtc::ComputeInterface &ci,
                            HitIDs       *hitIDs,
                            const int    *rayIDs,
                            const HitIDs *receivedHitIDs,
                            int           count)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= count) return;
      const int rayID = rayIDs[tid];
      const HitIDs cand = receivedHitIDs[tid];
      if (cand.depth < hitIDs[rayID].depth)
        hitIDs[rayID] = cand;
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
      auto rtc = device->rtc;
      for (auto ptr : { (void*)send.raysOnly, (void*)send.hitsOnly, (void*)send.hitIDs,
                        (void*)recv.raysOnly, (void*)recv.hitsOnly, (void*)recv.hitIDs,
                        (void*)rayIDs, (void*)rankCounts })
        if (ptr) rtc->freeMem(ptr);
    }

    void Galaxy::ensureAllOurQueuesAreLargeEnough()
    {
      auto rtc = device->rtc;
      const int numRanks = context->workers.size;
      size_t ourRequiredQueueSize
        = size_t(device->rayQueue->size) * numRanks;
      if (ourRequiredQueueSize > currentSize) {
        if (FromEnv::logQueues)
          std::cout << "#bn.galaxy: resizing ray queues from " << currentSize
                    << " to " << ourRequiredQueueSize << std::endl;
        if (send.raysOnly) rtc->freeMem(send.raysOnly);
        if (recv.hitsOnly) rtc->freeMem(recv.hitsOnly);
        if (recv.hitIDs)   rtc->freeMem(recv.hitIDs);
        if (rayIDs)        rtc->freeMem(rayIDs);

        size_t N = ourRequiredQueueSize;
        send.raysOnly = (Ray*)   rtc->allocMem(N*sizeof(Ray));
        recv.hitsOnly = (Hit*)   rtc->allocMem(N*sizeof(Hit));
        recv.hitIDs   = (HitIDs*)rtc->allocMem(N*sizeof(HitIDs));
        rayIDs        = (int*)   rtc->allocMem(N*sizeof(int));
        currentSize = N;
      }
      if (!rankCounts)
        rankCounts = (int*)rtc->allocMem(numRanks*sizeof(int));
      /* same as all2all: received-ray buffers sized for our queue
         size times num ranks; grows further if other ranks send us
         more than that */
      ensureReceiveBuffersAreLargeEnough(ourRequiredQueueSize);
    }

    void Galaxy::ensureReceiveBuffersAreLargeEnough(size_t N)
    {
      if (N <= currentRecvSize) return;
      auto rtc = device->rtc;
      if (recv.raysOnly) rtc->freeMem(recv.raysOnly);
      if (send.hitsOnly) rtc->freeMem(send.hitsOnly);
      if (send.hitIDs)   rtc->freeMem(send.hitIDs);
      recv.raysOnly = (Ray*)   rtc->allocMem(N*sizeof(Ray));
      send.hitsOnly = (Hit*)   rtc->allocMem(N*sizeof(Hit));
      send.hitIDs   = (HitIDs*)rtc->allocMem(N*sizeof(HitIDs));
      currentRecvSize = N;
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
      SingleQueue &queue = rayQueue->traceAndShadeReadQueue;
      const int numRays = rayQueue->numActive;

      ensureAllOurQueuesAreLargeEnough();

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
                       (const Ray *)queue.rays,numRays,rankBounds[r],
                       rankCounts+r,
                       rayIDs+size_t(r)*numRays,
                       send.raysOnly+size_t(r)*numRays);
        }
        /* rays nobody traces must still come out as misses */
        __rtc_launch(rtc,galaxyInitHits,nb,bs,
                     (const Ray *)queue.rays,queue.hits,numRays);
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
      ensureReceiveBuffersAreLargeEnough(numRaysReceived);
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
      if (needHitIDs && numRaysReceived > 0) {
        __rtc_launch(rtc,initHitIDs,
                     divRoundUp((int)numRaysReceived,1024),1024,
                     send.hitIDs,(int)numRaysReceived);
      }
      {
        Ray    *savedRays   = queue.rays;
        Hit    *savedHits   = queue.hits;
        HitIDs *savedHitIDs = queue.hitIDs;
        queue.rays   = recv.raysOnly;
        queue.hits   = send.hitsOnly;
        queue.hitIDs = send.hitIDs;
        rayQueue->numActive = (int)numRaysReceived;

        context->traceRaysLocally(worlds,rngSeed,needHitIDs,/*initHits*/true);

        queue.rays   = savedRays;
        queue.hits   = savedHits;
        queue.hitIDs = savedHitIDs;
        rayQueue->numActive = numRays;
      }
      rtc->sync();

      // ------------------------------------------------------------------
      // send hits back to the rays' owners; they come back in the
      // same rank-major layout we sent the rays in
      // ------------------------------------------------------------------
      alltoallv(send.hitsOnly,recvCounts,packedOfs,
                recv.hitsOnly,sendCounts,rankMajorOfs,
                sizeof(Hit));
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
                     queue.hits,(const int *)rayIDs+ofs,
                     (const Hit *)recv.hitsOnly+ofs,count);
        if (needHitIDs)
          __rtc_launch(rtc,galaxyReduceHitIDs,divRoundUp(count,128),128,
                       queue.hitIDs,(const int *)rayIDs+ofs,
                       (const HitIDs *)recv.hitIDs+ofs,count);
      }
      rtc->sync();
    }

  }
}
#endif
