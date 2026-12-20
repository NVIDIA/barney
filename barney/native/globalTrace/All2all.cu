// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "barney/native/MPIContext.h"
#include "barney/native/globalTrace/All2all.h"
#include "barney/native/DeviceGroup.h"
#include "barney/native/render/RayQueue.h"
#include "barney/native/FromEnv.h"

namespace BARNEY_NS {
  namespace native {

    /*! given 'numSets' consecutive sets of 'nRays' hits each (one
        set per peer that traced the same rays), write the closest one
        into 'out'. 'out' may be the same as 'in' (ie, first set) */
    __rtc_global
    void reduceHits(const rtc::ComputeInterface &ci,
                    Hit *out,
                    const Hit *in,
                    int nRays,
                    int numSets)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= nRays) return;

      Hit closest = in[tid];
      for (int set=1;set<numSets;set++) {
        const Hit &cand = in[set*nRays+tid];
        if (cand.tHit < closest.tHit)
          closest = cand;
      }
      out[tid] = closest;
#endif
    }

    /*! reset hit IDs to 'no hit yet', so the trace kernel's
        closest-depth test works on freshly received rays */
    __rtc_global
    void initHitIDs(const rtc::ComputeInterface &ci,
                    HitIDs *hitIDs,
                    int N)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= N) return;
      hitIDs[tid] = {BARNEY_INF,-1,-1,-1};
#endif
    }

    /*! given 'numSets' consecutive sets of 'nRays' hit IDs each
        (one set per peer that traced the same rays), write the
        closest one (by ID-pass depth) into 'out'. 'out' may be the
        same as 'in' (ie, first set) */
    __rtc_global
    void reduceHitIDs(const rtc::ComputeInterface &ci,
                      HitIDs *out,
                      const HitIDs *in,
                      int nRays,
                      int numSets)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= nRays) return;

      HitIDs closest = in[tid];
      for (int set=1;set<numSets;set++) {
        const HitIDs &cand = in[set*nRays+tid];
        if (cand.depth < closest.depth)
          closest = cand;
      }
      out[tid] = closest;
#endif
    }

    MPIAll2all::MPIAll2all(MPIContext *context)
      : GlobalTraceImpl(context),
        context(context)
    {
      opt_mpi = FromEnv::enabled("opt_mpi");
      if (opt_mpi && context->devices.size() > 1)
        throw std::runtime_error("opt_mpi_all2all optimization only works for exactly one gpu per rank, and without island parallelism");
      if (opt_mpi)
        std::cout << "trying to optimize mpi-calls in all2all method" <<std::endl;
      perLogical.resize(context->devices.size());

      auto topo = context->topo;
      int islandSize = context->topo->islandSize();
      for (auto device : context->devices) {
        auto pld = getPLD(device);
        int myGID = device->globalRank();
        auto &ourDev  = topo->allDevices[myGID];
        pld->perIslandPeer.rayCount.resize(islandSize);
      }
    }
  
    MPIAll2all::PLD *MPIAll2all::getPLD(Device *device)
    {
      assert(device);
      assert(device->deviceIdx >= 0);
      assert(device->deviceIdx < perLogical.size());
      return &perLogical[device->deviceIdx];
    }

    void MPIAll2all::ensureAllOurQueuesAreLargeEnough()
    {
      for (auto device : context->devices) {
        auto rtc = device->rtc;
        PLD *pld = getPLD(device);
        size_t ourRequiredQueueSize
          = device->rayQueue->size * context->topo->islandSize();
        if (ourRequiredQueueSize > pld->currentSize) {
          std::cout << "resizing ray queues from " << pld->currentSize << " to " << ourRequiredQueueSize << std::endl;
          if (pld->recv.raysOnly) rtc->freeMem(pld->recv.raysOnly);
          if (pld->send.hitsOnly) rtc->freeMem(pld->send.hitsOnly);
          if (pld->recv.hitsOnly) rtc->freeMem(pld->recv.hitsOnly);
          if (pld->send.hitIDs) rtc->freeMem(pld->send.hitIDs);
          if (pld->recv.hitIDs) rtc->freeMem(pld->recv.hitIDs);
        
          size_t N = ourRequiredQueueSize;
          pld->recv.raysOnly = (Ray*)rtc->allocMem(N*sizeof(Ray));
          pld->send.hitsOnly = (Hit*)rtc->allocMem(N*sizeof(Hit));
          pld->recv.hitsOnly = (Hit*)rtc->allocMem(N*sizeof(Hit));
          pld->send.hitIDs = (HitIDs*)rtc->allocMem(N*sizeof(HitIDs));
          pld->recv.hitIDs = (HitIDs*)rtc->allocMem(N*sizeof(HitIDs));
        
          pld->currentSize = N;
        }
      }
    }

    // step 1: have all ranks exchange which (global) device has how
    // many rays (needed to set up the send/receives)
    void MPIAll2all::exchangeHowManyRaysEachDeviceHas()
    {
      auto &world = context->world;
      auto topo = context->topo;

      if (opt_mpi) {
        auto device = context->devices[0];
        auto pld = getPLD(device);
        const int &myRayCount = device->rayQueue->numActive;
        BN_MPI_CALL(Allgather(&myRayCount,1,MPI_INT,
                              (int*)pld->perIslandPeer.rayCount.data(),
                              1,MPI_INT,
                              world.comm));
      } else {
        int islandSize = context->topo->islandSize();
        std::vector<MPI_Request> requests;
        for (auto device : context->devices) {
          auto pld = getPLD(device);
          int myGID = device->globalRank();
          auto &ourDev  = topo->allDevices[myGID];
          // pld->perIslandPeer.rayCount.resize(islandSize);

          /* iw: use reference here, to make sure the send doesn't use a stack temp */
          int &myRayCount = device->rayQueue->numActive;
          const std::vector<int> &peers
            = topo->islands[topo->islandOf[device->globalRank()]];
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            // world.send(peerDev.worldRank,peerDev.local,&myRayCount,1,req);
            // requests.push_back(req);
            world.recv(peerDev.worldRank,(ourDev.local << 8) + peerDev.local,
                       &pld->perIslandPeer.rayCount[topo->islandRankOf[peer]],1,req);
            requests.push_back(req);
          }
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            world.send(peerDev.worldRank,(peerDev.local << 8) + ourDev.local,
                       &myRayCount,1,req);
            requests.push_back(req);
            // world.recv(peerDev.worldRank,peerDev.local,
            //            &pld->perIslandPeer.rayCount[topo->islandRankOf[peer]],1,req);
            // requests.push_back(req);
          }
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        requests.clear();
      }
    }

  
    void MPIAll2all::traceAllReceivedRays(const std::vector<World *> &worlds,
                                          uint32_t rngSeed,
                                          bool needHitIDs)
    {
      auto topo = context->topo;

      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        if (needHitIDs)
          __rtc_launch(device->rtc,
                       initHitIDs,
                       divRoundUp(pld->numRemoteRaysReceived,1024),1024,
                       // args
                       pld->send.hitIDs,
                       pld->numRemoteRaysReceived);
      }
    
      for (auto device : context->devices) {
        PLD *pld = getPLD(device);
      
        device->rtc->sync();
        // receiveAndShadeWriteQueue
        pld->savedOriginalRayCount = device->rayQueue->numActive;
        pld->savedOriginalRays = device->rayQueue->traceAndShadeReadQueue.rays;
        pld->savedOriginalHits = device->rayQueue->traceAndShadeReadQueue.hits;
        pld->savedOriginalHitIDs = device->rayQueue->traceAndShadeReadQueue.hitIDs;
        /* trace the received rays straight out of the receive buffer,
           and have trace write the hits straight into the buffer
           we'll send back to the rays' owners */
        device->rayQueue->traceAndShadeReadQueue.rays = pld->recv.raysOnly;
        device->rayQueue->traceAndShadeReadQueue.hits = pld->send.hitsOnly;
        /* have trace write hit IDs straight into the buffer we'll
           send back to the rays' owners */
        device->rayQueue->traceAndShadeReadQueue.hitIDs = pld->send.hitIDs;
        device->rayQueue->numActive = pld->numRemoteRaysReceived;
      }

      context->traceRaysLocally(worlds,rngSeed,needHitIDs,/*initHits*/true);
    }
  

    void MPIAll2all::sendAndReceiveRays()
    {
      auto topo = context->topo;
      auto &world = context->world;

      /* our rays get sent straight out of our ray queue */
      if (opt_mpi) {
        std::vector<int> recvOffsets(world.size);
        std::vector<int> recvCounts(world.size);

        auto device = context->devices[0];
        device->rtc->sync();
        auto pld = getPLD(device);
      
        int myGID = device->globalRank();
        auto &ourDev  = topo->allDevices[myGID];
        
        pld->numRemoteRaysReceived = 0;      
        int myRayCount = device->rayQueue->numActive;
        // have ray count, can compute send buf and send count:
        const void *sendBuf = device->rayQueue->traceAndShadeReadQueue.rays;
        int sendCount = myRayCount * sizeof(Ray);
        void *recvBuf = pld->recv.raysOnly;
        int recvOfs = 0;
        for (int peer=0;peer<world.size;peer++) {
          int recvCount = pld->perIslandPeer.rayCount[peer];
          recvOffsets[peer] = recvOfs*sizeof(Ray); // BYTES!
          recvCounts[peer] = recvCount*sizeof(Ray); // BYTES!
          recvOfs += recvCount; // RAYS
        }
        pld->numRemoteRaysReceived = recvOfs;
        BN_MPI_CALL(Allgatherv(sendBuf,sendCount,
                               MPI_BYTE,
                               recvBuf,(int*)recvCounts.data(),(int*)recvOffsets.data(),
                               MPI_BYTE,
                               world.comm));
      } else {
        std::vector<MPI_Request> requests;
        for (auto device : context->devices) {
          device->rtc->sync();
          auto pld = getPLD(device);
          int myGID = device->globalRank();
          auto &ourDev  = topo->allDevices[myGID];
        
          pld->numRemoteRaysReceived = 0;      
          int myRayCount = device->rayQueue->numActive;
          const std::vector<int> &peers
            = topo->islands[topo->islandOf[device->globalRank()]];
          int recvOfs = 0;
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            int peerIslandRank = topo->islandRankOf[peer];
            int recvCount = pld->perIslandPeer.rayCount[peerIslandRank];
            if (peer == device->_globalRank) {
              if (recvCount > 0) {
                device->rtc->copyAsync(pld->recv.raysOnly+recvOfs,
                                       device->rayQueue->traceAndShadeReadQueue.rays,
                                       recvCount*sizeof(Ray));
              }
            } else {
              if (recvCount) {
                MPI_Request req;
                world.recv(peerDev.worldRank,(ourDev.local << 8) + peerDev.local,
                           pld->recv.raysOnly+recvOfs,recvCount,req);
                requests.push_back(req);
              }
            }
            recvOfs += recvCount;
          }
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            int peerIslandRank = topo->islandRankOf[peer];
            int recvCount = pld->perIslandPeer.rayCount[peerIslandRank];
          
            if (peer == device->_globalRank) {
              // this was a memcpy, nothing to do
            } else {
              if (myRayCount) {
                world.send(peerDev.worldRank,(peerDev.local << 8) + ourDev.local,
                           device->rayQueue->traceAndShadeReadQueue.rays,
                           myRayCount,req);
                requests.push_back(req);
              }
            }
          }
          pld->numRemoteRaysReceived = recvOfs;
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
      }
    }
  
    void MPIAll2all::sendAndReceiveHits(bool needHitIDs)
    {
      /* trace already wrote the hits into send.hitsOnly */
      exchangeHitData(&PLD::Buffers::hitsOnly);
      if (needHitIDs)
        exchangeHitData(&PLD::Buffers::hitIDs);
    }

    template<typename T>
    void MPIAll2all::exchangeHitData(T *PLD::Buffers::*buffer)
    {
      auto &world = context->world;
      auto topo = context->topo;

      if (opt_mpi) {
        auto device = context->devices[0];
        device->rtc->sync();
        auto pld = getPLD(device);
        int myGID = device->globalRank();
        int myRayCount = pld->savedOriginalRayCount;
        int sendOfs = 0;
        int recvOfs = 0;
        void *recvBuf = (pld->recv.*buffer);
        void *sendBuf = (pld->send.*buffer);
        std::vector<int> recvOffsets(world.size);
        std::vector<int> recvCounts(world.size);
        std::vector<int> sendOffsets(world.size);
        std::vector<int> sendCounts(world.size);
        for (int peer=0;peer<world.size;peer++) {
          int sendCount = pld->perIslandPeer.rayCount[peer];
          int recvCount = myRayCount;
          sendOffsets[peer] = sendOfs * sizeof(T);
          recvOffsets[peer] = recvOfs * sizeof(T);
          // if (peer == device->globalRank()) {
          //   if (recvCount > 0)
          //     device->rtc->copyAsync((pld->recv.*buffer)+recvOfs,
          //                            (pld->send.*buffer)+sendOfs,
          //                            recvCount*sizeof(T));
          //   sendCounts[peer] = 0;
          //   recvCounts[peer] = 0;
          // } else {
          sendCounts[peer] = sendCount * sizeof(T);
          recvCounts[peer] = recvCount * sizeof(T);
          recvOfs += recvCount;
          sendOfs += sendCount;
          // }
        }
        BN_MPI_CALL(Alltoallv(sendBuf,
                              (const int*)sendCounts.data(),
                              (const int*)sendOffsets.data(),
                              MPI_BYTE,
                              recvBuf,
                              (const int*)recvCounts.data(),
                              (const int*)recvOffsets.data(),
                              MPI_BYTE,
                              world.comm));
      } else {
        std::vector<MPI_Request> requests;
        for (auto device : context->devices) {
          device->rtc->sync();
          auto pld = getPLD(device);
          int myGID = device->globalRank();
          auto &ourDev  = topo->allDevices[myGID];

          int myRayCount = pld->savedOriginalRayCount;
          const std::vector<int> &peers
            = topo->islands[topo->islandOf[device->globalRank()]];
          int sendOfs = 0;
          int recvOfs = 0;
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            int peerIslandRank = topo->islandRankOf[peer];
            int sendCount = pld->perIslandPeer.rayCount[peerIslandRank];
            int recvCount = myRayCount;
            if (peer == device->globalRank()) {
              if (recvCount > 0)
                device->rtc->copyAsync((pld->recv.*buffer)+recvOfs,
                                       (pld->send.*buffer)+sendOfs,
                                       recvCount*sizeof(T));
            } else {
              world.recv(peerDev.worldRank,(ourDev.local << 8)+peerDev.local,
                         (pld->recv.*buffer)+recvOfs,recvCount,req);
              requests.push_back(req);
            }
            recvOfs += recvCount;
            sendOfs += sendCount;
          }
          sendOfs = 0;
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            int peerIslandRank = topo->islandRankOf[peer];
            int sendCount = pld->perIslandPeer.rayCount[peerIslandRank];
            if (peer == device->globalRank()) {
            } else {
              world.send(peerDev.worldRank,(peerDev.local << 8)+ourDev.local,
                         (pld->send.*buffer)+sendOfs,sendCount,req);
              requests.push_back(req);
            }
            sendOfs += sendCount;
          }
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        requests.clear();
      }
    }

    // step 5: merge all the received hits back with the rays that
    // spawend them, and write them into local ray queue.
    void MPIAll2all::mergeReceivedHitsWithOriginalRays(bool needHitIDs)
    {
      // auto &world = context->world;
      auto topo = context->topo;
      int islandSize = context->topo->islandSize();

      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        int myRayCount = pld->savedOriginalRayCount;
        __rtc_launch(device->rtc,
                     reduceHits,
                     divRoundUp(myRayCount,128),128,
                     // args
                     pld->savedOriginalHits,
                     (const Hit *)pld->recv.hitsOnly,
                     myRayCount,
                     islandSize);
        if (needHitIDs)
          __rtc_launch(device->rtc,
                       reduceHitIDs,
                       divRoundUp(myRayCount,128),128,
                       // args
                       pld->savedOriginalHitIDs,
                       (const HitIDs *)pld->recv.hitIDs,
                       myRayCount,
                       islandSize);
        device->rayQueue->numActive = myRayCount;
        device->rayQueue->traceAndShadeReadQueue.rays = pld->savedOriginalRays;
        device->rayQueue->traceAndShadeReadQueue.hits = pld->savedOriginalHits;
        device->rayQueue->traceAndShadeReadQueue.hitIDs = pld->savedOriginalHitIDs;
      }

      for (auto device : context->devices)
        device->rtc->sync();
    }

  
    void MPIAll2all::traceRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs)
    {
      double t0 = getCurrentTime();
      ensureAllOurQueuesAreLargeEnough();
      exchangeHowManyRaysEachDeviceHas();
    
      sendAndReceiveRays();
    
      traceAllReceivedRays(worlds,rngSeed,needHitIDs);
    
      sendAndReceiveHits(needHitIDs);
      mergeReceivedHitsWithOriginalRays(needHitIDs);
    }
  
  }
}
