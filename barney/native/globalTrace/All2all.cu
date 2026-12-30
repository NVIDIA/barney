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
        set per peer that traced the same rays), reduce those to the
        closest ones, and write these into the first set. If hitIDs are
        given (ie, not null) those must be in the same order, and get
        reduced to those of the closest hits. */
    __rtc_global
    void reduceHits(const rtc::ComputeInterface &ci,
                    Hits    hits,
                    HitIDs *hitIDs,
                    int nRays,
                    int numSets)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= nRays) return;

      int closest = 0;
      for (int set=1;set<numSets;set++)
        if (hits.getDistance(size_t(set)*nRays+tid)
            < hits.getDistance(size_t(closest)*nRays+tid))
          closest = set;
      if (closest == 0) return;
      
      hits.copy(tid,hits,size_t(closest)*nRays+tid);
      if (hitIDs)
        hitIDs[tid] = hitIDs[size_t(closest)*nRays+tid];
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

    MPIAll2all::~MPIAll2all()
    {
      freeBuffers();
    }

    void MPIAll2all::freeBuffers()
    {
      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        for (auto buffers : { &pld->send, &pld->recv }) {
          freeArray(device,buffers->raysOnly);
          freeHits(device,buffers->hitsOnly);
          freeArray(device,buffers->hitIDs);
        }
      }
    }

    void MPIAll2all::allocBuffers(bool needHitIDs)
    {
      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        /* every device in this island has the same queue size, so this
           is both the max number of rays we can receive, and the max
           number of hits we can get back for our own ones */
        const size_t N
          = size_t(device->rayQueue->size) * context->topo->islandSize();
        if (!pld->recv.raysOnly) {
          allocArray(device,pld->recv.raysOnly,N);
          pld->send.hitsOnly = allocHits(device,N);
          pld->recv.hitsOnly = allocHits(device,N);
        }
        if (needHitIDs && !pld->send.hitIDs) {
          allocArray(device,pld->send.hitIDs,N);
          allocArray(device,pld->recv.hitIDs,N);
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
      /* trace the received rays straight out of the receive buffer, and
         have trace write the hits (and hit IDs) straight into the
         buffers we'll send back to the rays' owners */
      std::vector<Context::RaysToTrace> raysToTrace;
      for (auto device : context->devices) {
        PLD *pld = getPLD(device);
        device->rtc->sync();
        raysToTrace.push_back({pld->recv.raysOnly,
                               pld->send.hitsOnly,
                               needHitIDs?pld->send.hitIDs:nullptr,
                               pld->numRemoteRaysReceived});
      }
      context->traceRaysLocally(worlds,raysToTrace,rngSeed,/*initHits*/true);
    }
  

    void MPIAll2all::sendAndReceiveRays()
    {
      auto topo = context->topo;
      auto &world = context->world;

      /* our rays get sent straight out of our emit queue */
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
        const void *sendBuf = device->rayQueue->emitRays;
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
                                       device->rayQueue->emitRays,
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
                           device->rayQueue->emitRays,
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
      exchangeHitData([](const PLD::Buffers &buffers)
                      { return buffers.hitsOnly.data; },
                      Hits::strideOf(hitFeatures));
      if (needHitIDs)
        exchangeHitData([](const PLD::Buffers &buffers)
                        { return (uint8_t *)buffers.hitIDs; },
                        sizeof(HitIDs));
    }

    template<typename GetBuffer>
    void MPIAll2all::exchangeHitData(const GetBuffer &getBuffer,
                                     size_t bytesPerHit)
    {
      auto &world = context->world;
      auto topo = context->topo;

      if (opt_mpi) {
        auto device = context->devices[0];
        device->rtc->sync();
        auto pld = getPLD(device);
        int myGID = device->globalRank();
        int myRayCount = device->rayQueue->numActive;
        int sendOfs = 0;
        int recvOfs = 0;
        void *recvBuf = getBuffer(pld->recv);
        void *sendBuf = getBuffer(pld->send);
        std::vector<int> recvOffsets(world.size);
        std::vector<int> recvCounts(world.size);
        std::vector<int> sendOffsets(world.size);
        std::vector<int> sendCounts(world.size);
        for (int peer=0;peer<world.size;peer++) {
          int sendCount = pld->perIslandPeer.rayCount[peer];
          int recvCount = myRayCount;
          sendOffsets[peer] = sendOfs * bytesPerHit;
          recvOffsets[peer] = recvOfs * bytesPerHit;
          sendCounts[peer] = sendCount * bytesPerHit;
          recvCounts[peer] = recvCount * bytesPerHit;
          recvOfs += recvCount;
          sendOfs += sendCount;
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

          int myRayCount = device->rayQueue->numActive;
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
                device->rtc->copyAsync(getBuffer(pld->recv)+recvOfs*bytesPerHit,
                                       getBuffer(pld->send)+sendOfs*bytesPerHit,
                                       recvCount*bytesPerHit);
            } else {
              world.recv(peerDev.worldRank,(ourDev.local << 8)+peerDev.local,
                         getBuffer(pld->recv)+recvOfs*bytesPerHit,
                         int(recvCount*bytesPerHit),req);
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
                         getBuffer(pld->send)+sendOfs*bytesPerHit,
                         int(sendCount*bytesPerHit),req);
              requests.push_back(req);
            }
            sendOfs += sendCount;
          }
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        requests.clear();
      }
    }

    // step 5: reduce the hits we received to the closest ones, and
    // tell shade where to find those (and the rays they belong to)
    void MPIAll2all::reduceReceivedHits(bool needHitIDs)
    {
      auto topo = context->topo;
      const int islandSize = topo->islandSize();

      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        const int myRayCount = device->rayQueue->numActive;
        HitIDs *hitIDs = needHitIDs ? pld->recv.hitIDs : nullptr;
        if (myRayCount > 0)
          __rtc_launch(device->rtc,
                       reduceHits,
                       divRoundUp(myRayCount,128),128,
                       // args
                       pld->recv.hitsOnly,
                       hitIDs,
                       myRayCount,
                       islandSize);

        /* the rays we received also include our own ones, so shade can
           read them from there; which leaves the emit queue available
           for writing new rays */
        size_t ourOffset = 0;
        const int ourIslandRank = topo->islandRankOf[device->globalRank()];
        for (int i=0;i<ourIslandRank;i++)
          ourOffset += pld->perIslandPeer.rayCount[i];
        device->rayQueue->traced = {
          pld->recv.raysOnly+ourOffset, pld->recv.hitsOnly, hitIDs
        };
      }

      for (auto device : context->devices)
        device->rtc->sync();
    }

  
    void MPIAll2all::traceRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs)
    {
      allocBuffers(needHitIDs);
      exchangeHowManyRaysEachDeviceHas();
      sendAndReceiveRays();
      traceAllReceivedRays(worlds,rngSeed,needHitIDs);
      sendAndReceiveHits(needHitIDs);
      reduceReceivedHits(needHitIDs);
    }
  
  }
}
