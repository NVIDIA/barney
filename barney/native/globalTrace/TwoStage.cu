// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "barney/native/MPIContext.h"
#include "barney/native/globalTrace/TwoStage.h"
#include <map>
#include <set>
#include "barney/native/DeviceGroup.h"
#include "barney/native/render/RayQueue.h"
#include "barney/native/FromEnv.h"

namespace BARNEY_NS {
  namespace native {

    extern void (*profHook)();
  
    std::vector<std::tuple<double,double,int,const char *>> kernelTimes;

#define TWO_STAGE_PROFILE 0
  
#if TWO_STAGE_PROFILE
# define ENTER() const double prof_t0 = getCurrentTime();
# define LEAVE(count,name)                                              \
    const double prof_t1 = getCurrentTime();                            \
    kernelTimes.push_back(std::make_tuple<double,double,int,const char *>((double)prof_t0,(double)prof_t1,(int)count,(const char *)name));
#else
# define ENTER() /* nothing */
# define LEAVE(count,name) /* nothing */
#endif
  
    int prof_rank;

    void twoStageProfHook()
    {
      std::stringstream ss;
      static double t00 = std::get<0>(kernelTimes[0]);
      for (auto kernel : kernelTimes) {
        double t0 = std::get<0>(kernel)-t00;
        double t1 = std::get<1>(kernel)-t00;
        int numItems = std::get<2>(kernel);
        const char *name = std::get<3>(kernel);

        ss << "r" << prof_rank << " [" << prettyDouble(t0) << "s.."
           << prettyDouble(t1) << "s = "
           << prettyDouble(t1-t0) << "s]: "
           << prettyNumber(numItems) << " items in "
           << name
           << " -> " << prettyDouble(1000000.f*(t1-t0)/numItems) << "s per mio items"
           << std::endl;
      }
      kernelTimes.clear();
      std::cout << ss.str();
    }
  
    /* defined in All2all.cu */
    __rtc_global
    void reduceHits(const rtc::ComputeInterface &ci,
                    Hits    hits,
                    HitIDs *hitIDs,
                    int nRays,
                    int numSets);

    /*! waves in which a group of ranks has fewer rays than this (in
        total) always exchange full hits: below that, the additional
        round trips cost more than the smaller messages can save */
    constexpr int minRaysForDistancesFirst = 16*1024;

    /*! marks rays that none of the ranks has found a hit for */
    constexpr uint8_t noWinner = 255;

    /*! extract the hits' distances. Misses are infinitely far away
        (rather than at the ray's tMax), so they never win */
    __rtc_global
    void getHitDistances(const rtc::ComputeInterface &ci,
                         float     *distances,
                         Hits       hits,
                         int        numHits)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= numHits) return;
      distances[tid]
        = hits.isMiss(tid)
        ? BARNEY_INF
        : hits.getDistance(tid);
#endif
    }

    /*! given 'numSets' consecutive sets of 'numRays' distances each
        (one per rank that traced these rays), find which rank has the
        closest hit, and count how many rays each rank wins. Same as in
        reduceHits(), the first one wins if there are several. */
    __rtc_global
    void pickWinners(const rtc::ComputeInterface &ci,
                     uint8_t     *winners,
                     int         *numWins,
                     const float *distances,
                     int          numRays,
                     int          numSets)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= numRays) return;

      float closest = BARNEY_INF;
      int   winner  = -1;
      for (int set=0;set<numSets;set++) {
        const float distance = distances[size_t(set)*numRays+tid];
        if (distance < closest) {
          closest = distance;
          winner  = set;
        }
      }
      winners[tid] = winner < 0 ? noWinner : uint8_t(winner);
      if (winner >= 0)
        ci.atomicAdd(numWins+winner,1);
#endif
    }

    /*! for the rays of one other rank: append all those hits where
        we're the winner to what we send to that rank. The order is
        arbitrary, so this also stores which ray each one is for */
    __rtc_global
    void packWinningHits(const rtc::ComputeInterface &ci,
                         Hits           packedHits,
                         /*! both hit IDs may be null if not required */
                         HitIDs        *packedHitIDs,
                         int           *rayIDs,
                         int           *numPacked,
                         Hits           hits,
                         const HitIDs  *hitIDs,
                         const uint8_t *winners,
                         int            numRays,
                         int            ourself)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= numRays) return;
      if (winners[tid] != ourself) return;

      const int slot = ci.atomicAdd(numPacked,1);
      packedHits.copy(slot,hits,tid);
      rayIDs[slot]     = tid;
      if (hitIDs)
        packedHitIDs[slot] = hitIDs[tid];
#endif
    }

    /*! write the winning hits we received over our own (farther) ones;
        every ray has at most one winner, so there are no conflicts */
    __rtc_global
    void unpackWinningHits(const rtc::ComputeInterface &ci,
                           Hits          hits,
                           /*! both hit IDs may be null if not required */
                           HitIDs       *hitIDs,
                           Hits          packedHits,
                           const HitIDs *packedHitIDs,
                           const int    *rayIDs,
                           int           numPacked)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= numPacked) return;
      const int rayID = rayIDs[tid];
      hits.copy(rayID,packedHits,tid);
      if (hitIDs)
        hitIDs[rayID] = packedHitIDs[tid];
#endif
    }
    
    bool TwoStage::supports(const WorkerTopo &topo, int numRanks)
    {
      const int numDevices = (int)topo.allDevices.size();
      if (numDevices != numRanks)
        return false;
      // more than one copy of the scene, or ranks that do not have any data
      if (topo.islands.size() != 1 || topo.islandSize() != numDevices)
        return false;
      std::set<int> ranks;
      std::map<size_t,int> gpuCountInHost;
      for (auto &dev : topo.allDevices) {
        ranks.insert(dev.worldRank);
        gpuCountInHost[dev.hostNameHash]++;
      }
      if ((int)ranks.size() != numRanks)
        return false;
      for (auto &count : gpuCountInHost)
        if (count.second != gpuCountInHost.begin()->second)
          return false;
      return true;
    }

    TwoStage::TwoStage(MPIContext *context)
      : GlobalTraceImpl(context),
        context(context),
        world(context->world),
        topo(context->topo.get()),
        logTopo(FromEnv::logTopo),
        logQueues(FromEnv::logQueues),
        opt_mpi(FromEnv::enabled("opt_mpi")),
        distancesFirst_crossNodes
        (!FromEnv::explicitlyDisabled("distances-first")),
        distancesFirst_intraNode
        (!FromEnv::explicitlyDisabled("distances-first") &&
         !FromEnv::explicitlyDisabled("distances-first-intra"))
    {
      prof_rank = world.rank;
#if TWO_STAGE_PROFILE
      profHook = twoStageProfHook;
#endif

      if (context->devices.size() != 1)
        throw std::runtime_error
          ("twostage all2all currently only works for one device per rank");
      this->device = context->devices[0];
    
      if (topo->islands.size() != 1)
        throw std::runtime_error
          ("twostage all2all currently only works for a single island");

      myGID = device->globalRank();
      numGlobal = topo->allDevices.size();
      global.rayCounts.resize(numGlobal);
      // sanity check that all physical nodes have same number of GPUs
      std::map<size_t,int> gpuCountInHost;
      int numHosts = 0;
      for (int gid=0; gid<context->topo->allDevices.size(); gid++) {
        auto &dev = context->topo->allDevices[gid];
        gpuCountInHost[dev.hostNameHash]++;
        numHosts = std::max(numHosts,topo->physicalHostIndexOf[gid]+1);
      }
      gpusPerHost = gpuCountInHost.begin()->second;
      for (auto count : gpuCountInHost)
        if (count.second != gpusPerHost)
          throw std::runtime_error
            ("twostage all2all currently requires same number of GPUs on all ranks");
      assert(numHosts * gpusPerHost == context->topo->allDevices.size());

      this->hostIdx = topo->physicalHostIndexOf[myGID];
      // allows oversubscription - we enumerate based on (host:process)
      // instead of (host.physialGPU)
      this->gpuIdx = topo->rankOnHost[myGID];
      _rankOf.resize(numGlobal);

      std::vector<int> logicalGidOfRank(numGlobal);
      int myLogicalGID = this->hostIdx * gpusPerHost + this->gpuIdx;
      world.allGather(logicalGidOfRank.data(),&myLogicalGID,1);
      for (int r=0;r<numGlobal;r++)
        _rankOf[logicalGidOfRank[r]] = r;
      this->numHosts = numGlobal / gpusPerHost;

      if (opt_mpi) {
        crossNodes.comm = world.split(this->gpuIdx);
        crossNodes.rayCounts.resize(crossNodes.comm.size);
        intraNode.comm = world.split(this->hostIdx);
        intraNode.rayCounts.resize(intraNode.comm.size);
      }
    
      if (logTopo) {
        world.barrier();
        if (context->myRank() == 0) {
          std::cout << "=========== TwoStage All2all ===========" << std::endl;
          std::cout << "- num MPI ranks (w/ one gpu each) " << numGlobal << std::endl;
          std::cout << "- detected num physical hosts " << numHosts << std::endl;
          std::cout << "- detected num (active) GPUs per host " << gpusPerHost << std::endl;
          PRINT(numHosts);
          PRINT(gpusPerHost);
          for (int h=0;h<numHosts;h++)
            for (int g=0;g<gpusPerHost;g++) {
              std::cout << "- gpu on rank " << (rankOf(h,g))
                        << " is logical h" << h << "g" << g << " {"
                        << topo->toString(rankOf(h,g)) << "}" << std::endl;
            }
        }
        world.barrier();
      }
    }


    TwoStage::~TwoStage()
    {
      freeBuffers();
    }

    void TwoStage::freeBuffers()
    {
      SetActiveGPU forDuration(device);
      for (int i=0;i<2;i++) {
        freeArray(device,raysOnly[i]);
        freeHits(device,hitsOnly[i]);
        freeArray(device,hitIDsOnly[i]);
      }
    }

    void TwoStage::allocBuffers(bool needHitIDs)
    {
      SetActiveGPU forDuration(device);
      /* every device has the same queue size, so neither stage can ever
         have more rays (or hits) than this */
      const size_t N = size_t(device->rayQueue->size) * numGlobal;
      for (int i=0;i<2;i++) {
        if (!raysOnly[i]) allocArray(device,raysOnly[i],N);
        if (!hitsOnly[i]) hitsOnly[i] = allocHits(device,N);
        if (needHitIDs && !hitIDsOnly[i]) allocArray(device,hitIDsOnly[i],N);
      }
    }

    // step 1: have all ranks exchange which (global) device has how
    // many rays (needed to set up the send/receives)
    void TwoStage::exchangeHowManyRaysEachDeviceHas()
    {
      ENTER();

      if (opt_mpi) {
      } else {
        int myRayCount = device->rayQueue->numActive;
        world.allGather(global.rayCounts.data(),&myRayCount,1);
    
        if (logQueues)  {
          if (myGID == 0) {
            std::cout << "ray counts (" << global.rayCounts.size() << "):";
            for (auto rc : global.rayCounts) std::cout << " " << rc;
            std::cout << std::endl;
          }
        }
      }
      LEAVE(1,"exchangeHowManyRaysEachDeviceHas");
    }
  
  
    /*! in this stage we have all each GPU exchange its rays with
      all GPUs that have same phsycail ID in all OTHER ranks, but NOT
      with other GPUs in same rank
    */
    /*! (asynchronously) copy that part of an exchange that a rank
        would otherwise send to itself. Do not use MPI for that: open
        mpi moves device memory that a rank sends to itself through host
        memory, at around 1GB/s */
    template<typename T>
    void TwoStage::copyOwnShare(T *dst, const T *src, int count)
    {
      if (count > 0)
        device->rtc->copyAsync(dst,src,count*sizeof(T));
    }

    void TwoStage::sendAndReceiveRays_crossNodes()
    {
      ENTER();
      /* our own rays get sent straight out of our emit queue */
      int myRayCount = device->rayQueue->numActive;
      Ray *ourRays = device->rayQueue->emitRays;

      if (opt_mpi) {
        crossNodes.comm.allGather(crossNodes.rayCounts.data(),&myRayCount,1);

        void *sendBuf = ourRays;
        int sendCount = myRayCount*sizeof(Ray);
        void *recvBuf = raysOnly[1];
        std::vector<int> recvCounts(crossNodes.comm.size);
        std::vector<int> recvOffsets(crossNodes.comm.size);
        int sumCounts = 0;
        for (int i=0;i<crossNodes.comm.size;i++) {
          recvOffsets[i] = sumCounts;
          recvCounts[i] = crossNodes.rayCounts[i]*sizeof(Ray);
          sumCounts += recvCounts[i];
        }
        crossNodes.sumRaysReceived = sumCounts / sizeof(Ray);
        if (logQueues) 
          printf("xchg-rays-cross r%i we have %i sumrecv %i first two counts %i %i\n",
                 myGID,myRayCount,crossNodes.sumRaysReceived,
                 crossNodes.rayCounts[0],
                 crossNodes.rayCounts[1]);
      
        device->rtc->sync();
        BN_MPI_CALL(Allgatherv(sendBuf,sendCount,
                               MPI_BYTE,
                               recvBuf,(int*)recvCounts.data(),(int*)recvOffsets.data(),
                               MPI_BYTE,
                               crossNodes.comm));
      } else {
        device->rtc->sync();
        std::vector<MPI_Request> requests;
        int recvOfs = 0;
        for (int h=0;h<numHosts;h++) {
          MPI_Request req;
          int recvCount = global.rayCounts[rankOf(h,gpuIdx)];
          if (logQueues) 
            printf("splat-cross r%i receiving %i from %i (q 0->1)\n",
                   myGID,recvCount,rankOf(h,gpuIdx));
          if (h == hostIdx) {
            copyOwnShare(raysOnly[1]+recvOfs,ourRays,recvCount);
          } else {
            world.recv(rankOf(h,gpuIdx),0,raysOnly[1]+recvOfs,
                       recvCount,req);
            requests.push_back(req);
          }
          recvOfs += recvCount;
        }
        crossNodes.sumRaysReceived = recvOfs;
        if (logQueues) 
          printf("splat-cross r%i total received %i\n",
                 myGID,crossNodes.sumRaysReceived);
    
        for (int h=0;h<numHosts;h++) {
          if (h == hostIdx) continue;
          MPI_Request req;
          if (logQueues) 
            printf("splat-cross r%i sending %i to %i (q 0->1)\n",
                   myGID,myRayCount,rankOf(h,gpuIdx));
          world.send(rankOf(h,gpuIdx),0,ourRays,myRayCount,req);
          requests.push_back(req);
        }
    
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        device->rtc->sync();
      }
      LEAVE(recvOfs,"sendAndReceiveRays_crossNodes");
    }
  

    /*! in this stage we have all each GPU exchange its rays with
      all GPUs that have same phsycail ID in all OTHER ranks, but NOT
      with other GPUs in same rank
    */
    void TwoStage::sendAndReceiveRays_intraNode()
    {
      ENTER();

      if (opt_mpi) {
        int numRaysWeHave = crossNodes.sumRaysReceived;
        intraNode.comm.allGather(intraNode.rayCounts.data(),&numRaysWeHave,1);

        void *sendBuf = raysOnly[1];
        void *recvBuf = raysOnly[0];

        int sendCount = numRaysWeHave*sizeof(Ray);
        std::vector<int> recvCounts(intraNode.comm.size);
        std::vector<int> recvOffsets(intraNode.comm.size);
        int sumCounts = 0;
        for (int i=0;i<intraNode.comm.size;i++) {
          recvOffsets[i] = sumCounts;
          recvCounts[i] = intraNode.rayCounts[i]*sizeof(Ray);
          sumCounts += recvCounts[i];
        }
        intraNode.sumRaysReceived = sumCounts / sizeof(Ray);

        if (logQueues) 
          printf("xchg-rays-intra r%i we have %i sumrecv %i\n",
                 myGID,numRaysWeHave,intraNode.sumRaysReceived);
        device->rtc->sync();
        BN_MPI_CALL(Allgatherv(sendBuf,sendCount,
                               MPI_BYTE,
                               recvBuf,(int*)recvCounts.data(),(int*)recvOffsets.data(),
                               MPI_BYTE,
                               intraNode.comm));
      } else {
        device->rtc->sync();
        std::vector<MPI_Request> requests;
        int recvOfs = 0;
        for (int g=0;g<gpusPerHost;g++) {
          MPI_Request req;
          int raysOnPeer = 0;
          for (int h=0;h<numHosts;h++)
            raysOnPeer += global.rayCounts[rankOf(h,g)];
          if (logQueues) 
            printf("splat-intra r%i receiving %i from %i (q 1->0)\n",
                   myGID,raysOnPeer,rankOf(hostIdx,g));
          if (g == gpuIdx) {
            copyOwnShare(raysOnly[0]+recvOfs,raysOnly[1],raysOnPeer);
          } else {
            world.recv(rankOf(hostIdx,g),0,
                       raysOnly[0]+recvOfs,raysOnPeer,
                       req);
            requests.push_back(req);
          }
          recvOfs += raysOnPeer;
        }
        intraNode.sumRaysReceived = recvOfs;
        if (logQueues) 
          printf("splat-intra r%i total received %i\n",
                 myGID,intraNode.sumRaysReceived);

        int numRaysWeHave = 0;
        for (int h=0;h<numHosts;h++)
          numRaysWeHave += global.rayCounts[rankOf(h,gpuIdx)];
        for (int g=0;g<gpusPerHost;g++) {
          if (g == gpuIdx) continue;
          MPI_Request req;
          if (logQueues) 
            printf("splat-intra r%i sending %i to %i (q 1->0)\n",
                   myGID,numRaysWeHave,rankOf(hostIdx,g));
          world.send(rankOf(hostIdx,g),0,
                     raysOnly[1],numRaysWeHave,
                     req);
          requests.push_back(req);
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        device->rtc->sync();
      }
    
      LEAVE(recvOfs,"sendAndReceiveRays_intraNode");
    }

  

    void TwoStage::traceRays(const std::vector<World *> &worlds,
                             uint32_t rngSeed,
                             bool needHitIDs) 
    {
      allocBuffers(needHitIDs);
      exchangeHowManyRaysEachDeviceHas();
      sendAndReceiveRays_crossNodes();
      sendAndReceiveRays_intraNode();

      traceAllReceivedRays(worlds,rngSeed,needHitIDs);

      /* 'hits' is where the current hits are, 'other' the buffers that
         are free for the next exchange to use */
      HitBuffers hits  = { hitsOnly[0], needHitIDs?hitIDsOnly[0]:nullptr };
      HitBuffers other = { hitsOnly[1], needHitIDs?hitIDsOnly[1]:nullptr };

      const HitGroup intra = getIntraNodeGroup();
      if (distancesFirst_intraNode && canUseDistancesFirst(intra)) {
        exchangeWinningHits(intra,hits,other);
      } else if (intra.size() > 1) {
        exchangeHits_intraNode(other.hits.data,hits.hits.data,
                              hits.hits.stride);
        if (needHitIDs)
          exchangeHits_intraNode(other.hitIDs,hits.hitIDs,sizeof(HitIDs));
        reduceHits_intraNode(other);
        std::swap(hits,other);
      }

      const HitGroup cross = getCrossNodesGroup();
      if (distancesFirst_crossNodes && canUseDistancesFirst(cross)) {
        exchangeWinningHits(cross,hits,other);
      } else if (cross.size() > 1) {
        exchangeHits_crossNodes(other.hits.data,hits.hits.data,
                               hits.hits.stride);
        if (needHitIDs)
          exchangeHits_crossNodes(other.hitIDs,hits.hitIDs,sizeof(HitIDs));
        reduceHits_crossNodes(other);
        std::swap(hits,other);
      }

      /* the rays we traced also include our own ones, so shade can read
         them from there; which leaves the emit queue available for
         writing new rays. those are ordered by gpu first, then by
         host */
      size_t ourOffset = 0;
      if (opt_mpi) {
        for (int i=0;i<intraNode.comm.rank;i++)
          ourOffset += intraNode.rayCounts[i];
        for (int i=0;i<crossNodes.comm.rank;i++)
          ourOffset += crossNodes.rayCounts[i];
      } else {
        for (int g=0;g<gpuIdx;g++)
          for (int h=0;h<numHosts;h++)
            ourOffset += global.rayCounts[rankOf(h,g)];
        for (int h=0;h<hostIdx;h++)
          ourOffset += global.rayCounts[rankOf(h,gpuIdx)];
      }
      device->rayQueue->traced = {
        raysOnly[0]+ourOffset,
        hits.hits,
        hits.hitIDs
      };
    }


    void TwoStage::traceAllReceivedRays(const std::vector<World *> &worlds,
                                        uint32_t rngSeed,
                                        bool needHitIDs)
    {
    
      SetActiveGPU forDuration(device);
      int numRaysWeHaveTotal = intraNode.sumRaysReceived;
      ENTER();
      if (logQueues) 
        printf("localtrace r%i total rays %i\n",
               myGID,numRaysWeHaveTotal);
      device->rtc->sync();
      /* trace the received rays straight out of the receive buffer,
         and have trace write hits and hit IDs straight into the
         buffers that get sent back in the intra-node hit exchange */
      context->traceRaysLocally(worlds,
                                {{raysOnly[0],
                                  hitsOnly[0],
                                  needHitIDs?hitIDsOnly[0]:nullptr,
                                  numRaysWeHaveTotal}},
                                rngSeed,/*initHits*/true);
      device->rtc->sync();
      LEAVE(numRaysWeHaveTotal,"localTrace");
    }
  
    TwoStage::HitGroup TwoStage::getIntraNodeGroup()
    {
      HitGroup group;
      if (opt_mpi) {
        group.comm = &intraNode.comm;
        group.self = intraNode.comm.rank;
        for (int i=0;i<intraNode.comm.size;i++)
          group.add(i,intraNode.rayCounts[i]);
      } else {
        group.comm = &world;
        group.self = gpuIdx;
        for (int g=0;g<gpusPerHost;g++) {
          int raysOnPeer = 0;
          for (int h=0;h<numHosts;h++)
            raysOnPeer += global.rayCounts[rankOf(h,g)];
          group.add(rankOf(hostIdx,g),raysOnPeer);
        }
      }
      return group;
    }

    TwoStage::HitGroup TwoStage::getCrossNodesGroup()
    {
      HitGroup group;
      if (opt_mpi) {
        group.comm = &crossNodes.comm;
        group.self = crossNodes.comm.rank;
        for (int i=0;i<crossNodes.comm.size;i++)
          group.add(i,crossNodes.rayCounts[i]);
      } else {
        group.comm = &world;
        group.self = hostIdx;
        for (int h=0;h<numHosts;h++)
          group.add(rankOf(h,gpuIdx),global.rayCounts[rankOf(h,gpuIdx)]);
      }
      return group;
    }

    /*! all ranks in a group have the same ray counts, so they all come
        to the same result */
    bool TwoStage::canUseDistancesFirst(const HitGroup &group)
    {
      return group.size() > 1
        && group.size() < noWinner
        && group.numRays >= minRaysForDistancesFirst;
    }

    void TwoStage::exchangeWinningHits(const HitGroup &group,
                                       HitBuffers     &hits,
                                       HitBuffers     &other)
    {
      ENTER();
      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      const int numRanks   = group.size();
      const int self       = group.self;
      const int numRays    = group.numRays;
      const int numOurRays = group.rayCount[self];
      const int ourOfs     = group.rayOfs[self];
      const int bs = 128;

      /* once all rays have arrived in raysOnly[0] nobody needs
         raysOnly[1] any more, so we can use that for all temporary
         data; this requires 13 bytes per ray, and has space for 40 */
      static_assert(sizeof(Ray) >= 2*sizeof(float)+sizeof(int)+sizeof(uint8_t));
      uint8_t *scratch = (uint8_t *)raysOnly[1];
      auto allocScratch = [&](size_t numBytes) {
        uint8_t *ptr = scratch;
        scratch += (numBytes+15) & ~size_t(15);
        return ptr;
      };
      /* distances of all hits we found, ordered like those */
      float *ourDistances = (float *)allocScratch(numRays*sizeof(float));
      /* distances that each of the ranks found for our own rays */
      float *distances    = (float *)allocScratch(size_t(numRanks)*numOurRays
                                                  *sizeof(float));
      /* which ray each of the packed hits is for */
      int   *rayIDs       = (int *)allocScratch(numRays*sizeof(int));
      /* number of hits we get from, respectively send to, each rank */
      int   *recvCounts   = (int *)allocScratch(numRanks*sizeof(int));
      int   *sendCounts   = (int *)allocScratch(numRanks*sizeof(int));
      /* winner of each ray; ordered like the hits, too */
      uint8_t *winners    = allocScratch(numRays);
      assert(scratch <= (uint8_t *)(raysOnly[1]
                                    +size_t(device->rayQueue->size)*numGlobal));

      std::vector<MPI_Request> requests;
      auto recv = [&](int peer, int tag, auto *ptr, int count) {
        if (count == 0) return;
        MPI_Request req;
        group.comm->recv(group.rank[peer],tag,ptr,count,req);
        requests.push_back(req);
      };
      auto send = [&](int peer, int tag, const auto *ptr, int count) {
        if (count == 0) return;
        MPI_Request req;
        group.comm->send(group.rank[peer],tag,ptr,count,req);
        requests.push_back(req);
      };
      auto waitAll = [&]() {
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),
                            MPI_STATUSES_IGNORE));
        requests.clear();
      };

      // ------------------------------------------------------------------
      // step 1: tell each ray's owner how far away our hits are
      // ------------------------------------------------------------------
      rtc->memsetAsync(recvCounts,0,numRanks*sizeof(int));
      rtc->memsetAsync(sendCounts,0,numRanks*sizeof(int));
      __rtc_launch(rtc,getHitDistances,divRoundUp(numRays,bs),bs,
                   ourDistances,hits.hits,numRays);
      copyOwnShare(distances+size_t(self)*numOurRays,
                   ourDistances+ourOfs,numOurRays);
      rtc->sync();
      for (int i=0;i<numRanks;i++)
        if (i != self)
          recv(i,0,distances+size_t(i)*numOurRays,numOurRays);
      for (int i=0;i<numRanks;i++)
        if (i != self)
          send(i,0,ourDistances+group.rayOfs[i],group.rayCount[i]);
      waitAll();

      // ------------------------------------------------------------------
      // step 2: pick the winner for each of our own rays, and tell
      // everybody who that is
      // ------------------------------------------------------------------
      if (numOurRays > 0)
        __rtc_launch(rtc,pickWinners,divRoundUp(numOurRays,bs),bs,
                     winners+ourOfs,recvCounts,
                     (const float *)distances,numOurRays,numRanks);
      std::vector<int> numToRecv(numRanks), numToSend(numRanks);
      rtc->copyAsync(numToRecv.data(),recvCounts,numRanks*sizeof(int));
      rtc->sync();
      for (int i=0;i<numRanks;i++)
        if (i != self)
          recv(i,0,winners+group.rayOfs[i],group.rayCount[i]);
      for (int i=0;i<numRanks;i++)
        if (i != self)
          send(i,0,winners+ourOfs,numOurRays);
      waitAll();

      // ------------------------------------------------------------------
      // step 3: send the hits that did win to the rays' owners. What we
      // send to any other rank goes to where that rank's rays are in
      // 'hits'; which leaves the part of our own rays for what we
      // receive (each of our rays gets at most one hit)
      // ------------------------------------------------------------------
      for (int i=0;i<numRanks;i++) {
        const int ofs   = group.rayOfs[i];
        const int count = group.rayCount[i];
        if (i == self || count == 0) continue;
        __rtc_launch(rtc,packWinningHits,divRoundUp(count,bs),bs,
                     other.hits+ofs,
                     other.hitIDs?other.hitIDs+ofs:(HitIDs *)nullptr,
                     rayIDs+ofs,sendCounts+i,
                     hits.hits+ofs,
                     (const HitIDs *)(hits.hitIDs?hits.hitIDs+ofs:nullptr),
                     (const uint8_t *)winners+ofs,
                     count,self);
      }
      rtc->copyAsync(numToSend.data(),sendCounts,numRanks*sizeof(int));
      rtc->sync();

      int numReceived = 0;
      for (int i=0;i<numRanks;i++) {
        if (i == self) continue;
        const int ofs = ourOfs+numReceived;
        recv(i,0,(other.hits+ofs).data,numToRecv[i]*other.hits.stride);
        recv(i,1,rayIDs+ofs,numToRecv[i]);
        if (hits.hitIDs)
          recv(i,2,other.hitIDs+ofs,numToRecv[i]);
        numReceived += numToRecv[i];
      }
      for (int i=0;i<numRanks;i++) {
        if (i == self) continue;
        const int ofs = group.rayOfs[i];
        send(i,0,(other.hits+ofs).data,numToSend[i]*other.hits.stride);
        send(i,1,rayIDs+ofs,numToSend[i]);
        if (hits.hitIDs)
          send(i,2,other.hitIDs+ofs,numToSend[i]);
      }
      waitAll();
      if (logQueues)
        printf("winning-hits r%i: %i of %i rays' hits are from others\n",
               myGID,numReceived,numOurRays);

      // ------------------------------------------------------------------
      // and merge these into those we found ourselves
      // ------------------------------------------------------------------
      hits.hits = hits.hits+ourOfs;
      if (hits.hitIDs) hits.hitIDs += ourOfs;
      if (numReceived > 0)
        __rtc_launch(rtc,unpackWinningHits,divRoundUp(numReceived,bs),bs,
                     hits.hits,hits.hitIDs,
                     other.hits+ourOfs,
                     (const HitIDs *)(hits.hitIDs?other.hitIDs+ourOfs:nullptr),
                     (const int *)rayIDs+ourOfs,
                     numReceived);
      rtc->sync();
      LEAVE(numRays,"exchangeWinningHits");
    }

    void TwoStage::exchangeHits_intraNode(void *_dst, const void *_src,
                                         size_t bytesPerHit)
    {
      uint8_t       *const dst = (uint8_t *)_dst;
      const uint8_t *const src = (const uint8_t *)_src;
      ENTER();
      if (opt_mpi) {
        const void *sendBuf = src;
        void *recvBuf = dst;
        std::vector<int> sendOffsets(intraNode.comm.size);
        std::vector<int> sendCounts(intraNode.comm.size);
        std::vector<int> recvOffsets(intraNode.comm.size);
        std::vector<int> recvCounts(intraNode.comm.size);
        int recvSum = 0;
        int sendSum = 0;
        for (int i=0;i<intraNode.comm.size;i++) {
          int recvCount = crossNodes.sumRaysReceived;
          int sendCount = intraNode.rayCounts[i];
          recvOffsets[i] = recvSum*bytesPerHit;
          sendOffsets[i] = sendSum*bytesPerHit;
          recvCounts[i] = recvCount*bytesPerHit;
          sendCounts[i] = sendCount*bytesPerHit;
          sendSum += sendCount;
          recvSum += recvCount;
        }
        BN_MPI_CALL(Alltoallv(sendBuf,
                              (const int*)sendCounts.data(),
                              (const int*)sendOffsets.data(),
                              MPI_BYTE,
                              recvBuf,
                              (const int*)recvCounts.data(),
                              (const int*)recvOffsets.data(),
                              MPI_BYTE,
                              intraNode.comm));
      } else {
        device->rtc->sync();
        std::vector<MPI_Request> requests;
        int recvOfs = 0;
        uint8_t *ownShare = nullptr;
        for (int g=0;g<gpusPerHost;g++) {
          MPI_Request req;
          int recvCount = 0;
          for (int h=0;h<numHosts;h++)
            recvCount += global.rayCounts[rankOf(h,gpuIdx)];
          if (g == gpuIdx)
            ownShare = dst+recvOfs*bytesPerHit;
          else {
            world.recv(rankOf(hostIdx,g),0,
                       dst+recvOfs*bytesPerHit,
                       int(recvCount*bytesPerHit),req);
            requests.push_back(req);
          }
          if (logQueues) 
            printf("xchg-intra r%i receiving %i from %i (q0->1)\n",
                   myGID,recvCount,rankOf(hostIdx,g));
          recvOfs += recvCount;
        }

        // and matching sends
        int sendOfs = 0;
        for (int g=0;g<gpusPerHost;g++) {
          int sendCount = 0;
          for (int h=0;h<numHosts;h++)
            sendCount += global.rayCounts[rankOf(h,g)];
          MPI_Request req;
          if (g == gpuIdx)
            copyOwnShare(ownShare,src+sendOfs*bytesPerHit,
                         int(sendCount*bytesPerHit));
          else {
            world.send(rankOf(hostIdx,g),0,
                       src+sendOfs*bytesPerHit,
                       int(sendCount*bytesPerHit),req);
            requests.push_back(req);
          }
          if (logQueues) 
            printf("xchg-intra r%i sending %i to %i (q0->1)\n",
                   myGID,sendCount,rankOf(hostIdx,g));
          sendOfs += sendCount;
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        device->rtc->sync();
      }
      LEAVE(recvOfs,"exchangeHits_intraNode");
    }


    void TwoStage::reduceHits_intraNode(const HitBuffers &buffers)
    {
      ENTER();
      SetActiveGPU forDuration(device);
      int numUniqueRaysThisGPU = crossNodes.sumRaysReceived;
      // int g = gpuIdx;
      // for (int h=0;h<numHosts;h++)
      //   numUniqueRaysThisGPU += rayCounts[rankOf(h,g)];

      if (logQueues) 
        printf("r%i intra-reducing %i sets of %i hits (q1)\n",
               myGID,
               gpusPerHost,
               numUniqueRaysThisGPU);
      if (numUniqueRaysThisGPU > 0)
        __rtc_launch(device->rtc,
                     reduceHits,
                     divRoundUp(numUniqueRaysThisGPU,128),128,
                     // args
                     buffers.hits,
                     buffers.hitIDs,
                     numUniqueRaysThisGPU,
                     gpusPerHost);
      device->rtc->sync();
      LEAVE(numUniqueRaysThisGPU*gpusPerHost,"reduceHits_intraNode");
    }
  
    void TwoStage::exchangeHits_crossNodes(void *_dst, const void *_src,
                                          size_t bytesPerHit)
    {
      uint8_t       *const dst = (uint8_t *)_dst;
      const uint8_t *const src = (const uint8_t *)_src;
      ENTER();
      if (opt_mpi) {
        int myRayCount = device->rayQueue->numActive;
        const void *sendBuf = src;
        void *recvBuf = dst;
        std::vector<int> sendOffsets(crossNodes.comm.size);
        std::vector<int> sendCounts(crossNodes.comm.size);
        std::vector<int> recvOffsets(crossNodes.comm.size);
        std::vector<int> recvCounts(crossNodes.comm.size);
        int recvSum = 0;
        int sendSum = 0;
        for (int i=0;i<crossNodes.comm.size;i++) {
          int recvCount = myRayCount;
          int sendCount = crossNodes.rayCounts[i];
          recvOffsets[i] = recvSum*bytesPerHit;
          sendOffsets[i] = sendSum*bytesPerHit;
          recvCounts[i] = recvCount*bytesPerHit;
          sendCounts[i] = sendCount*bytesPerHit;
          sendSum += sendCount;
          recvSum += recvCount;
        }
        if (logQueues) 
          printf("xchg-hits-cross r%i myRayCount %i sendSum %i recvSum %i\n",
                 myGID,myRayCount,sendSum,recvSum);
        BN_MPI_CALL(Alltoallv(sendBuf,
                              (const int*)sendCounts.data(),
                              (const int*)sendOffsets.data(),
                              MPI_BYTE,
                              recvBuf,
                              (const int*)recvCounts.data(),
                              (const int*)recvOffsets.data(),
                              MPI_BYTE,
                              crossNodes.comm));
      } else {
        device->rtc->sync();
        std::vector<MPI_Request> requests;
        int recvOfs = 0;
        uint8_t *ownShare = nullptr;
        int recvCount = global.rayCounts[rankOf(hostIdx,gpuIdx)];
        for (int h=0;h<numHosts;h++) {
          MPI_Request req;

          if (logQueues) 
            printf("xchg-intra r%i receiving %i from %i (q1->0)\n",
                   myGID,recvCount,rankOf(h,gpuIdx));
          if (h == hostIdx)
            ownShare = dst+recvOfs*bytesPerHit;
          else {
            world.recv(rankOf(h,gpuIdx),0,
                       dst+recvOfs*bytesPerHit,
                       int(recvCount*bytesPerHit),req);
            requests.push_back(req);
          }
          recvOfs += recvCount;
        }

        // and matching sends
        int sendOfs = 0;
        for (int h=0;h<numHosts;h++) {
          MPI_Request req;
          int sendCount = global.rayCounts[rankOf(h,gpuIdx)];
          if (logQueues) 
            printf("xchg-intra r%i sending %i to %i (q1->0)\n",
                   myGID,sendCount,rankOf(h,gpuIdx));
          if (h == hostIdx)
            copyOwnShare(ownShare,src+sendOfs*bytesPerHit,
                         int(sendCount*bytesPerHit));
          else {
            world.send(rankOf(h,gpuIdx),0,
                       src+sendOfs*bytesPerHit,
                       int(sendCount*bytesPerHit),req);
            requests.push_back(req);
          }
          sendOfs += sendCount;
        }
    
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        device->rtc->sync();
      }
      LEAVE(recvOfs,"exchangeHits_crossNodes");
    }
  
    void TwoStage::reduceHits_crossNodes(const HitBuffers &buffers)
    {
      ENTER();
      SetActiveGPU forDuration(device);
      int numUniqueRaysThisGPU
        = opt_mpi
        ? device->rayQueue->numActive
        : global.rayCounts[rankOf(hostIdx,gpuIdx)];
      if (logQueues) 
        printf("r%i cross-reducing %i sets of %i hits (q0)\n",
               myGID,numHosts,numUniqueRaysThisGPU);
      if (numUniqueRaysThisGPU > 0)
        __rtc_launch(device->rtc,
                     reduceHits,
                     divRoundUp(numUniqueRaysThisGPU,128),128,
                     // args
                     buffers.hits,
                     buffers.hitIDs,
                     numUniqueRaysThisGPU,
                     numHosts);
      device->rtc->sync();
      LEAVE(numUniqueRaysThisGPU*numHosts,"reduceHits_crossNodes");
    }
  
  }
}
