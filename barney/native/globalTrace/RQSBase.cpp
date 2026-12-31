// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/globalTrace/RQSBase.h"
#include "native/render/RayQueue.h"
#include "native/FromEnv.h"

namespace BARNEY_NS {
  namespace native {

    RQSBase::PLD *RQSBase::getPLD(Device *device)
    { return &perLogical[device->deviceIdx]; }

  
    RQSBase::RQSBase(Context *context)
      : GlobalTraceImpl(context),
        perLogical(context->devices.size())
    {
      auto topo = context->topo;
      int islandSize = topo->islandSize();
      bool minimizeNetworkHops = FromEnv::enabled("opt_mpi");
      for (int local = 0; local < perLogical.size(); local++) {
        auto &pld = perLogical[local];
        int myDev = topo->find(context->myRank(),local);
        int myIsland = topo->islandOf[myDev];
        int myIslandRank = topo->islandRankOf[myDev];
        int myNext=-1;
        int myPrev=-1;
      
        if (minimizeNetworkHops) {
          /* make a list of all devices that are in the same island as
             we are - store that in a tuple with device gid last, and
             host and gpu index is tuple slots 0 and 1, respectively,
             such that we can then sort by order host->gpu->devID */
          std::vector<std::tuple</*host*/int,/*gpu*/int,/*devID*/int>> devsInIsland;
          for (int devID=0; devID<topo->allDevices.size(); devID++) {
            auto dev = topo->allDevices[devID];
            if (topo->islandOf[devID] == myIsland)
              devsInIsland.push_back({
                  topo->physicalHostIndexOf[devID],
                  topo->physicalGpuIndexOf[devID],
                  devID});
          }
          assert(devsInIsland.size() == islandSize);
          /* sort the devsInIsland tuples. after this sort we should
             have a list of all devices that is sorted such thatwe have
             all those device on host 0 first, etc; and those on the
             same host are sroted by gpu ID. In this order, devices that
             ARE on the same host will appear next to each other in that
             sorted list. */
          std::sort(devsInIsland.begin(),devsInIsland.end());
          int myIdx = 0;
          while (std::get<2>(devsInIsland[myIdx]) != myDev) ++myIdx;
          myNext = std::get<2>(devsInIsland[(myIdx+1)%islandSize]);
          myPrev = std::get<2>(devsInIsland[(myIdx+islandSize-1)%islandSize]);
        } else {
          myNext = topo->islands[myIsland]
            [(myIslandRank+1) % islandSize];
          myPrev = topo->islands[myIsland]
            [(myIslandRank+islandSize-1) % islandSize];
        }
      
        pld.myDev       = &topo->allDevices[myDev];
        pld.sendPartner = &topo->allDevices[myNext];
        pld.recvPartner = &topo->allDevices[myPrev];
      }
  
      if (FromEnv::logTopo) {
        std::stringstream ss;
        for (int localIdx=0;localIdx<context->devices.size();localIdx++) {
          auto device = context->devices[localIdx];
          auto pld = getPLD(device);
          int gid = pld->myDev->gid;
          ss << "#bn.rqs(" << context->myRank() << "." << localIdx << "):"
             << " island " << topo->islandOf[gid]
             << "\n device { " << topo->toString(gid) << "}"
             << "\n sendsTo { " << topo->toString(pld->sendPartner->gid) << " }" 
             << "\n recvsFrom { " << topo->toString(pld->recvPartner->gid) << " }" 
             << "\n";
        }
        std::cout << ss.str();
      }
    
    }


    RQSBase::~RQSBase()
    {
      freeBuffers();
    }

    void RQSBase::freeBuffers()
    {
      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        auto pld = getPLD(device);
        freeArray(device,pld->rays);
        freeHits(device,pld->hits);
        freeHits(device,pld->recvHits);
        freeArray(device,pld->hitIDs);
        freeArray(device,pld->recvHitIDs);
      }
    }

    void RQSBase::allocBuffers(bool needHitIDs)
    {
      const bool haveToForward = context->topo->islandSize() > 1;
      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        auto pld = getPLD(device);
        const int size = device->rayQueue->size;
        if (!pld->rays) {
          allocArray(device,pld->rays,size);
          pld->hits = allocHits(device,size);
          if (haveToForward)
            pld->recvHits = allocHits(device,size);
        }
        if (needHitIDs && !pld->hitIDs) {
          allocArray(device,pld->hitIDs,size);
          if (haveToForward)
            allocArray(device,pld->recvHitIDs,size);
        }
      }
    }

    void RQSBase::traceRays(const std::vector<World *> &worlds,
                            uint32_t rngSeed,
                            bool needHitIDs)
    {
      allocBuffers(needHitIDs);
      for (auto device : context->devices) {
        auto pld = getPLD(device);
        std::swap(pld->rays,device->rayQueue->emitRays);
        pld->numRays = device->rayQueue->numActive;
      }
      
      const int numCycles = context->topo->islandSize();
      for (int cycle=0;cycle<numCycles;cycle++) {
        if (FromEnv::logQueues) 
          std::cout << "----- glob-trace -> locally) "
                    << " -----------" << std::endl;

        std::vector<Context::RaysToTrace> raysToTrace;
        for (auto device : context->devices) {
          auto pld = getPLD(device);
          raysToTrace.push_back({pld->rays,pld->hits,
                                 needHitIDs?pld->hitIDs:nullptr,
                                 pld->numRays});
        }
        /* the first trace starts the rays' hits; all following ones
           (after the rays got forwarded to the next device) continue
           from the closest hit found so far */
        context->traceRaysLocally(worlds,raysToTrace,rngSeed,
                                  /*initHits*/cycle == 0);
        if (numCycles == 1)
          break;

        /* note we also have to do this after the last cycle: that's
           what gets the rays back to where they came from */
        forwardRays(needHitIDs);
        for (auto device : context->devices) {
          auto pld = getPLD(device);
          std::swap(pld->rays,device->rayQueue->emitRays);
          std::swap(pld->hits,pld->recvHits);
          if (needHitIDs)
            std::swap(pld->hitIDs,pld->recvHitIDs);
          pld->numRays = pld->numRecv;
        }
      }

      for (auto device : context->devices) {
        auto pld = getPLD(device);
        assert(pld->numRays == device->rayQueue->numActive);
        device->rayQueue->traced = {
          pld->rays, pld->hits, needHitIDs?pld->hitIDs:nullptr
        };
      }
    } 

  }
}
