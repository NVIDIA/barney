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

    /*! for now, only implmenet for
      a) single device per rank
      b) single island
      c) fixed number of ranks per physical host
    */
    struct TwoStage : public GlobalTraceImpl {
      int hostIdx;
      int gpuIdx;
      int myGID;

      int gpusPerHost;
      int numGlobal;
      int numHosts;
    
      /*! [1] receives the rays of the cross-node stage, [0] those of
          the intra-node stage (which are also the ones that get
          traced); our own rays get sent straight out of our ray
          queue */
      Ray *raysOnly[2] = { 0, 0 };
      Hits hitsOnly[2];
      /*! hit IDs, exchanged and reduced exactly like hitsOnly[]; only
          allocated once trace first gets asked for those */
      HitIDs  *hitIDsOnly[2] = { 0, 0 };
      WorkerTopo *topo;
      Device *device;
      MPIContext *const context;
      struct {
        std::vector<int> rayCounts;
      } global;
      const bool logTopo;
      const bool logQueues;
      const bool opt_mpi;
      /*! whether to use exchangeWinningHits() for the cross-node stage,
          and for the intra-node one. Both are on by default;
          BARNEY_CONFIG=distances-first=off disables both, and
          distances-first-intra=off only the intra-node one */
      const bool distancesFirst_crossNodes;
      const bool distancesFirst_intraNode;

      /*! hits, and (if needed; else null) the hit IDs that go with those */
      struct HitBuffers {
        Hits    hits;
        HitIDs *hitIDs;
      };

      /*! a group of ranks that have all traced the same rays, namely, all
          rays of rank[0], followed by all rays of rank[1], etc */
      struct HitGroup {
        void add(int rank, int rayCount)
        {
          this->rank.push_back(rank);
          this->rayOfs.push_back(numRays);
          this->rayCount.push_back(rayCount);
          numRays += rayCount;
        }
        int size() const { return (int)rank.size(); }

        /*! the communicator that rank[] refers to */
        Comm *comm = nullptr;
        /*! which one of the group's ranks we are */
        int self = -1;
        std::vector<int> rank, rayOfs, rayCount;
        int numRays = 0;
      };

      /*! whether two-stage can be used at all: it needs exactly one
          GPU per rank, all ranks together to hold exactly one copy of
          the scene, and the same number of GPUs on each node. Only
          depends on data that all ranks have, so that all ranks get
          the same answer */
      static bool supports(const WorkerTopo &topo, int numRanks);

      TwoStage(MPIContext *context);
      ~TwoStage() override;

      void freeBuffers() override;
      void traceRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs) override;
    
      /*! make sure all buffers we need are allocated */
      void allocBuffers(bool needHitIDs);
      void exchangeHowManyRaysEachDeviceHas();    
      template<typename T>
      void copyOwnShare(T *dst, const T *src, int count);
      void sendAndReceiveRays_crossNodes();
      void sendAndReceiveRays_intraNode();
      HitGroup getIntraNodeGroup();
      HitGroup getCrossNodesGroup();
      static bool canUseDistancesFirst(const HitGroup &group);
      /*! exchange and reduce hits within the given group, but have
          ranks first only send the distances of their hits, and then
          only the closest hits themselves. On return, 'hits' points to
          the closest hits of our own rays (within the same buffer);
          'other' gets used for temporary data. */
      void exchangeWinningHits(const HitGroup &group,
                               HitBuffers     &hits,
                               HitBuffers     &other);

      /*! exchange one kind of per-ray hit data (hits, or hit IDs) of
          given size between the stages, with all ranks sending all
          their hits */
      void exchangeHits_crossNodes(void *dst, const void *src,
                                   size_t bytesPerHit);
      void exchangeHits_intraNode(void *dst, const void *src,
                                  size_t bytesPerHit);
    
      void reduceHits_intraNode(const HitBuffers &buffers);
      void reduceHits_crossNodes(const HitBuffers &buffers);

      int rankOf(int hostIdx, int gpuIdx)
      { return _rankOf[hostIdx*gpusPerHost+gpuIdx]; }
      std::vector<int> _rankOf;

      // step 3: trace all rays on each device
      void traceAllReceivedRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs);

      Comm &world;

      // only used for opt_mpi variant:
      // struct {
      //   int numRaysReceived;
      // } bothStages;
      struct {
        int sumRaysReceived;
        // opt_mpi only:
        Comm comm;
        std::vector<int> rayCounts;
      } intraNode;
      struct {
        int sumRaysReceived;
        // opt_mpi only:
        Comm comm;
        std::vector<int> rayCounts;
      } crossNodes;
    };

  }
}
