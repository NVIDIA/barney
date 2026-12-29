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
      Hit *hitsOnly[2] = { 0, 0 };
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

      TwoStage(MPIContext *context);
      ~TwoStage() override;
      void traceRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs) override;
    
      /*! make sure all buffers we need are allocated */
      void allocBuffers(bool needHitIDs);
      void exchangeHowManyRaysEachDeviceHas();    
      template<typename T>
      void copyOwnShare(T *dst, const T *src, int count);
      void sendAndReceiveRays_crossNodes();
      void sendAndReceiveRays_intraNode();
      /*! exchange one kind of per-ray hit data (Hit, or HitIDs)
          between the stages; buffers [0] and [1] are used the same
          way as hitsOnly[0] and hitsOnly[1] */
      template<typename T>
      void exchangeHits_crossNodes(T *const buffers[2]);
      template<typename T>
      void exchangeHits_intraNode(T *const buffers[2]);
    
      void reduceHits_intraNode(bool needHitIDs);
      void reduceHits_crossNodes(bool needHitIDs);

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
