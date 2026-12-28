// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "barney/native/Context.h"
#include "barney/native/common/MPIWrappers.h"

namespace BARNEY_NS {
  namespace native {
    
    struct FrameBuffer;
    
    /*! barney context for collaborative MPI-parallel rendering */
    struct MPIContext : public Context
    {
      MPIContext(const Comm &worldComm,
                 const Comm &workersComm,
                 const std::vector<int> &gpuIDs,
                 const std::vector<int> &dataGroups);
      virtual ~MPIContext();
    
      static WorkerTopo::SP
      makeTopo(const Comm &worldComm,
               const Comm &workersComm,
               const std::vector<int> &gpuIDs,
               const std::vector<int> &dataGroups);
    
      /*! create a frame buffer object suitable to this context */
      std::shared_ptr<FrameBuffer>
      createFrameBuffer() override;

      void render(const std::vector<Renderer *> &renderers,
                  const std::vector<World *> &worlds,
                  Camera      *camera,
                  FrameBuffer *fb) override;

      /*! gives, for a given worker rank, the rank that this same rank
        has in the parent 'world' communicator */
      // std::vector<int> worldRankOfWorker;
      // std::vector<int> workerRankOfWorldRank;

      // for debugging ...
      void barrier(bool warn=true) override;

      /*! returns how many rays are active in all ray queues, across all
        devices and, where applicable, across all ranks */
      int numRaysActiveGlobally() override;

      /*! max of given value across all (worker) ranks */
      int maxAcrossAllRanks(int value) override;

      int myRank() override { return world.rank; }
      int mySize() override { return world.size; }
    
      /*! start-up 'handshake' that sends a tiny bit of device memory
        between all ranks, to make sure that the MPI we are running
        with can actually do that (eg, for the cuda/optix backends,
        that it is cuda-aware). 'Device' memory here means whatever
        rtc::Device::allocMem() returns for the given backend. If MPI
        cannot handle that kind of memory it will typically crash
        right in the send/recv, so this prints a message _before_
        doing so. Collective across all ranks in 'world'; throws (on
        all ranks) if data did not arrive correctly. */
      void testDeviceMemoryMPI();

      int gpusPerWorker;

      int numWorkers() const { return workers.size; }

#if BARNEY_GALAXY
      /*! world bounds of every worker rank (indexed by rank in
          'workers'), for the 'galaxy' global trace; re-exchanged in
          render() whenever any rank's world changed */
      std::vector<box3f> galaxyRankBounds;
#endif
    
      Comm world;
      Comm workers;
      // int numWorkers;
    };

  }
}
