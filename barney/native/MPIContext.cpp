// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "barney/native/MPIContext.h"
#include "barney/native/FromEnv.h"
#include "barney/native/fb/DistFB.h"
#include "barney/native/render/RayQueue.h"
#include "barney/native/globalTrace/RQSMPI.h"
#include "barney/native/globalTrace/All2all.h"
#include "barney/native/globalTrace/TwoStage.h"
#include "barney/native/globalTrace/Galaxy.h"
#include "barney/native/render/World.h"

#if 0
# define LOG_API_ENTRY std::cout << OWL_TERMINAL_BLUE << "#bn: " << __FUNCTION__ << OWL_TERMINAL_DEFAULT << std::endl;
#else
# define LOG_API_ENTRY /**/
#endif

namespace BARNEY_NS {
  namespace native {
    
    size_t getHostNameHash();

    MPIContext::~MPIContext()
    {}
  
    WorkerTopo::SP
    MPIContext::makeTopo(const Comm &worldComm,
                         const Comm &workerComm,
                         const std::vector<int> &gpuIDs,
                         const std::vector<int> &dgIDs)
    {
      std::vector<WorkerTopo::Device> devices;
      for (int lID=0;lID<gpuIDs.size();lID++) {
        WorkerTopo::Device dev;
        dev.local = (int)devices.size();
        dev.worker = workerComm.rank;
        dev.worldRank = worldComm.rank;
        dev.dataRank = dgIDs[lID];
        dev.hostNameHash = getHostNameHash();
        dev.physicalDeviceHash = rtc::getPhysicalDeviceHash(gpuIDs[lID]);
        devices.push_back(dev);
      }
      int myCount = devices.size();
      int allCount = worldComm.allReduceAdd(myCount);
      
      std::vector<WorkerTopo::Device> allDevices(allCount);
      worldComm.allGather(allDevices.data(),
                          devices.data(),
                          myCount,
                          sizeof(WorkerTopo::Device));
      int myOfs = 0;
      for (myOfs=0;myOfs<allDevices.size();myOfs++)
        if (allDevices[myOfs].worldRank == worldComm.rank)
          break;
      
      return std::make_shared<WorkerTopo>(allDevices,myOfs,myCount);
    }

  
    inline bool isPassiveNode(const std::vector<int> &dgIDs)
    { return dgIDs.size() == 1 && dgIDs[0] == -1; }
  
    MPIContext::MPIContext(const Comm &worldComm,
                           const Comm &workerComm,
                           const std::vector<int> &gpuIDs,
                           const std::vector<int> &dgIDs)
      : Context(gpuIDs,dgIDs,
                makeTopo(worldComm,workerComm,gpuIDs,dgIDs)),
        world(worldComm),
        workers(workerComm)
    {
      bool dbg = FromEnv::logConfig;
      
      // do this before anything else gets to send any device data
      testDeviceMemoryMPI();
      
      /* which method to use for tracing rays across all GPUs: whichever
         one BARNEY_CONFIG explicitly asks for; else two-stage where
         that is supported (it is the fastest one if there is more than
         one GPU), and cycling everywhere else */
      const char *method = nullptr;
      if (FromEnv::enabled("two-stage") || FromEnv::enabled("two_stage")) {
        method = "two-stage";
        globalTraceImpl = new TwoStage(this);
      } else if (FromEnv::enabled("all2all")) {
        method = "all2all";
        globalTraceImpl = new MPIAll2all(this);
      } else if (FromEnv::enabled("cycling")) {
        method = "cycling";
        globalTraceImpl = new RQSMPI(this);
#if BARNEY_GALAXY
      } else {
        method = "galaxy";
        globalTraceImpl = new Galaxy(this);
#else
      } else if (world.size > 1 && TwoStage::supports(*topo,world.size)) {
        method = "two-stage (default)";
        globalTraceImpl = new TwoStage(this);
      } else {
        method = "cycling (default)";
        globalTraceImpl = new RQSMPI(this);
#endif
      }
      if (world.rank == 0)
        std::cout << "#bn.mpi: global trace method: " << method << std::endl;
    }
  
    void MPIContext::testDeviceMemoryMPI()
    {
      if (world.rank == 0)
        std::cout << "#bn.mpi: testing MPI transfer of device memory ... "
                  << "(if this is the last message you see, then your MPI "
                  << "cannot access this backend's device memory; "
                  << "e.g., cuda/optix backends require a CUDA-aware MPI)"
                  << std::endl;
      // make sure the message is out before any rank can crash
      world.barrier();

      // each device sends to the next device in the (global) list of
      // devices, and receives from the previous one. Devices are
      // sorted by rank, so every rank both sends to and receives from
      // another rank.
      const int numInts    = 256;
      const size_t numBytes = numInts*sizeof(int);
      const int numGlobal  = (int)topo->allDevices.size();
      const int numLocal   = (int)devices.size();
      auto patternOf = [](int globalRank, int i) -> int
      { return 0x1234567 ^ (globalRank*numInts+i); };

      std::vector<int *> sendBufs(numLocal), recvBufs(numLocal);
      std::vector<MPI_Request> requests(2*numLocal);
      std::vector<int> host(numInts);
      for (int i=0;i<numLocal;i++) {
        auto device = devices[i];
        SetActiveGPU forDuration(device);
        sendBufs[i] = (int *)device->rtc->allocMem(numBytes);
        recvBufs[i] = (int *)device->rtc->allocMem(numBytes);
        for (int j=0;j<numInts;j++)
          host[j] = patternOf(device->globalRank(),j);
        device->rtc->copy(sendBufs[i],host.data(),numBytes);
        // clear, so we can't mistake stale memory for received data
        device->rtc->memsetAsync(recvBufs[i],0,numBytes);
        device->rtc->sync();
      }

      // messages are tagged with the sender's local device index
      for (int i=0;i<numLocal;i++) {
        auto device = devices[i];
        SetActiveGPU forDuration(device);
        const int myID = device->globalRank();
        const auto &from = topo->allDevices[(myID+numGlobal-1)%numGlobal];
        const auto &to   = topo->allDevices[(myID+1)%numGlobal];
        world.recv(from.worldRank,from.local,
                   recvBufs[i],numInts,requests[2*i+0]);
        world.send(to.worldRank,device->localRank(),
                   sendBufs[i],numInts,requests[2*i+1]);
      }
      BN_MPI_CALL(Waitall((int)requests.size(),requests.data(),
                          MPI_STATUSES_IGNORE));

      int allGood = 1;
      for (int i=0;i<numLocal;i++) {
        auto device = devices[i];
        SetActiveGPU forDuration(device);
        const int fromID = (device->globalRank()+numGlobal-1)%numGlobal;
        device->rtc->copy(host.data(),recvBufs[i],numBytes);
        for (int j=0;j<numInts;j++)
          if (host[j] != patternOf(fromID,j)) allGood = 0;
        device->rtc->freeMem(sendBufs[i]);
        device->rtc->freeMem(recvBufs[i]);
      }

      // collective, so all ranks agree on the outcome (and nobody gets
      // past this point before everybody is done)
      if (!world.allReduceMin(allGood))
        throw std::runtime_error
          ("#bn.mpi: MPI transfer of device memory produced wrong data - "
           "is this MPI able to access this backend's device memory "
           "(e.g., CUDA-aware)?");
      if (world.rank == 0)
        std::cout << "#bn.mpi: testing MPI transfer of device memory ... ok"
                  << std::endl;
    }
  
    /*! create a frame buffer object suitable to this context */
    std::shared_ptr<FrameBuffer>
    MPIContext::createFrameBuffer()
    {
      return std::make_shared<DistFB>(this);
    }

    int MPIContext::maxAcrossAllRanks(int value)
    {
      return workers.allReduceMax(value);
    }

    uint32_t MPIContext::orAcrossAllRanks(uint32_t value)
    {
      return workers.allReduceOr(value);
    }

  
    void MPIContext::render(const std::vector<Renderer *> &renderers,
                            const std::vector<World *> &worlds,
                            Camera      *camera,
                            FrameBuffer *_fb)
    {
      DistFB *fb = (DistFB *)_fb;

      // iw - todo check perf impact of this; check if a allgather and
      // local reduce would be faster
      int lowest_accumID = workers.allReduceMin((int)fb->accumID);
      if (lowest_accumID == 0 && fb->accumID != 0) {
        fb->resetAccumulation();
      }

#if BARNEY_GALAXY
      // ------------------------------------------------------------------
      // galaxy: if any rank's world changed, have every rank tell
      // every other rank its (new) world bounds
      // ------------------------------------------------------------------
      {
        int anyDirtyHere = 0;
        for (auto world : worlds)
          if (world && world->galaxy_dirty) anyDirtyHere = 1;
        const int anyDirty = workers.allReduceMax(anyDirtyHere);
        if (anyDirty || (int)galaxyRankBounds.size() != workers.size) {
          box3f ourBounds;
          for (auto world : worlds)
            if (world) ourBounds.extend(world->bounds);
          galaxyRankBounds.resize(workers.size);
          workers.allGather(galaxyRankBounds.data(),&ourBounds,
                            1,sizeof(ourBounds));
          for (auto world : worlds)
            if (world) world->galaxy_dirty = false;
          if (FromEnv::logConfig)
            for (int r=0;r<workers.size;r++)
              std::cout << "#bn.galaxy(" << workers.rank << "): bounds of rank "
                        << r << " = " << galaxyRankBounds[r] << std::endl;
        }
      }
#endif
  
      renderTiles(renderers,worlds,camera,fb);
      finalizeTiles(fb);
      fb->finalizeFrame();
    }

    void MPIContext::barrier(bool warn) 
    {
      if (warn) PING;
      workers.barrier();
      if (warn) usleep(100);
    }
    
  }

  using namespace native;
  
  // BARNEY_API
  BNContext bnMPIContextCreate(MPI_Comm _comm,
                               int        numDataGroupsOnThisContext,
                               /*! tells which data rank / 'color' of data
                                 will be stored in each of the
                                 `numDataGroupsOnThisContext` data groups
                                 of this context. This array *must* have
                                 `numDataGroupsOnThisContext` entries */
                               const int *dataRanksOnThisContext,
                               /*! which gpu(s) to use for this
                                 process. GPUs will be assigned to data
                                 groups on a round-robin basis, so the i'th
                                 GPU listed here will get assigned to data
                                 group 'i%numDataGroupsOnThisContext' */
                               int numGPUs,
                               const int *gpuIDs)
  {
    assert(dataRanksOnThisContext);
    assert(gpuIDs);
    assert(numGPUs == numDataGroupsOnThisContext);
    FromEnv::init();
    for (int i=0;i<numGPUs;i++)
      assert(gpuIDs[i] >= 0);

    LOG_API_ENTRY;
    // iw - no need to check if MPI is already initialized, this only
    // gets called through anari MPI device, which already initilaized
    // MPI
    
    Comm world(_comm);
    if (world.size == 1) {
      std::cout << "#bn: MPIContextInit, but only one rank - using local context" << std::endl;
      // if (_gpuIDs == nullptr && numGPUs == 1) {
      //   static const int const_zero = 0;
      //   _gpuIDs = &const_zero;
      // }
      return bnContextCreate(numDataGroupsOnThisContext,
                             dataRanksOnThisContext,
                             numGPUs,
                             gpuIDs);
    }

    // ------------------------------------------------------------------
    // create vector of data groups; if actually specified by user we
    // use those; otherwise we use IDs
    // [0,1,...numModelSlotsOnThisHost)
    // ------------------------------------------------------------------
    int numPhysicalGPUs = rtc::physicalDeviceCount();
    if (numPhysicalGPUs == 0)
      throw std::runtime_error
        ("no phyical devices for this type of rtc backend");
    assert(numPhysicalGPUs > 0);
    
    std::vector<int> _gpuIDs;
    std::vector<int> _dgIDs;
    for (int i=0;i<numGPUs;i++)
      _gpuIDs.push_back(gpuIDs[i]);
    for (int i=0;i<numGPUs;i++)
      _dgIDs.push_back(dataRanksOnThisContext[i]);

    Comm workers
      = world.split(!isPassiveNode(_dgIDs));
    return (BNContext)new MPIContext(world,workers,_gpuIDs,_dgIDs);
  }

}
