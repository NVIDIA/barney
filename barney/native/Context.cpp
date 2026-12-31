// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/Context.h"
#include "native/DeviceGroup.h"
#include "native/fb/FrameBuffer.h"
#include "native/fb/TiledFB.h"
// #include "native/GlobalModel.h"
#include "native/render/RayQueue.h"
#include "native/render/Sampler.h"
#include "native/render/SamplerRegistry.h"
#include "native/render/MaterialRegistry.h"
#include "native/Camera.h"
#include "native/render/Renderer.h"
#include "native/FromEnv.h"
#include "native/volume/Volume.h"
#include "native/geometry/Geometry.h"
#include "native/Group.h"
#include "native/render/World.h"

namespace BARNEY_NS {
  namespace native {
    
    Context::Context(const std::vector<int> &gpuIDs,
                     const std::vector<int> &dataGroupIDs,
                     WorkerTopo::SP topo)
      : topo(topo)
    {
      // assert(!localDataGroups.empty());
      assert(gpuIDs.size() == dataGroupIDs.size());
      assert(!gpuIDs.empty());
      // for (auto &ldg : localDataGroups) {
      //   assert(!ldg.gpuIDs.empty());
      //   for (auto gpu : ldg.gpuIDs)
      //     assert(gpu >= 0);
      // }
      
      // assert(!localDataGroups.empty());
      // for (int i=0;i<(int)localDataGroups.size();i++) {
      //   assert(localDataGroups[i].dataRank >= 0 ||
      //          i == 0 && localDataGroups[i].dataRank == -1);
      //   assert(!localDataGroups[i].gpuIDs.empty());
      // }
    
      // if (!isActiveWorker)  {
      //   // not an active worker: no device groups etc, just create a
      //   // single default device
      //   throw std::runtime_error
      //     ("inactive workers not implemented right now");
      //   return;
      // }

      // { // try to enable peer access across all GPUs across all of
      //   // this context's data groups
      //   havePeerAccess = true;
      //   // std::vector<int> allGPUs;
      //   // for (auto &dg : localDataGroups)
      //   //   for (auto gpu : dg.gpuIDs)
      //   //     allGPUs.push_back(gpu);
      //   havePeerAccess
      //     = havePeerAccess && rtc::enablePeerAccess(gpuIDs);//allGPUs);
      // }
      havePeerAccess = rtc::enablePeerAccess(gpuIDs);//allGPUs);
      
      std::vector<Device *> allLocalDevices;
      int numDevices = gpuIDs.size();//numLDGs = (int)localDataGroups.size();
      // for (int i=0;i<numLDGs;i++)
      //   perLDG.push_back(new LDGContext);

      for (int localDevIdx=0;localDevIdx<numDevices;localDevIdx++) {
      // for (int ldgIdx=0;ldgIdx<numLDGs;ldgIdx++) {
      //   auto &ldgSpec = localDataGroups[ldgIdx];
      //   auto &dg = *perLDG[ldgIdx];
        // dg.context = this;
        // dg.deviceIdx = ldgIdx;
        // dg.modelRankInThisSlot = ldgSpec.dataRank;

        // std::vector<Device *> devicesForThisLDG;
        // for (auto gpuID : ldgSpec.gpuIDs) {
        int gpuID = gpuIDs[localDevIdx];
        int dgID = dataGroupIDs[localDevIdx];
        rtc::Device *rtc = new rtc::Device(gpuID);
#if BARNEY_RTC_CUDA
        rtc->useWideBVH = !FromEnv::explicitlyDisabled("wideBVH");
#endif
        // int localDeviceRank = (int)allLocalDevices.size();
        Device *device 
          = new Device(rtc,topo.get(),this,localDevIdx);//localDeviceRank);
        device->dataRankInThisDevice = dgID;
          
        // devicesForThisLDG.push_back(device);
        allLocalDevices.push_back(device);
        // }
        // dg.devices
        //   = std::make_shared<DevGroup>(devicesForThisLDG,
        //                                (int)allLocalDevices.size());
      }
      devices = allLocalDevices;
      // devices = std::make_shared<DevGroup>
      //   (allLocalDevices,(int)allLocalDevices.size());
      if (!havePeerAccess) {
        std::cout << "don't have peer access between GPUs ... this is going to get interesting" << std::endl;
        deviceWeNeedToCopyToForFBMap = allLocalDevices[0];
      }
    
      // for (auto &dg : perLDG) {
      //   dg->materialRegistry
      //     = std::make_shared<MaterialRegistry>(dg->devices);
      //   dg->samplerRegistry
      //     = std::make_shared<SamplerRegistry>(dg->devices);
      // }
    }
  
    Context::~Context()
    {
      hostOwnedHandles.clear();

      delete globalTraceImpl;
      globalTraceImpl = 0;

      // for (auto dg : perLDG) delete dg;
      // perLDG.clear();
      
      for (auto &device : devices) {
        delete device;
        device = 0;
      }
    }

     int Context::myRank()
     { return 0; }
    
     int Context::mySize()
     { return 1; }

    void Context::finalizeTiles(FrameBuffer *fb)
    {
      fb->finalizeTiles();
    }

    void Context::renderTiles(const std::vector<Renderer*> &renderers,
                              const std::vector<World *> &worlds,
                              Camera      *camera,
                              FrameBuffer *fb)
    {
      auto _context = this;
      // if (!isActiveWorker)
      //   return;

      for (auto device : devices)
        device->syncPipelineAndSBT();

      activeCutPlane = renderers[0]->cutPlane;

      allocRayQueues(renderers,fb);

      uint32_t hitFeatures = 0;
      for (auto world : worlds)
        if (world)
          hitFeatures |= world->getHitFeatures();
      globalTraceImpl->setHitFeatures(orAcrossAllRanks(hitFeatures));

      /* shading only ever adds to the accum buffer */
      if (fb->accumID == 0)
        fb->clearAccumTiles();

      /* whether any rays that write aux channels need to know what they
         hit. for motion vectors that's only required for looking up how
         the instance moved, so not if none does */
      bool instancesAreMoving = false;
      for (auto world : worlds)
        if (world && world->getDD().motionDeltas)
          instancesAreMoving = true;
      const bool auxNeedsHitIDs
        = fb->needHitIDs()
        || (fb->needMotion()
            && camera->getDD().haveMotionMatrices
            && instancesAreMoving);
      
      std::vector<size_t> numGenerated(devices.size());
      for (auto device : devices) {
        device->rayQueue->numActive  = 0;
        device->rayQueue->sumWeights = 0;
      }
      
      for (int waveID=0;true;waveID++) {
        if (FromEnv::logQueues) 
          std::cout << "-------------------- new wave " << waveID
                    << " ----------------------" << std::endl;
        const bool haveAuxRays
          = generateRays(camera,renderers,fb,numGenerated);

        // ------------------------------------------------------------------
        // have all ranks agree on whether anybody still has any rays,
        // and whether anybody needs hit IDs for those. there's always
        // enough space for at least one primary ray once a queue is
        // empty, so if there are no active rays there are also none
        // that still need to be generated.
        // ------------------------------------------------------------------
        enum { ALL_DONE=0, HAVE_RAYS, HAVE_RAYS_THAT_NEED_HIT_IDS };
        int status = ALL_DONE;
        for (auto device : devices)
          if (device->rayQueue->numActive > 0)
            status = HAVE_RAYS;
        if (haveAuxRays && auxNeedsHitIDs)
          status = HAVE_RAYS_THAT_NEED_HIT_IDS;
        status = maxAcrossAllRanks(status);
        if (status == ALL_DONE)
          break;

        const uint32_t rngSeed = fb->accumID*16+waveID;
        traceRaysGlobally(worlds,rngSeed,
                          status == HAVE_RAYS_THAT_NEED_HIT_IDS);
        shadeRaysLocally(renderers,worlds,camera,fb);
      }
      fb->accumID += renderers[0]->pathsPerPixel;
    }

    
    /*! trace all rays currently in a ray queue, including forwarding
      if and where applicable, untile every ray in the ray queue as
      found its intersection */
    void Context::traceRaysGlobally(const std::vector<World *> &worlds,
                                    uint32_t rngSeed,
                                    bool needHitIDs)
    {
      // if (myRank() == 0) printf("globaltrace....\n");
      if (FromEnv::logQueues) 
        printf("(mr%i) traceRaysGlobally\n",myRank());
      globalTraceImpl->traceRays(worlds,rngSeed,needHitIDs);
    }

    void GlobalTraceImpl::setHitFeatures(uint32_t features)
    {
      if (features == hitFeatures) return;
      if (FromEnv::logQueues)
        printf("#bn(%i): ## hits now have features 0x%x, %i bytes each\n",
               context->myRank(),features,Hits::strideOf(features));
      for (auto device : context->devices)
        device->sync();
      freeBuffers();
      hitFeatures = features;
    }

    Hits GlobalTraceImpl::allocHits(Device *device, size_t count) const
    {
      Hits hits;
      hits.features = hitFeatures;
      hits.stride   = Hits::strideOf(hitFeatures);
      hits.data     = (uint8_t *)device->rtc->allocMem(count*hits.stride);
      return hits;
    }

    void GlobalTraceImpl::freeHits(Device *device, Hits &hits)
    {
      if (hits.data) device->rtc->freeMem(hits.data);
      hits = {};
    }

    std::shared_ptr<World> Context::createModel(int slot)
    {
      return std::make_shared<World>(devices[slot]);
    }
  
    std::shared_ptr<Renderer> Context::createRenderer(int slot)
    {
      return std::make_shared<Renderer>(devices[slot]);
    }

    void Context::allocRayQueues(const std::vector<Renderer *> &renderers,
                                 FrameBuffer *fb)
    {
      const int maxSize = BARNEY_MAX_RAY_QUEUE_SIZE / topo->islandSize();
      const int weightOfPrimaryRay
        = RayQueue::weightOfStraightRay(maxTransparencySteps);
      if (maxSize < weightOfPrimaryRay)
        throw std::runtime_error
          ("BARNEY_MAX_RAY_QUEUE_SIZE ("
           +std::to_string(BARNEY_MAX_RAY_QUEUE_SIZE)
           +") is too small for "+std::to_string(topo->islandSize())
           +" devices per island; need at least "
           +std::to_string(weightOfPrimaryRay)+" per device");

      /* with this size all of a frame's primary rays fit into the first
         wave, so anything larger would never get used */
      int requiredSize = weightOfPrimaryRay;
      for (auto device : devices) {
        const size_t primaryRays
          = size_t(fb->getFor(device)->numActiveTilesThisGPU)
          * pixelsPerTile
          * renderers[0]->pathsPerPixel;
        requiredSize
          = (int)std::max((size_t)requiredSize,
                          std::min(primaryRays*weightOfPrimaryRay,
                                   (size_t)maxSize));
      }
      /* devices receive each other's rays, so all queues must have the
         same size */
      requiredSize = maxAcrossAllRanks(requiredSize);
      const int currentSize = devices[0]->rayQueue->size;
      if (requiredSize <= currentSize)
        return;

      /* leave some room, to not do this in every frame while a user
         makes a window larger */
      const int newSize
        = (int)std::min((size_t)maxSize,
                        std::max((size_t)requiredSize,
                                 size_t(currentSize)*3/2));
      if (FromEnv::logQueues)
        printf("#bn(%i): ## ray queue: growing from %i to %i rays (max %i)\n",
               myRank(),currentSize,newSize,maxSize);
      for (auto device : devices)
        device->sync();
      globalTraceImpl->freeBuffers();
      for (auto device : devices)
        device->rayQueue->alloc(newSize);
    }

    // int Context::contextSize() const
    // {
    //   return (int)devices->size();
    // }
  
    // LDGContext *Context::getLDG(int localDataGroupIndex)
    // {
    //   assert(localDataGroupIndex >= 0);
    //   assert(localDataGroupIndex < perLDG.size());
    //   return perLDG[localDataGroupIndex];
    // }

    bool Context::logging() 
    {
#ifdef NDEBUG
      return false;
#else
      return true;
#endif
    }


    void Context::releaseHostReference(Object *object)
    {
      assert(object);
      std::lock_guard<std::mutex> lock(mutex);
      auto it = hostOwnedHandles.find(object);
      if (it == hostOwnedHandles.end())
        throw std::runtime_error
          ("trying to bnRelease() a handle that either does not "
           "exist, or that the app (no lnoger) has any valid references on");
      
      hostOwnedHandles.erase(it);
    }
  
    // /*! helper function to print a warning when app tries to create anari
    //   object of certain kind and type that barney does not support */
    // void Context::warn_unsupported_object(const std::string &kind,
    //                                       const std::string &type)
    // {
    //   static std::set<std::string> alreadyWarned;
    //   if (alreadyWarned.find(kind+"::"+type) != alreadyWarned.end())
    //     return;
    //   std::cout << OWL_TERMINAL_RED
    //             << "#bn: asked to create object of unknown/unsupported "
    //             <<  kind << " of type '" << type << "'"
    //             << " that I know nothing about"
    //             << OWL_TERMINAL_DEFAULT << std::endl;
    //   alreadyWarned.insert(kind+"::"+type);
    // }

    std::shared_ptr<Camera>
    Context::createCamera(const std::string &type)
    {
      return Camera::create(devices[0],type);
    }
  
    std::shared_ptr<Volume>
    Context::createVolume(const std::shared_ptr<SpatialField> &sf)
    {
      // sf->as<SpatialField>()
      if (!sf) return {};
      return Volume::create(sf);
    }

    std::shared_ptr<TextureData> 
    Context::createTextureData(int slot,
                               BNDataType texelFormat,
                               vec3i dims,
                               const void *texels)
    {
      return std::make_shared<TextureData>(devices[slot],
                                           // this,
                                           // getDevices(slot),
                                           texelFormat,
                                           dims,texels);
    }

    std::shared_ptr<Texture>
    Context::createTexture(const std::shared_ptr<TextureData> &td,
                           BNTextureFilterMode  filterMode,
                           BNTextureAddressMode addressModes[],
                           BNTextureColorSpace  colorSpace)
    {
      return std::make_shared<Texture>(td->as<TextureData>(),
                                       filterMode,addressModes,colorSpace);
    }
  
    
    std::shared_ptr<SpatialField>
    Context::createSpatialField(int slot, const std::string &type)
    {
      return SpatialField::create(devices[slot],type);
    }
    
    std::shared_ptr<Geometry>
    Context::createGeometry(int slot, const std::string &type) 
    {
      return Geometry::create(devices[slot],type);
    }
    
    std::shared_ptr<HostMaterial>
    Context::createMaterial(int slot, const std::string &type) 
    {
      return HostMaterial::create(devices[slot],
                                  // getLDG(slot),
                                  type);
    }

    std::shared_ptr<Sampler>
    Context::createSampler(int slot, const std::string &type) 
    {
      return Sampler::create(devices[slot],//getLDG(slot),
                             type);
    }

    std::shared_ptr<Light>
    Context::createLight(int slot, const std::string &type) 
    {
      return Light::create(devices[slot],type);
    }

    std::shared_ptr<Group>
    Context::createGroup(int slot,
                         Geometry **_geoms, int numGeoms,
                         Volume **_volumes, int numVolumes) 
    {
      std::vector<Geometry::SP> geoms;
      std::vector<Volume::SP> volumes;
      for (int i=0;i<numGeoms;i++) {
        auto g = _geoms[i];
        if (g) geoms.push_back(g->as<Geometry>());
      }
      for (int i=0;i<numVolumes;i++) {
        auto g = _volumes[i];
        if (g) volumes.push_back(g->as<Volume>());
      }
      return std::make_shared<Group>(devices[slot],
                                     // this,
                                     // getDevices(slot),
                                     geoms,volumes);
    }

    std::shared_ptr<Data>
    Context::createData(int slot,
                        BNDataType dataType)
    {
      return BaseData::create(devices[slot],dataType);
    }
    
    // DevGroup::SP Context::getDevices(int slot)
    // {
    //   if (slot < 0)
    //     return this->devices;
    //   else 
    //     return getLDG(slot)->devices;
    // }

    void *Context::initReference(Object *object)
    {
      if (!object) return 0;
      std::lock_guard<std::mutex> lock(mutex);
      hostOwnedHandles[object] = object->shared_from_this();
      return object;
    }
    
  }
} // ::BARNEY_NS

