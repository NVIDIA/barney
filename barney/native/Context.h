// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/Object.h"
#include <set>
#include <mutex>
#include "native/WorkerTopo.h"
#include "native/DeviceGroup.h"
#include "native/render/Hits.h"

#define BN_TRACK_LEAKS(a) /* nothing */

namespace BARNEY_NS {
  namespace native {
  
    struct Geometry;
    struct SpatialField;
    struct Volume;
    struct Group;
    struct FrameBuffer;
    // struct GlobalModel;
    struct Camera;
    struct Renderer;
    struct Geometry;
    struct TextureData;
    struct Texture;
    struct Sampler;
    struct Light;
  
    struct HostMaterial;
    struct SamplerRegistry;
    struct MaterialRegistry;
    struct DeviceMaterial;    

    // /*! each context can store one or more 'data groups' of data. For
    //     data-parallel rendering each data group refers to one of the N
    //     paritions of the data, and each such partition is referenced
    //     by its 'data rank' in the same way an MPI process (ie dataRank
    //     is always 0<=dataRank<Npartitions), and any group of GPUs that
    //     have one instance/copy of each data group is guaranteed to
    //     'see' all the data there is. It is possible for different
    //     ranks (or even the same process) to have multiple data groups
    //     with the same data rank; this is perfectly valid, but it is
    //     the app's job to ensure that different data groups with same
    //     data rank contain essentially the same data ('essential' here
    //     meaning that any ray traced through that would essentially
    //     'see' the same data - it may have different memory addresses
    //     or different API handles, groups may contain their obejcts in
    //     different order, etc, but the actual geometries and volumes in
    //     those data groups with same dataRank would have to be
    //     interchangeable). For non-parallel rendering we simply have
    //     numParittions=1 and dataRank==0 in all data groups (and in all
    //     processes).  */
    // struct DataGroupDescriptor {
    //   /* the data rank stored in this local data group */
    //   int dataRank;
    //   /*! the GPU(s) to use for this data group */
    //   std::vector<int> gpuIDs;
    // };

    // /*! a 'local data group context' - all the devices that store a
    //     copy of this data group, and all the 'global' data structures
    //     that this data group needs */
    // struct DeviceContext {
    //   Context *context;
    //   int deviceIdx;
    //   int modelRankInThisSlot;
    //   Device::SP device;
    //   // DevGroup::SP         devices;
    //   std::shared_ptr<HostMaterial>     defaultMaterial = 0;
    //   std::shared_ptr<SamplerRegistry>  samplerRegistry = 0;
    //   std::shared_ptr<MaterialRegistry> materialRegistry = 0;
    // };

    struct Ray;
    struct HitIDs;
    struct GlobalTraceImpl;

    struct Context
    {
      Context(//const std::vector<DataGroupDescriptor> &dataGroupsOnThisContext,
              const std::vector<int> &gpuIDs,
              const std::vector<int> &dataGroups,
              WorkerTopo::SP topo);
      virtual ~Context();

      // ------------------------------------------------------------------
      // multi-node interface
      // ------------------------------------------------------------------
      virtual int myRank();
      virtual int mySize();
      
      WorkerTopo::SP const topo;

      virtual std::shared_ptr<FrameBuffer>
      createFrameBuffer() = 0;
      
      /*! creates a new model (ie, world of instances) on the given
          slot's device */
      std::shared_ptr<World>
      createModel(int slot);
    
      std::shared_ptr<Renderer>
      createRenderer(int slot);

      std::shared_ptr<Volume>
      createVolume(const std::shared_ptr<SpatialField> &sf);

      std::shared_ptr<TextureData> 
      createTextureData(int slot,
                        BNDataType texelFormat,
                        vec3i dims,
                        const void *texels);
    
      std::shared_ptr<SpatialField>
      createSpatialField(int slot, const std::string &type);
    
      std::shared_ptr<Geometry>
      createGeometry(int slot, const std::string &type);
    
      std::shared_ptr<HostMaterial>
      createMaterial(int slot, const std::string &type);

      std::shared_ptr<Sampler>
      createSampler(int slot, const std::string &type);

      std::shared_ptr<Light>
      createLight(int slot, const std::string &type);

      std::shared_ptr<Group>
      createGroup(int slot,
                  Geometry **geoms, int numGeoms,
                  Volume **volumes, int numVolumes);

      std::shared_ptr<Data>
      createData(int slot,
                 BNDataType dataType);
    
      std::shared_ptr<Camera>
      createCamera(const std::string &type);

      std::shared_ptr<Texture>
      createTexture(const std::shared_ptr<TextureData> &td,
                    BNTextureFilterMode  filterMode,
                    BNTextureAddressMode addressModes[],
                    BNTextureColorSpace  colorSpace);
 
    
      static bool logging();
    
      /*! pretty-printer for printf-debugging */
      virtual std::string toString() const 
      { return "<Context(abstract)>"; }

      World *getWorld(int slot);
    
      /* goes across all devices, syncs that device, and checks for
         errors - careful, this will be very slow, shoudl only be used
         for debugging multi-gpu race conditions and such */
      void syncCheckAll(const char *where="");
    
      // for debugging ...
      virtual void barrier(bool warn=true) {}
    
      /*! have every device add as many of its remaining primary rays
          to its emit queue as it can without risking any overflows.
          numGenerated tracks (per local device) how many primary rays
          have already been generated for this frame. Returns whether
          any of the newly generated rays write aux channels */
      bool generateRays(Camera *camera,
                        const std::vector<Renderer *> &renderers,
                        FrameBuffer *fb,
                        std::vector<size_t> &numGenerated);
    
      /*! what one (local) device is supposed to trace */
      struct RaysToTrace {
        Ray    *rays;
        Hits    hits;
        /*! null if hit IDs aren't required */
        HitIDs *hitIDs;
        int     numRays;
      };
      
      /*! have each *local* GPU trace the given rays (one entry per
          local device). if initHits is true every ray starts with no
          hit; otherwise trace continues from the given hits (and only
          replaces them with closer ones) */
      void traceRaysLocally(const std::vector<World *> &worlds,
                            const std::vector<RaysToTrace> &raysToTrace,
                            uint32_t rngSeed,
                            bool initHits);
    
      /*! trace all rays currently in the emit queues, including
        forwarding if and where applicable, until every ray has found
        its intersection */
      void traceRaysGlobally(const std::vector<World *> &worlds,
                             uint32_t rngSeed,
                             bool needHitIDs);

      void shadeRaysLocally(const std::vector<Renderer *> &renderers,
                            const std::vector<World *> &worlds,
                            Camera      *camera,
                            FrameBuffer *fb);
      void finalizeTiles(FrameBuffer *fb);
    
      void renderTiles(const std::vector<Renderer *> &renderers,
                       const std::vector<World *> &worlds,
                       Camera      *camera,
                       FrameBuffer *fb);
    
      virtual void render(const std::vector<Renderer *> &renderers,
                          const std::vector<World *> &worlds,
                          Camera      *camera,
                          FrameBuffer *fb) = 0;

      /*! make sure that every device's ray queue is large enough for
          the given frame; or, if that is less, this device's share of
          BARNEY_MAX_RAY_QUEUE_SIZE. Queues only ever grow. */
      void allocRayQueues(const std::vector<Renderer *> &renderers,
                          FrameBuffer *fb);

      /*! max of given value across all (worker) ranks */
      virtual int maxAcrossAllRanks(int value) = 0;

      /*! bitwise 'or' of given value across all (worker) ranks */
      virtual uint32_t orAcrossAllRanks(uint32_t value) = 0;

      /*! helper function to print a warning when app tries to create an
        object of certain kind and type that barney does not
        support */
      // void warn_unsupported_object(const std::string &kind,
      //                              const std::string &type);
      // DevGroup::SP getDevices(int slot);

      // int contextSize() const;

      // const bool isActiveWorker;

      /*! whether we have successfully enabled peer access across all
        GPUs (eg, to allow tiledFB to write to gpu 0 linear fb */
      bool havePeerAccess = false;
    
      // LDGContext *getLDG(int localDataGroupIndex);
      // std::vector<LDGContext *> perLDG;
      // DevGroup::SP devices;

      /*! the _local_ devices */
      std::vector<Device *> devices;
      
      /*! 'usually' we can rely on all GPUs having peer-(write-)access
        to the memory location that the app wants to have the frame
        buffer read into; but for some hardware configs there is no
        peer access, and non-primary GPUs have to first copy to that
        primary gpu. If this variabel is null, we assume that every
        gpu can just write; if not, we'll have to first create staging
        copies on that device */
      Device *deviceWeNeedToCopyToForFBMap = nullptr;
      // int const globalIndex;
      GlobalTraceImpl *globalTraceImpl = 0;

      /*! cut plane active during the current renderTiles() call;
        populated from Renderer::cutPlane and read by traceRaysLocally */
      vec4f activeCutPlane{0.f, 0.f, 0.f, -1e30f};

      // ------------------------------------------------------------------
      // object reference handling
      // ------------------------------------------------------------------

      /*! create and store the intiail host reference to this
          object. For each object we return to the app we store one
          reference, which the app can release if it no longer needs
          it. The app is allowed to have exactly one reference */
      void *initReference(Object *sp);
      template<typename T> void *initReference(std::shared_ptr<T> p)
      { return initReference(p.get()); }
    
      /*! release the *HOST*'s reference to this object. internal
          objects might still have internal references */
      void releaseHostReference(Object *object);
    
      std::mutex mutex;
      std::map<Object *,Object::SP> hostOwnedHandles;
    };

    /*! traces all rays in all devices' emit queues against the data on
        all devices of the respective island. After that every device's
        RayQueue::traced has to point to those rays and their (closest)
        hits - and, if requested, hit IDs - and the emit queue has to be
        available for shade to write new rays to.

        With MPI needHitIDs has to be the same on all ranks. */
    struct GlobalTraceImpl {
      GlobalTraceImpl(Context *context)
        : context(context)
      {}
      virtual ~GlobalTraceImpl() = default;

      virtual void traceRays(const std::vector<World *> &worlds,
                             uint32_t rngSeed,
                             bool needHitIDs) = 0;
      /*! free all buffers whose size depends on that of the ray queues;
          called before those get resized */
      virtual void freeBuffers() = 0;

      /*! set which HitFeatures hits need to have; that has to be the
          same on all ranks. All arrays of hits use that layout, so if
          it changes this frees all buffers. */
      void setHitFeatures(uint32_t features);

      /*! allocate an array of hits with the current features */
      Hits allocHits(Device *device, size_t count) const;
      static void freeHits(Device *device, Hits &hits);
    
      Context *const context;
      uint32_t hitFeatures = 0;
    };

  
  
    // ==================================================================
    // INLINE IMPLEMENTATION SECTION
    // ==================================================================


    /* goes across all devices, syncs that device, and checks for
       errors - careful, this will be very slow, shoudl only be used
       for debugging multi-gpu race conditions and such */
    inline void Context::syncCheckAll(const char *where)
    {
      for (auto device : devices)
        device->sync();
    }

  }
}

