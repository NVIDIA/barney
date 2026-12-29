// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "barney/native/fb/DistFB.h"
#include "barney/native/MPIContext.h"
#include "barney/native/common/math.h"

namespace BARNEY_NS {
  namespace native {

    inline __rtc_device float from_8bit(uint8_t v) {
      return float(v) * (1.f/255.f);
    }
  
    inline __rtc_device vec4f from_8bit(uint32_t v) {
      return vec4f(from_8bit(uint8_t((v >> 0)&0xff)),
                   from_8bit(uint8_t((v >> 8)&0xff)),
                   from_8bit(uint8_t((v >> 16)&0xff)),
                   from_8bit(uint8_t((v >> 24)&0xff)));
    }
  
    __rtc_global
    void UnpackTiles(const rtc::ComputeInterface &ci,
                     vec2i                 numPixels,
                     void                 *out_rgba,
                     BNDataType            colorChannelFormat,
                     vec3f                *out_normal,
                     CompressedColorTile  *in_color,
                     CompressedNormalTile *in_normal,
                     TileDesc             *descs)
    {
#if RTC_DEVICE_CODE
      int tileIdx = ci.getBlockIdx().x;
      
      const CompressedColorTile  &colorTile  = in_color[tileIdx];
      const CompressedNormalTile &normalTile = in_normal[tileIdx];
      const TileDesc        desc = descs[tileIdx];
      
      int subIdx = ci.getThreadIdx().x;
      int iix = subIdx % tileSize;
      int iiy = subIdx / tileSize;
      int ix = desc.lower.x + iix;
      int iy = desc.lower.y + iiy;
      if (ix >= numPixels.x) return;
      if (iy >= numPixels.y) return;
      int idx = ix + numPixels.x*iy;
    
      uint32_t rgba8 = colorTile.rgba[subIdx];
      vec4f rgba = from_8bit(rgba8);
      float scale = float(colorTile.scale[subIdx]);
      rgba.x *= scale;
      rgba.y *= scale;
      rgba.z *= scale;

      if (colorChannelFormat == BN_FLOAT4) 
        ((vec4f*)out_rgba)[idx] = rgba;
      else if (colorChannelFormat == BN_UFIXED8_RGBA) 
        ((uint32_t*)out_rgba)[idx] = make_rgba(rgba);
      else if (colorChannelFormat == BN_UFIXED8_RGBA_SRGB) 
        ((uint32_t*)out_rgba)[idx] = make_rgba(linear_to_srgb(rgba));
      else
        // unsupported type!?
        ;

      // and write normal, too, if so required
      if (out_normal && in_normal) {
        vec3f normal = normalTile.normal[subIdx].get3f();
        out_normal[idx] = normal;
      }
#endif
    }
  
    __rtc_global
    void CompressTiles(const rtc::ComputeInterface &ci,
                       CompressedColorTile  *out_color,
                       CompressedNormalTile *out_normal,
                       AccumTile            *localTiles,
                       float                 accumScale)
    {
#if RTC_DEVICE_CODE
      int pixelID = ci.getThreadIdx().x;
      int tileID  = ci.getBlockIdx().x;

      vec4f color = vec4f(localTiles[tileID].accum[pixelID]);
#if DO_AUX_CHANNELS_ONLY_ON_FIRST_FRAME
      // if we only do alpha on frist frame this value is NOT
      // accumulated, so only scale rgb values
      (vec3f&)color *= accumScale;
#else
      color *= accumScale;
#endif
      vec4f org = color;
      float scale = reduce_max((const vec3f&)color);
      (vec3f&)color *= 1.f/scale;
      out_color[tileID].scale[pixelID] = scale;
      out_color[tileID].rgba[pixelID]  = make_rgba(color);
      if (out_normal) {
        out_normal[tileID].normal[pixelID]
          .set(localTiles[tileID].normal[pixelID]);
      }
#endif
    }


    /*! gather one kind of per-tile data from all GPUs on all ranks into
        the given array on the owner; getLocalTiles(device) returns the
        given (local) device's tiles.

        The owner copies its own GPUs' tiles directly instead of sending
        them to itself through MPI: open mpi moves device memory that a
        rank sends to itself through host memory, at around 1GB/s */
    template<typename T, typename GetLocalTiles>
    void DistFB::gatherTilesOnOwner(T *tilesOnOwner,
                                    const GetLocalTiles &getLocalTiles)
    {
      auto &world = context->world;
      std::vector<MPI_Request> requests;
      // ------------------------------------------------------------------
      // owner: receive the tiles of all other ranks' gpus
      // ------------------------------------------------------------------
      if (isOwner)
        for (int ggID = 0; ggID < ownerGather.numGPUs; ggID++) {
          auto thisDev = &context->topo->allDevices[ggID];
          if (thisDev->worldRank == world.rank) continue;
          MPI_Request req;
          world.recv(thisDev->worldRank,thisDev->local,
                     tilesOnOwner+ownerGather.firstTileOnGPU[ggID],
                     ownerGather.numTilesOnGPU[ggID],
                     req);
          requests.push_back(req);
        }

      // ------------------------------------------------------------------
      // all others: send our tiles to the owner
      // ------------------------------------------------------------------
      if (!isOwner)
        for (auto device : context->devices) {
          SetActiveGPU forDuration(device);
          // whatever kernel writes those tiles may still be running
          device->sync();
          MPI_Request req;
          world.send(owningRank,device->deviceIdx,
                     getLocalTiles(device),
                     getFor(device)->numActiveTilesThisGPU,
                     req);
          requests.push_back(req);
        }

      // ------------------------------------------------------------------
      // owner: copy our own gpus' tiles
      // ------------------------------------------------------------------
      if (isOwner) {
        for (int ggID = 0; ggID < ownerGather.numGPUs; ggID++) {
          auto thisDev = &context->topo->allDevices[ggID];
          if (thisDev->worldRank != world.rank) continue;
          Device *device = context->devices[thisDev->local];
          SetActiveGPU forDuration(device);
          size_t numBytes = ownerGather.numTilesOnGPU[ggID]*sizeof(T);
          if (numBytes)
            device->rtc->copyAsync(tilesOnOwner+ownerGather.firstTileOnGPU[ggID],
                                   getLocalTiles(device),
                                   numBytes);
        }
        for (auto device : context->devices)
          device->sync();
      }

      for (auto &req : requests)
        world.wait(req);
    }

    void DistFB::gatherMotionChannel()
    {
      gatherTilesOnOwner
        (gatheredTilesOnOwner.auxChannelTiles.motion,
         [&](Device *device) { return getFor(device)->auxTiles.motion; });
    }

    void DistFB::writeMotionChannel(void *stagingArea)
    {
      if (!isOwner) return;
      auto device = getDenoiserDevice();
      TiledFB::linearizeMotionTiles(device,
                                    stagingArea, numPixels,
                                    gatheredTilesOnOwner.auxChannelTiles.motion,
                                    gatheredTilesOnOwner.tileDescs,
                                    gatheredTilesOnOwner.numActiveTiles);
      device->sync();
    }
  
    
    /*! read one of the auxiliary (not color or normal) buffers into
      the given (device-writeable) staging area; this will at the
      least incur some reformatting from tiles to linear (if local
      node), possibly some gpu-gpu transfer (local node w/ more than
      one gpu) and possibly some mpi communication (distFB) */
    void DistFB::gatherAuxChannel(BNFrameBufferChannel channel)
    {
      auto tilesOf = [channel](const AuxTiles &auxTiles) -> AuxChannelTile * {
        switch(channel) {
        case BN_FB_DEPTH:  return auxTiles.depth;
        case BN_FB_PRIMID: return auxTiles.primID;
        case BN_FB_INSTID: return auxTiles.instID;
        case BN_FB_OBJID:  return auxTiles.objID;
        default:
          throw std::runtime_error("unsupported aux channel in sending aux!?");
        };
      };
      gatherTilesOnOwner
        (tilesOf(gatheredTilesOnOwner.auxChannelTiles),
         [&](Device *device) { return tilesOf(getFor(device)->auxTiles); });
    }

    /*! read one of the auxiliary (not color or normal) buffers into
      the given (device-writeable) staging area; this will at the
      least incur some reformatting from tiles to linear (if local
      node), possibly some gpu-gpu transfer (local node w/ more than
      one gpu) and possibly some mpi communication (distFB) */
    void DistFB::writeAuxChannel(void *stagingArea,
                                 BNFrameBufferChannel channel)
    {
      if (!isOwner) return;

      AuxChannelTile *inTiles = 0;
      switch(channel) {
      case BN_FB_DEPTH:  inTiles = gatheredTilesOnOwner.auxChannelTiles.depth; break;
      case BN_FB_PRIMID: inTiles = gatheredTilesOnOwner.auxChannelTiles.primID; break;
      case BN_FB_INSTID: inTiles = gatheredTilesOnOwner.auxChannelTiles.instID; break;
      case BN_FB_OBJID:  inTiles = gatheredTilesOnOwner.auxChannelTiles.objID; break;
      default:
        throw std::runtime_error("writeauxchannel - invalid channel "
                                 +std::to_string((int)channel));
      };
    
      auto device = getDenoiserDevice();
      TiledFB::linearizeAuxTiles(device,
                                 stagingArea,numPixels,
                                 inTiles,
                                 gatheredTilesOnOwner.tileDescs,
                                 gatheredTilesOnOwner.numActiveTiles);
      device->sync();
    }
  
    /*! gather color (and optionally, if not null) linear normal, from
      all GPUs (and ranks). lienarColor and lienarNormal are
      device-writeable 2D linear arrays of numPixel size;
      linearcolor may be null. */
    void DistFB::gatherColorChannel(/*float4 or rgba8*/void *linearColor,
                                    BNDataType gatherType,
                                    vec3f *linearNormal)
    {
      // ------------------------------------------------------------------
      // compress all local tiles (on all gpus)
      // ------------------------------------------------------------------
      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        auto tiledFB = getFor(device);
        auto ls = getLocalSend(device);
        float accumScale = 1.f/accumID;
        
        __rtc_launch(device->rtc,
                     CompressTiles,
      /* launch dims */
                     tiledFB->numActiveTilesThisGPU,pixelsPerTile,
                     ls->compressedColorTiles,
                     ls->compressedNormalTiles,
                     tiledFB->accumTiles,
                     accumScale);
      }
      // ------------------------------------------------------------------
      // gather all (packed) tiles from all gpus on the owner
      // ------------------------------------------------------------------
      gatherTilesOnOwner
        (gatheredTilesOnOwner.compressedColorTiles,
         [&](Device *device) { return getLocalSend(device)->compressedColorTiles; });
      if (needNormals)
        gatherTilesOnOwner
          (gatheredTilesOnOwner.compressedNormalTiles,
           [&](Device *device) { return getLocalSend(device)->compressedNormalTiles; });

      // ------------------------------------------------------------------
      // all (packed) tiles received; unpack (on owner only)
      // ------------------------------------------------------------------
      if (isOwner) {
        auto device = getDenoiserDevice();
        int nb = gatheredTilesOnOwner.numActiveTiles;
        int bs = pixelsPerTile;
        SetActiveGPU forDuration(device);
        __rtc_launch(device->rtc,
                     UnpackTiles,
                     nb,bs,
           /* args */
                     numPixels,
                     linearColor,
                     gatherType,
                     linearNormal,
                     gatheredTilesOnOwner.compressedColorTiles,
                     gatheredTilesOnOwner.compressedNormalTiles,
                     gatheredTilesOnOwner.tileDescs);
        device->sync();
      }
    }

  
    DistFB::DistFB(MPIContext *context)
      : FrameBuffer(context,
                    context->world.rank==0),
        context(context),
        isOwner(context->world.rank == owningRank)
        // ,
        //   ownerIsWorker(context->workerRankOfWorldRank[context->world.rank] != -1)
    {
      localSends.resize(context->devices.size());
      if (isOwner) {
        ownerGather.numGPUs = context->topo->allDevices.size();
        // ownerGather.numGPUs = context->numWorkers() * context->gpusPerWorker;
        ownerGather.numTilesOnGPU.resize(ownerGather.numGPUs);
      }
      else {
        ownerGather.numGPUs = context->topo->allDevices.size();
        // ownerGather.numGPUs = context->numWorkers() * context->gpusPerWorker;
        ownerGather.numTilesOnGPU.resize(0);
      }
    }

    DistFB::~DistFB()
    {
      freeChannelData();
    }

    DistFB::LocalSend *DistFB::getLocalSend(Device *device) 
    {
      assert(device);
      assert(device->deviceIdx >= 0);
      assert(device->deviceIdx < localSends.size());
      return &localSends[device->deviceIdx];
    }
  
    void DistFB::freeChannelData()
    {
      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
      
        TiledFB *tiledFB = getFor(device);
        auto ls = getLocalSend(device);
        if (ls->compressedColorTiles) {
          device->rtc->freeMem(ls->compressedColorTiles);
          ls->compressedColorTiles = 0;
        }
        if (ls->compressedNormalTiles) {
          device->rtc->freeMem(ls->compressedNormalTiles);
          ls->compressedNormalTiles = 0;
        }
      }
      if (isOwner) {
        Device *device = getDenoiserDevice();
        SetActiveGPU forDuration(device);
        if (!isAltFrame) {
        if (gatheredTilesOnOwner.auxChannelTiles.depth) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.depth);
          gatheredTilesOnOwner.auxChannelTiles.depth = 0;
        }
        if (gatheredTilesOnOwner.auxChannelTiles.primID) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.primID);
          gatheredTilesOnOwner.auxChannelTiles.primID = 0;
        }
        if (gatheredTilesOnOwner.auxChannelTiles.instID) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.instID);
          gatheredTilesOnOwner.auxChannelTiles.instID = 0;
        }
        if (gatheredTilesOnOwner.auxChannelTiles.objID) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.objID);
          gatheredTilesOnOwner.auxChannelTiles.objID = 0;
        }
        if (gatheredTilesOnOwner.auxChannelTiles.motion) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.motion);
          gatheredTilesOnOwner.auxChannelTiles.motion = 0;
        }
        if (gatheredTilesOnOwner.tileDescs) {
          device->rtc->freeMem(gatheredTilesOnOwner.tileDescs);
          gatheredTilesOnOwner.tileDescs = 0;
        }
        if (gatheredTilesOnOwner.compressedColorTiles) {
          device->rtc->freeMem(gatheredTilesOnOwner.compressedColorTiles);
          gatheredTilesOnOwner.compressedColorTiles = 0;
        }
        if (gatheredTilesOnOwner.compressedNormalTiles) {
          device->rtc->freeMem(gatheredTilesOnOwner.compressedNormalTiles);
          gatheredTilesOnOwner.compressedNormalTiles = 0;
        }
        }
      }
    }



  
    void DistFB::resize(BNDataType colorFormat,
                        vec2i size,
                        uint32_t channels,
                        bool isAltFrame)
    {
      freeChannelData();
      
      FrameBuffer::resize(colorFormat, size, channels, isAltFrame);

      // ------------------------------------------------------------------
      /* check if we need to have a normal channelf ro deonising (on
         owner), and communicate this to all workers */
      // ------------------------------------------------------------------
      if (isOwner) {
        this->needNormals = (denoiser != 0);
        context->world.bc_send(&this->needNormals,sizeof(this->needNormals));
      } else {
        context->world.bc_recv(&this->needNormals,sizeof(this->needNormals));
      }
    
      // ------------------------------------------------------------------
      /* allocate compressed tiles mem - one for each tiles in the
         corresponding tiledFB */
      // ------------------------------------------------------------------
      std::vector<int> tilesOnGPU(context->devices.size());
      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
      
        TiledFB *tiledFB = getFor(device);
        tilesOnGPU[device->deviceIdx]
          = tiledFB->numActiveTilesThisGPU;
      
        auto ls = getLocalSend(device);
        if (!isAltFrame) {
        ls->compressedColorTiles
          = (CompressedColorTile*)device->rtc->allocMem
          (tiledFB->numActiveTilesThisGPU*sizeof(CompressedColorTile));
        if (needNormals) 
          ls->compressedNormalTiles
            = (CompressedNormalTile*)device->rtc->allocMem
            (tiledFB->numActiveTilesThisGPU*sizeof(CompressedNormalTile));
        }
      }
    
      std::vector<MPI_Request> recv_requests(ownerGather.numGPUs);
      std::vector<MPI_Request> send_requests(tilesOnGPU.size());
    
      // ------------------------------------------------------------------
      // trigger all sends and receives - for gpu tile count
      // ------------------------------------------------------------------
      if (isOwner) {
        for (int ggID = 0; ggID < ownerGather.numGPUs; ggID++) {
          auto thisDev = &context->topo->allDevices[ggID];
          context->world.recv(thisDev->worldRank,thisDev->local,
                              &ownerGather.numTilesOnGPU[ggID],1,
                              recv_requests[ggID]);
        }
      }

      for (int localID=0;localID<tilesOnGPU.size();localID++) {
      
        TiledFB *tiledFB = getFor(context->devices[localID]);
        context->world.send(owningRank,localID,
                            &tiledFB->numActiveTilesThisGPU,1,
                            send_requests[localID]);
      }

      // ------------------------------------------------------------------
      // and wait for those to complete
      // ------------------------------------------------------------------
      if (isOwner) {
        for (int ggID = 0; ggID < ownerGather.numGPUs; ggID++) 
          context->world.wait(recv_requests[ggID]);
      }
    
      for (int localID=0;localID<tilesOnGPU.size();localID++)
        context->world.wait(send_requests[localID]);    

      // ------------------------------------------------------------------
      // ------------------------------------------------------------------

      if (isOwner) {
        ownerGather.firstTileOnGPU.resize(ownerGather.numGPUs);
        int sumTiles = 0;
        for (int ggID = 0; ggID < ownerGather.numGPUs; ggID++) {
          ownerGather.firstTileOnGPU[ggID] = sumTiles;
          sumTiles += ownerGather.numTilesOnGPU[ggID];
        }
        gatheredTilesOnOwner.numActiveTiles = sumTiles;

        Device *frontDev = getDenoiserDevice();

        if (!isAltFrame) {
        gatheredTilesOnOwner.compressedColorTiles
          = (CompressedColorTile *)frontDev->rtc->allocMem
          (sumTiles*sizeof(*gatheredTilesOnOwner.compressedColorTiles));

        if (denoiser)
          gatheredTilesOnOwner.compressedNormalTiles
            = (CompressedNormalTile *)frontDev->rtc->allocMem
            (sumTiles*sizeof(*gatheredTilesOnOwner.compressedNormalTiles));

        if (channels & BN_FB_DEPTH)
          gatheredTilesOnOwner.auxChannelTiles.depth
            = (AuxChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(AuxChannelTile));
        if (channels & BN_FB_PRIMID)
          gatheredTilesOnOwner.auxChannelTiles.primID
            = (AuxChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(AuxChannelTile));
        if (channels & BN_FB_INSTID)
          gatheredTilesOnOwner.auxChannelTiles.instID
            = (AuxChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(AuxChannelTile));
        if (channels & BN_FB_OBJID)
          gatheredTilesOnOwner.auxChannelTiles.objID
            = (AuxChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(AuxChannelTile));
        if (channels & BN_FB_MOTION)
          gatheredTilesOnOwner.auxChannelTiles.motion
            = (MotionChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(MotionChannelTile));
        }
        gatheredTilesOnOwner.tileDescs
          = (TileDesc *)frontDev->rtc->allocMem
          (sumTiles*sizeof(*gatheredTilesOnOwner.tileDescs));
      }
    
      // ------------------------------------------------------------------
      // gather all gpus' tile descs on the owner
      // ------------------------------------------------------------------
      gatherTilesOnOwner
        (gatheredTilesOnOwner.tileDescs,
         [&](Device *device) { return getFor(device)->tileDescs; });
    }
  
  }
}
