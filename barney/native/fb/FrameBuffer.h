// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/Context.h"
#include "native/fb/TiledFB.h"

/*! if set, we write - and gather/reduce/reconstitute - the aux
    channels (depth, alpha, objID etc) only on the frist frame being
    accumulated. */
#define DO_AUX_CHANNELS_ONLY_ON_FIRST_FRAME 1

namespace BARNEY_NS {
  namespace native {

    struct FrameBuffer : public Object {

      FrameBuffer(Context *context,
                  // Device *device,
                  // Context *context,
                  // const DevGroup::SP &devices,
                  const bool isOwner);
      ~FrameBuffer() override;

      /*! pretty-printer for printf-debugging */
      std::string toString() const override;

      vec2i getNumPixels() const { return numPixels; }
      
      /*! resize frame buffer to given number of pixels and the
        indicated types of channels; color will only ever get queries
        in 'colorFormat'. Channels is a bitmask compoosed of
        or'ed-together BN_FB_xyz channel flags; only those bits that
        are set may get queried by the application (ie those that are
        not set do not have to be stored or even computed */
      virtual void resize(BNDataType colorFormat,
                          vec2i size,
                          uint32_t channels,
                          bool isAltFrame);
      virtual void resetAccumulation();

      void freeResources();

      /*! whether any of the primID/instID/objID (or motion) channels
          are requested */
      bool needHitIDs() const;
      /*! whether the depth channel is requested. note that the
          (non-stochastic) depth value gets computed by the ID pass
          during trace, so this also requires the trace kernel to
          write to the ray queue's hitIDs buffer */
      bool needDepth() const;

      void finalizeTiles();
      void finalizeFrame();

      /*! gather color (and optionally, if not null) linear normal, from
        all GPUs (and ranks). lienarColor and lienarNormal are
        device-writeable 2D linear arrays of numPixel size;
        linearcolor may be null. */
      virtual void gatherColorChannel(/*float4 or rgba8*/void *linearColor,
                                      BNDataType gatherType,
                                      // can be null:
                                      vec3f *linearNormal) = 0;

      /*! read one of the auxiliary (not color or normal) buffers into
        the given app memory; this will at the least incur some
        reformatting from tiles to linear (if local node), possibly
        some gpu-gpu transfer (local node w/ more than one gpu) and
        possibly some mpi communication (distFB) */
      virtual void gatherAuxChannel(BNFrameBufferChannel channel) = 0;
      virtual void writeAuxChannel(void *stagingArea,
                                   BNFrameBufferChannel channel) = 0;

      /*! MPI-side gather of motion tiles from workers to the owner.
        Called from finalizeFrame() on all ranks so the send/recv
        pair matches. Default no-op suits single-node LocalFB. */
      virtual void gatherMotionChannel() {}

      /*! parallel to writeAuxChannel but for BN_FB_MOTION: assembles
        motion-vector tiles into a vec2f-per-pixel linear staging area
        on the owner. Runs only on the owner rank (after
        gatherMotionChannel has completed on all ranks). Default
        throws; LocalFB + DistFB override. */
      virtual void writeMotionChannel(void *stagingArea)
      {
        throw std::runtime_error("writeMotionChannel not implemented for this framebuffer");
      }
      
      /*! read given frame buffer channel into given application memory
        (which may be either host or device memory), in requested
        format. Requeseted color format (currently) has to match the
        color channel format specified during resize() */
      virtual void read(BNFrameBufferChannel channel,
                        void *appDataPtr,
                        BNDataType requestedFormat);

      // one tiled frame buffer for each device
      std::vector<TiledFB::SP> tiledFBs;
      
      TiledFB *getFor(Device *device);
      // struct PLD {
      //   TiledFB::SP tiledFB;
      // };
      // PLD *getPLD(Device *device);

      // std::vector<PLD> perLogical;

      /*! staging area for gathering/writing pixels into, will be Nx*Ny
        pixels of type as provided specified during resize. This may
        point to either float4 or rgba8 depending on requested
        format */
      void *linearColorChannel = 0;

      /*! staging area for re-assembling any other channel; note this
        may store either float or uint32 data */
      void *linearAuxChannel = 0;

      /*! staging area for the normal channel (vec3f per pixel) */
      void *linearNormalChannel = 0;

      /*! staging area for the motion channel (vec2f per pixel) */
      void *linearMotionChannel = 0;

      /*! when upscaling, the render-resolution staging buffers that
        tile linearization writes into (before nearest-neighbor
        upscale to the display-resolution linear buffers above) */
      void  *renderAuxChannel    = 0;
      void  *renderNormalChannel = 0;
      /*! when upscaling, staging for 2x upscaled color (float4 at numPixels)
        before convert/copy to app (denoiser runs at half res, we upscale here) */
      void  *upscaledColorChannel = 0;

      /*! the channels we're supposed to have (as asked for on the latest resize()) */
      uint32_t   channels = 0;
      BNDataType colorChannelFormat = BN_DATA_UNDEFINED;
      vec2i      numPixels = {-1,-1};

      /*! actual render resolution (equals numPixels when not upscaling,
        numPixels/2 when upscaling) */
      vec2i      renderPixels = {-1,-1};

      /*! if set, then this is a 'altFrame' in which all tiles of the
          tiledfb get rendered like for any other frame, but which is
          NOT reconstituted -- and thus, not mappable -- on rank 0 */
      bool isAltFrame = 0;
      
      Device *getDenoiserDevice() const;

      /*! gather color (and normal, if required for denoising),
        (re-)format into a linear buffer, perform denoising (if
        required), convert to requested format, and copy to the
        application pointed provided */
      void readColorChannel(void *appMemory,
                            BNDataType requestedFormat);

      // ------------------------------------------------------------------
      /*! @{ parameter set/commit interface */
      bool set1i(const std::string &member, const int &value) override;
      /*! @} */
      // ------------------------------------------------------------------


      /*! points to the rtc denoiser object we've created. Can be null
        if denoising is disabled in cmake, or if the given rtc backend
        doesn't support denoising (eg, old optix version, oidn not
        found during compiling, etc). Also see \see
        enableDenoising. */
      rtc::Denoiser *denoiser = 0;

      /*! whether to "in principle" do denoising. Denoising will still
        require an rtc backend that does have a denoiser (\see denoiser
        field), but this allows a user to disable denoising at runtime */
      bool enableDenoising = 1;

      bool fadeOutDenoiser = true;

      /*! whether to use OptiX AI 2x upscaling. When enabled, tiles
        render at half resolution and the denoiser upscales to the
        full display resolution. Requires denoiser support. */
      bool enableUpscaling = false;

      /*! how many samples per pixels have already been accumulated in
        this frame buffer's accumulation buffer. Note this is counted
        in *samples*, not *frames*. */
      uint32_t    accumID = 0;

      const bool  isOwner;
      bool  showCrosshairs = false;
      // DevGroup::SP const devices;
    };

  }
}
