// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/cudaCommon/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    int physicalDeviceCount();
    /*! returns why this backend cannot be used on this machine, or an
        empty string if no such problem is known */
    inline std::string unusableReason() { return ""; }
    
    /*! which trace kernel(s) to use; see RTC_EXPORT_TRACE2D */
    enum TraceMode {
      /*! handles everything */
      TRACE_GENERAL = 0,
      /*! only for worlds where canUseWideBVH() is true, and in which
          no hit ever gets rejected */
      TRACE_TRIANGLES,
      /*! same, but rejecting hits on the invisible side of a cut plane */
      TRACE_TRIANGLES_CUT,
      /*! same, but any hit may also get rejected because of its
          opacity; works with and without cut plane */
      TRACE_TRIANGLES_ALPHA
    };

    struct Buffer;
    struct Device;
    struct Geom;
    struct GeomType;
    struct Group;
    struct Denoiser;

    struct TraceKernel2D;

    struct Device : public CudaDeviceBase {
      Device(int physicalGPU)
        : CudaDeviceBase(physicalGPU)
      {}
      virtual ~Device();

      std::string toString() const;
      
      void destroy();

      void freeGeomType(GeomType *);

      void freeGeom(Geom *);
      
      Group *
      createTrianglesGroup(const std::vector<Geom *> &geoms);
      
      Group *
      createUserGeomsGroup(const std::vector<Geom *> &geoms);

      Group *
      createInstanceGroup(const std::vector<Group *> &groups,
                          const std::vector<int>      &instIDs,
                          const std::vector<affine3f> &xfms);

      void freeGroup(Group *);
      void buildPipeline();
      void buildSBT();
      Buffer *createBuffer(size_t numBytes,
                           const void *initValues = 0);
      void freeBuffer(Buffer *);
      Denoiser *createDenoiser();

      /*! returns device memory of (at least) the given size, for the
          trace kernels to store temporary data in. This memory gets
          re-used by every trace launch on this device */
      void *getTraceScratch(size_t numBytes);

      /*! whether to build 4-wide BVHs (see WideBVH.h) for triangle
          groups; only affects groups built after this gets changed */
      bool   useWideBVH = true;
    private:
      void  *traceScratch      = 0;
      size_t traceScratchBytes = 0;
    };

    struct Denoiser
    {
      Denoiser(Device* device) : device(device) {}
      ~Denoiser() = default;
      void resize(vec2i dims) { outputDims = dims; }
      void run(float blendFactor) {}
      Device* const device;

      vec4f *in_rgba = 0;
      vec4f *out_rgba = 0;
      vec3f *in_normal = 0;

      bool upscaleMode = false;
      vec2i outputDims = {0,0};
    };

    rtc::AccelHandle getAccelHandle(Group *ig);

    /*! whether everything in this instance group is a triangle group
        with a 4-wide BVH, so we can use the kernels in TrianglesTrace.h */
    bool canUseWideBVH(Group *ig);
  }
}



