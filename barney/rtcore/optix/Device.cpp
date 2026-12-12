// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/optix/Device.h"
#include "rtcore/optix/Denoiser.h"
#include "rtcore/optix/Buffer.h"
#include "rtcore/optix/Geom.h"
#include "rtcore/optix/Group.h"
#include <owl/InstanceGroup.h>
#include <owl/CUDADriver.h>
#include <optix.h>
#include <optix_function_table.h>
#include <optix_stubs.h>

namespace BARNEY_NS {
  namespace rtc {

    int physicalDeviceCount() 
    {
      /* iw - this isn't entirely correct - there are some machines
         that do have working CUDA, but still do not have optix
         support in the driver, in which case you cannot actually use
         all cuda devices for optix. This does not check for that, see
         unusableReason() */
      int count = 0;
      BARNEY_CUDA_CALL(GetDeviceCount(&count));
      return count;
    }

    /*! any of the embedded device programs; only used for its header */
    extern "C" char traceRays_ptx[];

    /*! checks if the driver can load PTX of the version our device
        programs were compiled to (it cannot if it is older than the
        CUDA version we were built with), by loading a module that has
        only the header of one of those programs. Needs an active GPU */
    static std::string ptxProblem()
    {
      // owl then overrides the PTX version, so ours doesn't matter
      if (getenv("OWL_FAKE_PTX_VERSION")) return "";

      const std::string ptx = traceRays_ptx;
      const size_t lastDirective = ptx.find("\n.address_size");
      if (lastDirective == ptx.npos) return "";
      const std::string header
        = ptx.substr(0,ptx.find('\n',lastDirective+1))+"\n";

      CUmodule module = 0;
      CUresult rc = owl::_cuModuleLoadDataEx(&module,header.c_str(),0,0,0);
      if (rc == CUDA_SUCCESS) {
        owl::_cuModuleUnload(module);
        return "";
      }
      const char *name = 0;
      owl::_cuGetErrorName(rc,&name);
      return std::string("the NVIDIA driver cannot load barney's device "
                         "programs, it may be too old (")
        +(name?name:"unknown error")+")";
    }

    /*! does what creating a context would do first, but without owl:
        that terminates the process if, eg, optixInit() fails */
    std::string unusableReason()
    {
      int count = 0;
      cudaError_t cudaRC = cudaGetDeviceCount(&count);
      if (cudaRC != cudaSuccess)
        return std::string("no usable CUDA device (")
          +cudaGetErrorString(cudaRC)+")";
      if (count < 1)
        return "no CUDA device found";

      OptixResult optixRC = optixInit();
      if (optixRC != OPTIX_SUCCESS)
        return std::string("could not initialize OptiX (")
          +optixGetErrorName(optixRC)+")";

      // only checks the first GPU, which is the one used by default
      int previousGPU = 0;
      cudaGetDevice(&previousGPU);
      cudaRC = cudaSetDevice(0);
      // (cudaSetDevice() only creates the CUDA context since CUDA 12)
      if (cudaRC == cudaSuccess) cudaRC = cudaFree(0);
      if (cudaRC != cudaSuccess)
        return std::string("could not use CUDA device #0 (")
          +cudaGetErrorString(cudaRC)+")";

      std::string problem;
      OptixDeviceContext optix = 0;
      optixRC = optixDeviceContextCreate(/*current cuda context*/0,0,&optix);
      if (optixRC == OPTIX_SUCCESS) {
        optixDeviceContextDestroy(optix);
        problem = ptxProblem();
      } else
        problem = std::string("could not create an OptiX device (")
          +optixGetErrorName(optixRC)+")";
      cudaSetDevice(previousGPU);
      return problem;
    }
      
    
    rtc::AccelHandle getAccelHandle(Group *ig)
    { return ig->getDD(); }
    
    Device::Device(int physicalGPU)
      : CudaDeviceBase(physicalGPU)
    {
      owl = owlContextCreate(&physicalGPU,1);
    }

    Device::~Device()
    {
      destroy();
    }

    std::string Device::toString() const
    { return "optix::Device(physical="+std::to_string(physicalID)+")"; }

    Denoiser *Device::createDenoiser()
    {
#if OPTIX_VERSION >= 80000
      auto *d = new Optix8Denoiser(this);
      if (!d->available) {
        delete d;
        return nullptr;
      }
      return d;
#else
      return nullptr;
#endif
    }

    void Device::destroy()
    {
      if (owl) owlContextDestroy(owl);
      owl = 0;
    }

    void Device::sync()
    {
      CudaDeviceBase::sync();
      for (auto s : activeTraceStreams) {
        cudaStreamSynchronize(s);
        auto rc = cudaGetLastError();
        if (rc) {
          PING; PRINT(rc); PRINT(cudaGetErrorString(rc));
        }
        assert(rc == 0);
      }
      activeTraceStreams.clear();
    }
    
    // ==================================================================
    // rtcore/pipeline stuff
    // ==================================================================
    void Device::buildPipeline() 
    {
      if (!programsDirty) return;
      owlBuildPipeline(owl);
    }
      
    void Device::buildSBT() 
    {
      owlBuildSBT(owl);
    }
      
    // ==================================================================
    // buffer
    // ==================================================================

    void Device::freeBuffer(Buffer *buffer) 
    {
      delete buffer;
    }
    
    Buffer *Device::createBuffer(size_t numBytes,
                                 const void *initValues) 
    {
      return new Buffer(this,numBytes,initValues);
    }


    // ==================================================================
    // geom
    // ==================================================================

    void Device::freeGeom(Geom *geom)
    { assert(geom); delete geom; }
    
    // ==================================================================
    // geomtype
    // ==================================================================
    
    void Device::freeGeomType(GeomType *gt)
    { assert(gt); delete gt; }
    
    // ==================================================================
    // kernels
    // ==================================================================


    TraceKernel2D::TraceKernel2D(Device *device,
                                 const std::string &ptxCode,
                                 const std::string &kernelName,
                                 size_t sizeOfLP)
      : device(device)
    {
      OWLVarDecl rg_args[]
        = {
        { nullptr }
      };
      mod = owlModuleCreate(device->owl,ptxCode.c_str());
      rg = owlRayGenCreate(device->owl,mod,
                           kernelName.c_str(),
                           0,rg_args,-1);
      owlBuildPrograms(device->owl);
      
      OWLVarDecl lp_args[]
        = {
        { "raw", (OWLDataType)(OWL_USER_TYPE_BEGIN+sizeOfLP), 0 },
        { nullptr }
      };
      lp = owlParamsCreate(device->owl,sizeOfLP,lp_args,-1);
      lpStream = owlParamsGetCudaStream(lp,0);
      device->programsDirty = true;
    }
    
    void TraceKernel2D::launch(vec2i dims,
                               const void *kernelData)
    {
      SetActiveGPU forDuration(device);
      BARNEY_CUDA_CALL(StreamSynchronize(/*inherited!*/device->stream));

      owlParamsSetRaw(lp,"raw",kernelData,0);
      if (dims.x > 0 && dims.y > 0) {
        owlAsyncLaunch2D(rg,dims.x,dims.y,lp);
        device->activeTraceStreams.push_back(lpStream);
      }
    }
    
    // ==================================================================
    // groups
    // ==================================================================
    void Device::freeGroup(Group *group)
    {
      delete group;
    }

    Group *
    Device::createTrianglesGroup(const std::vector<Geom *> &geoms)
    {
      std::vector<OWLGeom> owlGeoms;
      for (auto geom : geoms)
        owlGeoms.push_back(((Geom *)geom)->owl);
      OWLGroup g = owlTrianglesGeomGroupCreate(owl,
                                               owlGeoms.size(),
                                               owlGeoms.data());
      return new Group(this,g);
    }

    Group *
    Device::createUserGeomsGroup(const std::vector<Geom *> &geoms)
    {
      std::vector<OWLGeom> owlGeoms;
      for (auto geom : geoms)
        owlGeoms.push_back(((Geom *)geom)->owl);
      OWLGroup g = owlUserGeomGroupCreate(owl,
                                          owlGeoms.size(),
                                          owlGeoms.data());
      return new Group(this,g);
    }

    Group *
    Device::createInstanceGroup(const std::vector<Group *>  &groups,
                                const std::vector<int>      &instIDs,
                                const std::vector<affine3f> &xfms)
    {
      std::vector<OWLGroup> owls;
      for (auto group : groups)
        owls.push_back(((Group *)group)->owl);

      OWLGroup g
        = owlInstanceGroupCreate(owl,
                                 owls.size(),
                                 owls.data(),
                                 (const uint32_t*)instIDs.data(),
                                 (const float *)xfms.data(),
                                 OWL_MATRIX_FORMAT_OWL,
                                 owl::InstanceGroup::defaultBuildFlags
                                 | OPTIX_BUILD_FLAG_ALLOW_UPDATE);
      Group *gg = new Group(this,g);
      return gg;
    }

  }
}

