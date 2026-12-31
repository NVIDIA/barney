// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0/

#include "rtcore/cuda/Device.h"
#include "rtcore/cuda/Group.h"
#include "rtcore/cuda/Geom.h"
#include "rtcore/cuda/GeomType.h"
#include "rtcore/cuda/Buffer.h"

namespace BARNEY_NS {
  namespace rtc {
    
    int physicalDeviceCount() 
    {
      int count = 0;
      BARNEY_CUDA_CALL(GetDeviceCount(&count));
      return count;
    }
      
    rtc::AccelHandle getAccelHandle(Group *ig)
    { return ig->getDD(); }
    
    bool canUseWideBVH(Group *ig)
    {
      InstanceGroup *instances = dynamic_cast<InstanceGroup *>(ig);
      return instances && instances->allWide;
    }
    
    Device::~Device()
    {
      SetActiveGPU forDuration(this);
      if (traceScratch)
        BARNEY_CUDA_CALL_NOTHROW(Free(traceScratch));
    }

    void *Device::getTraceScratch(size_t numBytes)
    {
      if (numBytes > traceScratchBytes) {
        SetActiveGPU forDuration(this);
        // kernels that still use the old memory may still be running
        sync();
        if (traceScratch) BARNEY_CUDA_CALL(Free(traceScratch));
        traceScratch = 0;
        traceScratchBytes = 0;
        BARNEY_CUDA_CALL(Malloc(&traceScratch,numBytes));
        traceScratchBytes = numBytes;
      }
      return traceScratch;
    }
    
    std::string Device::toString() const
    { return "rtc::cuda::Device(physical="+std::to_string(physicalID)+")"; }
    
    void Device::freeGroup(Group *g)
    { delete g; }

    Denoiser *Device::createDenoiser()
    { return nullptr; }

    Buffer *Device::createBuffer(size_t numBytes,
                                 const void *initValues)
    {
      return new Buffer(this,numBytes,initValues);
    }

    void Device::freeBuffer(Buffer *b)
    {
      delete b;
    }

    void Device::freeGeomType(GeomType *gt)
    {
      delete gt;
    }

    void Device::freeGeom(Geom *g)
    {
      delete g;
    }
      
    Group *
    Device::createTrianglesGroup(const std::vector<Geom *> &geoms)
    {
      return new TrianglesGeomGroup(this,geoms);
    }
      
    Group *
    Device::createUserGeomsGroup(const std::vector<Geom *> &geoms)
    {
      return new UserGeomGroup(this,geoms);
    }
    
    Group *
    Device::createInstanceGroup(const std::vector<Group *> &groups,
                                const std::vector<int>      &instIDs,
                                const std::vector<affine3f> &xfms)
    {
      return new InstanceGroup(this,groups,instIDs,xfms);
    }

    void Device::buildPipeline()
    {
    }
    
    void Device::buildSBT()
    {
    }

  }    
}
