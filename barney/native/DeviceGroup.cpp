// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/DeviceGroup.h"
#include "native/render/OptixGlobals.h"
#include "native/Context.h"
#include "native/render/RayQueue.h"
#include "native/render/SamplerRegistry.h"
#include "native/render/MaterialRegistry.h"

namespace BARNEY_NS {
  namespace native {

    RTC_IMPORT_TRACE2D
    (/*traceRays.cu*/traceRays,
     /*ray gen name */traceRays,
     /*launch params data type*/sizeof(BARNEY_NS::native::OptixGlobals)
     );
  
    GeomTypeRegistry::GeomTypeRegistry(rtc::Device *device)
      : device(device)
    {}

    GeomTypeRegistry::~GeomTypeRegistry()
    {
      for (auto &pair : geomTypes)
        if (pair.second)
          device->freeGeomType(pair.second);
    }

    rtc::GeomType *GeomTypeRegistry::get(GeomTypeCreationFct callBack)
    {
      if (geomTypes.find(callBack) == geomTypes.end()) {
        geomTypes[callBack] = callBack(device);
      }
      return geomTypes[callBack];
    }

    std::string Device::toString() const
    { return "barney::native::Device{"+rtc->toString()+"}"; }
    
    void Device::syncPipelineAndSBT()
    {
      rtc->buildPipeline();
      if (sbtDirty) {
        rtc->buildSBT();
        sbtDirty = false;
      }
    }

    // DevGroup::DevGroup(const std::vector<Device*> &devices,
    //                    int numLogical)
    //   : std::vector<Device *>(devices),
    //     numLogical(numLogical)
    // {}


    Device::Device(rtc::Device *rtc,
                   const WorkerTopo *topo,
                   Context *context,
                   int localRank)
      : rtc(rtc),
        context(context),
        geomTypes(rtc),
        topo(topo),
        _localRank(localRank),
        _globalRank(topo->myOffset+localRank),
        deviceIdx(localRank)
    {
      assert(_localRank == topo->allDevices[_globalRank].local); 
      rayQueue = new RayQueue(this);
      traceRays
        = createTrace_traceRays(rtc);
      materialRegistry
        = std::make_shared<MaterialRegistry>(this);
      samplerRegistry
        = std::make_shared<SamplerRegistry>(this);
    }

    Device::~Device()
    {
      delete rayQueue;
      delete traceRays;
      // geomTypes uses device->freeGeomType(rtc), so must be cleared
      // before rtc is deleted. (Member destructor order would destroy
      // geomTypes after rtc since it's declared before rtc.)
      for (auto &pair : geomTypes.geomTypes)
        if (pair.second) {
          rtc->freeGeomType(pair.second);
          pair.second = 0;
        }
      // the registries (and default material) free their device
      // memory through rtc in their destructors, so must also go
      // before rtc does (member destructors would only run after
      // this destructor's body).
      defaultMaterial.reset();
      materialRegistry.reset();
      samplerRegistry.reset();
      delete rtc;
    }

    int Device::globalRank() const
    { return _globalRank; }
  
    int Device::globalSize() const
    { return (int)topo->allDevices.size(); }
  
    int Device::localRank() const
    { return _localRank; }
  
    int Device::localSize() const
    { return topo->myCount; }
  
    int Device::worldRank() const
    { return topo->allDevices[_globalRank].worldRank; }
  
    // DEPRECATED!
    int Device::contextRank() const
    { return localRank(); }
  
  }
}

