// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "barneyDeviceConfig.h"
#include "anari/autoReplicate/Device.h"
#include "anari/autoReplicate/Object.h"
#include "anari/autoReplicate/Array.h"
#include "anari/autoReplicate/Frame.h"
#include "native/include/barney.h"
#include "anari/Extensions.h"
#include "generated_queries.h"
#include <stdexcept>

namespace BARNEY_NS {
  namespace anari {
    namespace autoReplicate {

      Device::Device(ANARILibrary library, const std::string &subType)
        : BARNEY_LIBRARY_NAME::BarneyBaseDevice(library),
          library(library)
      {
        m_state = std::make_unique<helium::BaseGlobalDeviceState>(this_device());
      }

      Device::~Device()
      {
        m_state->commitBuffer.clear();
        /* release in reverse slot order; slot 0's device created the
           tether, so let it go last */
        for (int slot=(int)m_childDevices.size()-1;slot>=0;--slot)
          anariRelease(m_childDevices[slot],m_childDevices[slot]);
      }

      void Device::deviceCommitParameters()
      {
        m_numGPUsRequested = getParam<int>("numGPUs",m_numGPUsRequested);
        createChildDevices();
      }

      int Device::deviceGetProperty(const char *name,
                                    ANARIDataType type,
                                    void *mem,
                                    uint64_t size,
                                    uint32_t flags)
      {
        std::string_view prop = name;
        if (prop == "extension" && type == ANARI_STRING_LIST) {
          helium::writeToVoidP(mem, extensions());
          return 1;
        } else if (prop == "barney" && type == ANARI_BOOL) {
          helium::writeToVoidP(mem, true);
          return 1;
        } else if (prop == "numGPUs" && type == ANARI_INT32) {
          helium::writeToVoidP(mem, numGPUs());
          return 1;
        }
        return 0;
      }

      void Device::createChildDevices()
      {
        if (!m_childDevices.empty())
          return;

        int numPhysical = bnPhysicalDeviceCount();
        if (numPhysical < 1)
          throw std::runtime_error("#banari.autoReplicate: no GPUs found");
        int numToUse
          = m_numGPUsRequested > 0
          ? std::min(m_numGPUsRequested,numPhysical)
          : numPhysical;

        for (int slot=0;slot<numToUse;slot++) {
          ANARIDevice child = anariNewDevice(library,"default");
          if (!child)
            throw std::runtime_error("#banari.autoReplicate: could not create "
                                     "per-GPU barney device");
          m_childDevices.push_back(child);
        }

        /* tether the child devices: slot 0 creates the tether, every
           other slot joins slot 0's; the last one to be committed
           then creates the (multi-gpu) barney context */
        ANARIDevice first = m_childDevices[0];
        for (int slot=0;slot<numToUse;slot++) {
          ANARIDevice child = m_childDevices[slot];
          anariSetParameter(child,child,"cudaDevice",ANARI_INT32,&slot);
          anariSetParameter(child,child,"tetherIndex",ANARI_INT32,&slot);
          anariSetParameter(child,child,"tetherCount",ANARI_INT32,&numToUse);
          if (slot > 0)
            anariSetParameter(child,child,"tetherDevice",ANARI_DEVICE,&first);
          anariCommitParameters(child,child);
        }
      }

      int Device::numGPUs()
      {
        createChildDevices();
        return (int)m_childDevices.size();
      }

      ANARIDevice Device::childDevice(int slot)
      {
        createChildDevices();
        return m_childDevices[slot];
      }

      std::vector<ANARIObject> Device::newChildObjects(ANARIDataType type,
                                                       const char *subtype)
      {
        std::vector<ANARIObject> children(numGPUs());
        for (int slot=0;slot<(int)children.size();slot++) {
          ANARIDevice dev = m_childDevices[slot];
          switch (type) {
          case ANARI_LIGHT:
            children[slot] = anariNewLight(dev,subtype); break;
          case ANARI_CAMERA:
            children[slot] = anariNewCamera(dev,subtype); break;
          case ANARI_GEOMETRY:
            children[slot] = anariNewGeometry(dev,subtype); break;
          case ANARI_SPATIAL_FIELD:
            children[slot] = anariNewSpatialField(dev,subtype); break;
          case ANARI_SURFACE:
            children[slot] = anariNewSurface(dev); break;
          case ANARI_VOLUME:
            children[slot] = anariNewVolume(dev,subtype); break;
          case ANARI_MATERIAL:
            children[slot] = anariNewMaterial(dev,subtype); break;
          case ANARI_SAMPLER:
            children[slot] = anariNewSampler(dev,subtype); break;
          case ANARI_GROUP:
            children[slot] = anariNewGroup(dev); break;
          case ANARI_INSTANCE:
            children[slot] = anariNewInstance(dev,subtype); break;
          case ANARI_WORLD:
            children[slot] = anariNewWorld(dev); break;
          case ANARI_RENDERER:
            children[slot] = anariNewRenderer(dev,subtype); break;
          case ANARI_FRAME:
            children[slot] = anariNewFrame(dev); break;
          default:
            throw std::runtime_error("#banari.autoReplicate: cannot create child "
                                     "objects of type "
                                     +std::string(::anari::toString(type)));
          }
        }
        return children;
      }

      // Data Arrays //////////////////////////////////////////////////////

      ANARIArray1D Device::newArray1D(const void *appMemory,
                                      ANARIMemoryDeleter deleter,
                                      const void *userData,
                                      ANARIDataType type,
                                      uint64_t numItems)
      {
        helium::Array1DMemoryDescriptor md;
        md.appMemory = appMemory;
        md.deleter = deleter;
        md.deleterPtr = userData;
        md.elementType = type;
        md.numItems = numItems;

        std::vector<ANARIObject> children(numGPUs());
        for (int slot=0;slot<(int)children.size();slot++)
          children[slot] = anariNewArray1D(m_childDevices[slot],
                                           nullptr,nullptr,nullptr,
                                           type,numItems);
        if (::anari::isObject(type))
          return (ANARIArray1D)new ObjectArray(this,md,children);
        else
          return (ANARIArray1D)new Array1D(this,md,children);
      }

      ANARIArray2D Device::newArray2D(const void *appMemory,
                                      ANARIMemoryDeleter deleter,
                                      const void *userData,
                                      ANARIDataType type,
                                      uint64_t numItems1,
                                      uint64_t numItems2)
      {
        helium::Array2DMemoryDescriptor md;
        md.appMemory = appMemory;
        md.deleter = deleter;
        md.deleterPtr = userData;
        md.elementType = type;
        md.numItems1 = numItems1;
        md.numItems2 = numItems2;

        std::vector<ANARIObject> children(numGPUs());
        for (int slot=0;slot<(int)children.size();slot++)
          children[slot] = anariNewArray2D(m_childDevices[slot],
                                           nullptr,nullptr,nullptr,
                                           type,numItems1,numItems2);
        return (ANARIArray2D)new Array2D(this,md,children);
      }

      ANARIArray3D Device::newArray3D(const void *appMemory,
                                      ANARIMemoryDeleter deleter,
                                      const void *userData,
                                      ANARIDataType type,
                                      uint64_t numItems1,
                                      uint64_t numItems2,
                                      uint64_t numItems3)
      {
        helium::Array3DMemoryDescriptor md;
        md.appMemory = appMemory;
        md.deleter = deleter;
        md.deleterPtr = userData;
        md.elementType = type;
        md.numItems1 = numItems1;
        md.numItems2 = numItems2;
        md.numItems3 = numItems3;

        std::vector<ANARIObject> children(numGPUs());
        for (int slot=0;slot<(int)children.size();slot++)
          children[slot] = anariNewArray3D(m_childDevices[slot],
                                           nullptr,nullptr,nullptr,
                                           type,numItems1,numItems2,numItems3);
        return (ANARIArray3D)new Array3D(this,md,children);
      }

      // Renderable Objects ///////////////////////////////////////////////

      ANARILight Device::newLight(const char *type)
      { return (ANARILight)new Object(this,ANARI_LIGHT,type); }

      ANARICamera Device::newCamera(const char *type)
      { return (ANARICamera)new Object(this,ANARI_CAMERA,type); }

      ANARIGeometry Device::newGeometry(const char *type)
      { return (ANARIGeometry)new Object(this,ANARI_GEOMETRY,type); }

      ANARISpatialField Device::newSpatialField(const char *type)
      { return (ANARISpatialField)new Object(this,ANARI_SPATIAL_FIELD,type); }

      ANARISurface Device::newSurface()
      { return (ANARISurface)new Object(this,ANARI_SURFACE,nullptr); }

      ANARIVolume Device::newVolume(const char *type)
      { return (ANARIVolume)new Object(this,ANARI_VOLUME,type); }

      // Surface Meta-Data ////////////////////////////////////////////////

      ANARIMaterial Device::newMaterial(const char *type)
      { return (ANARIMaterial)new Object(this,ANARI_MATERIAL,type); }

      ANARISampler Device::newSampler(const char *type)
      { return (ANARISampler)new Object(this,ANARI_SAMPLER,type); }

      // Instancing ///////////////////////////////////////////////////////

      ANARIGroup Device::newGroup()
      { return (ANARIGroup)new Object(this,ANARI_GROUP,nullptr); }

      ANARIInstance Device::newInstance(const char *type)
      { return (ANARIInstance)new Object(this,ANARI_INSTANCE,type); }

      // Top-level Worlds /////////////////////////////////////////////////

      ANARIWorld Device::newWorld()
      { return (ANARIWorld)new Object(this,ANARI_WORLD,nullptr); }

      // FrameBuffer Manipulation / Frame Rendering ///////////////////////

      ANARIFrame Device::newFrame()
      { return (ANARIFrame)new Frame(this); }

      ANARIRenderer Device::newRenderer(const char *type)
      { return (ANARIRenderer)new Object(this,ANARI_RENDERER,type); }

      // Query functions //////////////////////////////////////////////////
      // the multi-gpu device supports exactly what a (single-gpu)
      // barney device supports, so all queries get answered the same
      // way a barney device would

      const char **Device::getObjectSubtypes(ANARIDataType objectType)
      {
        return BARNEY_NS::query_object_types(objectType);
      }

      const void *Device::getObjectInfo(ANARIDataType objectType,
                                        const char *objectSubtype,
                                        const char *infoName,
                                        ANARIDataType infoType)
      {
        return BARNEY_NS::query_object_info(objectType,objectSubtype,
                                            infoName,infoType);
      }

      const void *Device::getParameterInfo(ANARIDataType objectType,
                                           const char *objectSubtype,
                                           const char *parameterName,
                                           ANARIDataType parameterType,
                                           const char *infoName,
                                           ANARIDataType infoType)
      {
        return BARNEY_NS::query_param_info(objectType,objectSubtype,
                                           parameterName,parameterType,
                                           infoName,infoType);
      }

      const char **Device::extensions()
      {
        /* not derived from BarneyDevice: the autoReplicate device
           supports the regular extensions except for
           BN_TETHERED_MULTI_GPU */
        static std::vector<const char *> list = [] {
          std::vector<const char *> list = commonExtensions();
          if (backendIsCUDA)
            list.push_back("ANARI_NV_FRAME_BUFFERS_CUDA");
          return nullTerminated(list);
        }();
        return list.data();
      }

    }
  }
}
