// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anari/autoReplicate/Array.h"
#include "anari/frontend/type_utility.h"
#include <cstring>

namespace BARNEY_NS {
  namespace anari {
    namespace autoReplicate {

      // ==================================================================
      // DataArray
      // ==================================================================

      template<typename HeliumArray, typename MemoryDescriptor>
      DataArray<HeliumArray,MemoryDescriptor>::DataArray
      (Device *device,
       const MemoryDescriptor &md,
       std::vector<ANARIObject> children)
        : HeliumArray(device->state(),md),
          Proxy(device,std::move(children))
      {
        if (md.appMemory)
          uploadToChildren();
      }

      template<typename HeliumArray, typename MemoryDescriptor>
      bool DataArray<HeliumArray,MemoryDescriptor>::getProperty
      (const std::string_view &name,
       ANARIDataType type,
       void *ptr,
       uint64_t size,
       uint32_t flags)
      {
        if (HeliumArray::getProperty(name,type,ptr,size,flags))
          return true;
        return forwardGetProperty(name,type,ptr,size,flags);
      }

      template<typename HeliumArray, typename MemoryDescriptor>
      void DataArray<HeliumArray,MemoryDescriptor>::commitParameters()
      {
        HeliumArray::commitParameters();
        forwardParameters(this);
      }

      template<typename HeliumArray, typename MemoryDescriptor>
      void DataArray<HeliumArray,MemoryDescriptor>::unmap()
      {
        HeliumArray::unmap();
        uploadToChildren();
      }

      template<typename HeliumArray, typename MemoryDescriptor>
      void DataArray<HeliumArray,MemoryDescriptor>::uploadToChildren()
      {
        const size_t numBytes
          = this->totalCapacity() * ::anari::sizeOf(this->elementType());
        for (int slot=0;slot<(int)children.size();slot++) {
          ANARIDevice dev = device->childDevice(slot);
          ANARIArray child = (ANARIArray)children[slot];
          void *mem = anariMapArray(dev,child);
          std::memcpy(mem,this->data(),numBytes);
          anariUnmapArray(dev,child);
        }
      }

      template struct DataArray<helium::Array1D,helium::Array1DMemoryDescriptor>;
      template struct DataArray<helium::Array2D,helium::Array2DMemoryDescriptor>;
      template struct DataArray<helium::Array3D,helium::Array3DMemoryDescriptor>;

      // ==================================================================
      // ObjectArray
      // ==================================================================

      ObjectArray::ObjectArray(Device *device,
                               const helium::Array1DMemoryDescriptor &md,
                               std::vector<ANARIObject> children)
        : helium::ObjectArray(device->state(),md),
          Proxy(device,std::move(children))
      {
        if (md.appMemory)
          uploadToChildren();
      }

      bool ObjectArray::getProperty(const std::string_view &name,
                                    ANARIDataType type,
                                    void *ptr,
                                    uint64_t size,
                                    uint32_t flags)
      {
        if (helium::ObjectArray::getProperty(name,type,ptr,size,flags))
          return true;
        return forwardGetProperty(name,type,ptr,size,flags);
      }

      void ObjectArray::commitParameters()
      {
        helium::ObjectArray::commitParameters();
        forwardParameters(this);
      }

      void ObjectArray::unmap()
      {
        helium::ObjectArray::unmap();
        uploadToChildren();
      }

      void ObjectArray::uploadToChildren()
      {
        const size_t numHandles = totalCapacity();
        helium::BaseObject *const *handles
          = (helium::BaseObject *const *)data();
        for (int slot=0;slot<(int)children.size();slot++) {
          ANARIDevice dev = device->childDevice(slot);
          ANARIArray child = (ANARIArray)children[slot];
          ANARIObject *childHandles = (ANARIObject *)anariMapArray(dev,child);
          for (size_t i=0;i<numHandles;i++)
            childHandles[i] = childOf(handles[i],slot);
          anariUnmapArray(dev,child);
        }
      }

    }
  }
}
