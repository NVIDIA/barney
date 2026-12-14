// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "anari/autoReplicate/Object.h"
#include <helium/array/Array1D.h>
#include <helium/array/Array2D.h>
#include <helium/array/Array3D.h>
#include <helium/array/ObjectArray.h>

namespace BARNEY_NS {
  namespace anari {
    namespace autoReplicate {

      /*! a (non-object) data array on an autoReplicate device. each GPU gets
          a (device-managed) copy of this array of the same capacity;
          the array's content gets copied into those whenever the app
          creates the array with app memory, or unmaps it */
      template<typename HeliumArray, typename MemoryDescriptor>
      struct DataArray : public HeliumArray, public Proxy
      {
        DataArray(Device *device,
                  const MemoryDescriptor &md,
                  std::vector<ANARIObject> children);

        bool getProperty(const std::string_view &name,
                         ANARIDataType type,
                         void *ptr,
                         uint64_t size,
                         uint32_t flags) override;
        void commitParameters() override;
        void unmap() override;

        /*! copies this array's content into each GPU's child array */
        void uploadToChildren();
      };

      using Array1D = DataArray<helium::Array1D,helium::Array1DMemoryDescriptor>;
      using Array2D = DataArray<helium::Array2D,helium::Array2DMemoryDescriptor>;
      using Array3D = DataArray<helium::Array3D,helium::Array3DMemoryDescriptor>;

      /*! an array of objects on an autoReplicate device. each GPU gets an
          array of the same capacity, whose handles are the respective
          GPU's child objects of the handles in this array */
      struct ObjectArray : public helium::ObjectArray, public Proxy
      {
        ObjectArray(Device *device,
                    const helium::Array1DMemoryDescriptor &md,
                    std::vector<ANARIObject> children);

        bool getProperty(const std::string_view &name,
                         ANARIDataType type,
                         void *ptr,
                         uint64_t size,
                         uint32_t flags) override;
        void commitParameters() override;
        void unmap() override;

        /*! writes the per-GPU child handles of this array's handles
            into each GPU's child array */
        void uploadToChildren();
      };

    }
  }
}
