// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "helium/BaseDevice.h"
#include "anari/BaseDevice.h"
#include <vector>

namespace BARNEY_NS {
  namespace anari {
    namespace autoReplicate {

      /*! an anari device that uses multiple GPUs by "tethering" one
          regular barney device per GPU (each of which only ever uses
          a single GPU), and replicating every object the app creates
          on this device onto each of those per-GPU devices.

          Like captua::Device, this device itself only "captures" the
          app's objects and their parameters (through helium); every
          captured object owns one "child" object per GPU, and at
          (deferred) commit time forwards its full set of parameters
          to those children - with object-valued parameters translated
          to the respective child objects on the same GPU. Rendering a
          frame renders each GPU's child frame (in slot order; the
          tethered barney devices then render all slots together), and
          mapping a frame maps the first GPU's child frame. */
      struct Device : public BARNEY_LIBRARY_NAME::BarneyBaseDevice
      {
        Device(ANARILibrary library, const std::string &subType = "autoReplicate");
        ~Device() override;

        // Data Arrays ////////////////////////////////////////////////////

        ANARIArray1D newArray1D(const void *appMemory,
                                ANARIMemoryDeleter deleter,
                                const void *userdata,
                                ANARIDataType,
                                uint64_t numItems1) override;

        ANARIArray2D newArray2D(const void *appMemory,
                                ANARIMemoryDeleter deleter,
                                const void *userdata,
                                ANARIDataType,
                                uint64_t numItems1,
                                uint64_t numItems2) override;

        ANARIArray3D newArray3D(const void *appMemory,
                                ANARIMemoryDeleter deleter,
                                const void *userdata,
                                ANARIDataType,
                                uint64_t numItems1,
                                uint64_t numItems2,
                                uint64_t numItems3) override;

        // Renderable Objects /////////////////////////////////////////////

        ANARILight newLight(const char *type) override;
        ANARICamera newCamera(const char *type) override;
        ANARIGeometry newGeometry(const char *type) override;
        ANARISpatialField newSpatialField(const char *type) override;
        ANARISurface newSurface() override;
        ANARIVolume newVolume(const char *type) override;

        // Surface Meta-Data //////////////////////////////////////////////

        ANARIMaterial newMaterial(const char *type) override;
        ANARISampler newSampler(const char *type) override;

        // Instancing /////////////////////////////////////////////////////

        ANARIGroup newGroup() override;
        ANARIInstance newInstance(const char *type) override;

        // Top-level Worlds ///////////////////////////////////////////////

        ANARIWorld newWorld() override;

        // Query functions ////////////////////////////////////////////////

        const char **getObjectSubtypes(ANARIDataType objectType) override;
        const void *getObjectInfo(ANARIDataType objectType,
                                  const char *objectSubtype,
                                  const char *infoName,
                                  ANARIDataType infoType) override;
        const void *getParameterInfo(ANARIDataType objectType,
                                     const char *objectSubtype,
                                     const char *parameterName,
                                     ANARIDataType parameterType,
                                     const char *infoName,
                                     ANARIDataType infoType) override;

        // FrameBuffer Manipulation ///////////////////////////////////////

        ANARIFrame newFrame() override;

        // Frame Rendering ////////////////////////////////////////////////

        ANARIRenderer newRenderer(const char *type) override;

        const char **extensions() override;

        // ----------------------------------------------------------------
        // multi-gpu specific
        // ----------------------------------------------------------------

        /*! number of GPUs (ie, of tethered per-GPU child devices) this
            device uses; creates the child devices if required */
        int numGPUs();

        /*! the per-GPU child device for the given slot; creates the
            child devices if required */
        ANARIDevice childDevice(int slot);

        /*! creates, on each GPU's child device, a child object of
            given type and subtype, and returns them */
        std::vector<ANARIObject> newChildObjects(ANARIDataType type,
                                                 const char *subtype);

        helium::BaseGlobalDeviceState *state() const
        { return m_state.get(); }

      protected:
        void deviceCommitParameters() override;
        int deviceGetProperty(const char *name,
                              ANARIDataType type,
                              void *mem,
                              uint64_t size,
                              uint32_t flags) override;

      private:
        /*! creates and tethers the per-GPU child devices, if not
            already done */
        void createChildDevices();

        ANARILibrary const library;

        /*! number of GPUs to use; -1 means 'all that are present' */
        int m_numGPUsRequested = -1;

        /*! the per-GPU child devices, indexed by slot */
        std::vector<ANARIDevice> m_childDevices;
      };

    }
  }
}
