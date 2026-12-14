// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "anari/autoReplicate/Object.h"
#include "helium/BaseFrame.h"

namespace BARNEY_NS {
  namespace anari {
    namespace autoReplicate {

      /*! a frame on an autoReplicate device. rendering renders each GPU's
          child frame, in slot order (the tethered barney devices
          defer the actual render until the last slot's render call,
          and then render all slots together); the frame's content
          lives in the first GPU's child frame */
      struct Frame : public helium::BaseFrame, public Proxy
      {
        Frame(Device *device);

        bool isValid() const override { return true; }
        bool getProperty(const std::string_view &name,
                         ANARIDataType type,
                         void *ptr,
                         uint64_t size,
                         uint32_t flags) override;
        void commitParameters() override;
        void finalize() override {}

        void renderFrame() override;
        void *map(std::string_view channel,
                  uint32_t *width,
                  uint32_t *height,
                  ANARIDataType *pixelType) override;
        void unmap(std::string_view channel) override;
        int frameReady(ANARIWaitMask m) override;
        void discard() override;
      };

    }
  }
}
