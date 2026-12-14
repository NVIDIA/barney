// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anari/autoReplicate/Frame.h"

namespace BARNEY_NS {
  namespace anari {
    namespace autoReplicate {

      Frame::Frame(Device *device)
        : helium::BaseFrame(device->state()),
          Proxy(device,device->newChildObjects(ANARI_FRAME,nullptr))
      {}

      bool Frame::getProperty(const std::string_view &name,
                              ANARIDataType type,
                              void *ptr,
                              uint64_t size,
                              uint32_t flags)
      {
        return forwardGetProperty(name,type,ptr,size,flags);
      }

      void Frame::commitParameters()
      {
        forwardParameters(this);
      }

      void Frame::renderFrame()
      {
        deviceState()->commitBuffer.flush();
        /* slot 0 has to be first: the tethered barney devices start a
           (deferred) render on slot 0's call, and only actually
           render once every slot has called it */
        for (int slot=0;slot<(int)children.size();slot++)
          anariRenderFrame(device->childDevice(slot),
                           (ANARIFrame)children[slot]);
      }

      void *Frame::map(std::string_view channel,
                       uint32_t *width,
                       uint32_t *height,
                       ANARIDataType *pixelType)
      {
        deviceState()->commitBuffer.flush();
        const std::string channelString(channel);
        return (void *)anariMapFrame(device->childDevice(0),
                                     (ANARIFrame)children[0],
                                     channelString.c_str(),
                                     width,height,pixelType);
      }

      void Frame::unmap(std::string_view channel)
      {
        const std::string channelString(channel);
        anariUnmapFrame(device->childDevice(0),
                        (ANARIFrame)children[0],
                        channelString.c_str());
      }

      int Frame::frameReady(ANARIWaitMask m)
      {
        int ready = 1;
        for (int slot=0;slot<(int)children.size();slot++)
          if (!anariFrameReady(device->childDevice(slot),
                               (ANARIFrame)children[slot],m))
            ready = 0;
        return ready;
      }

      void Frame::discard()
      {
        for (int slot=0;slot<(int)children.size();slot++)
          anariDiscardFrame(device->childDevice(slot),
                            (ANARIFrame)children[slot]);
      }

    }
  }
}
