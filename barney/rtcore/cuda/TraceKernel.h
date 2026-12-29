// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/cudaCommon/Device.h"

namespace BARNEY_NS {
  namespace rtc {
    
    struct Device;

    /*! d_lpData is the device copy of the launch params, h_lpData the
        host copy (which is what the launch function uses to figure out
        which kernel(s) to run) */
    typedef void (*TraceLaunchFct)(Device *device, vec2i dims,
                                   const void *d_lpData,
                                   const void *h_lpData);
    
    struct TraceKernel2D {
      TraceKernel2D(Device *device,
                    size_t sizeOfLP,
                    TraceLaunchFct traceLaunchFct);
      ~TraceKernel2D();
      void launch(vec2i launchDims,
                  const void *kernelData);
      
      Device        *const device;
      TraceLaunchFct const traceLaunchFct;
      size_t         const sizeOfLP;
      void          *d_lpData = 0;
    };

  }
}

#define RTC_IMPORT_TRACE2D(fileNameBase,name,sizeOfLP)          \
  void rtc_cuda_launch_##name(rtc::Device *device,              \
                              vec2i dims,                       \
                              const void *d_lpData,             \
                              const void *h_lpData);            \
                                                                \
  rtc::TraceKernel2D *createTrace_##name(rtc::Device *device)   \
  {                                                             \
    return new rtc::TraceKernel2D                               \
      (device,sizeOfLP,rtc_cuda_launch_##name);                 \
  }                                                             \
    
