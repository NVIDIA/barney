// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/globalTrace/RQSLocal.h"
#include "native/render/RayQueue.h"

namespace BARNEY_NS {
  namespace native {

    RQSLocal::RQSLocal(Context *context)
      : RQSBase(context)
    {
      for (auto gd : context->topo->allDevices)
        assert(gd.worker == 0);
    }

    void RQSLocal::forwardRays(bool needHitIDs)
    {
      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        const PLD &src = *getPLD(device);
        auto dstDevice = context->devices[src.sendPartner->local];
        PLD &dst = *getPLD(dstDevice);
        const int count = src.numRays;

        dst.numRecv = count;
        device->rtc->copyAsync(dstDevice->rayQueue->emitRays,
                               src.rays,count*sizeof(Ray));
        device->rtc->copyAsync(dst.recvHits.data,src.hits.data,
                               size_t(count)*src.hits.stride);
        if (needHitIDs)
          device->rtc->copyAsync(dst.recvHitIDs,src.hitIDs,
                                 count*sizeof(HitIDs));
      }

      for (auto device : context->devices)
        device->sync();
    }
  
  }
}

