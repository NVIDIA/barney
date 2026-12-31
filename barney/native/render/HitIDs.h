// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/common/math.h"

namespace BARNEY_NS {
  namespace native {
    
    /*! the IDs of whatever a ray has hit, for those rays that write
      the frame buffer's ID and/or motion channels (see
      MergedRay::writesAuxChannels). These always describe the same
      surface or volume as the ray's hit; in particular, that hit's
      distance is also what decides which one is closest if a ray got
      traced on multiple devices.

      This is kept separate from Hits because it is rarely needed: it
      only gets written (and sent over the network) in waves where any
      ray, on any rank, needs it. All other rays in such waves have
      undefined hit IDs. */
    struct HitIDs {
      int primID = -1;
      int instID = -1;
      int objID  = -1;
    };

  }
} // ::BARNEY_NS
