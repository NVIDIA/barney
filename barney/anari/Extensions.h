// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "barneyDeviceConfig.h"
#include <string_view>
#include <vector>

namespace BARNEY_NS {
  namespace anari {

    /*! helpers for the devices' extensions() lists. Each device class
        builds its own list once (in a function-local static in its
        extensions() method), starting from these: BarneyDevice adds
        what a regular barney device on this backend supports,
        BarneyMPIDevice adds KHR_DATA_PARALLEL_MPI on top of that, and
        the autoReplicate device builds its own list from
        commonExtensions(). */

    /*! true if this is a CUDA-based backend (cuda or optix) */
    constexpr bool backendIsCUDA
      = std::string_view(BARNEY_BACKEND_STRING) == "cuda"
      || std::string_view(BARNEY_BACKEND_STRING) == "optix";

    /*! the extensions that every barney device on every backend
        supports, without a terminating nullptr. NOTE: every device's
        list has to start with exactly this list, in this order (see
        Extensions.cpp) */
    std::vector<const char *> commonExtensions();

    /*! returns the given list with a nullptr appended, the way anari
        expects a string list */
    std::vector<const char *> nullTerminated(std::vector<const char *> list);

  }
}
