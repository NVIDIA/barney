// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anari/Extensions.h"

namespace BARNEY_NS {
  namespace anari {

    std::vector<const char *> commonExtensions()
    {
      /* NOTE: this has to be exactly the list, and in exactly the
         order, that generate_queries.py emits for
         json/barney_device.json, and every device's list has to start
         with it: the generated queries' sourceExtension info (as
         ANARI_INT32) is an index into that list.
         scripts/generate_anari_queries.py checks this. */
      return {
        "ANARI_KHR_SAMPLER_IMAGE1D",
        "ANARI_KHR_SAMPLER_IMAGE2D",
        "ANARI_KHR_SAMPLER_IMAGE3D",
        "ANARI_KHR_CAMERA_PERSPECTIVE",
        "ANARI_KHR_CAMERA_ORTHOGRAPHIC",
        "ANARI_KHR_GEOMETRY_CONE",
        "ANARI_KHR_GEOMETRY_CYLINDER",
        "ANARI_KHR_GEOMETRY_CURVE",
        "ANARI_KHR_GEOMETRY_QUAD",
        "ANARI_KHR_GEOMETRY_SPHERE",
        "ANARI_KHR_GEOMETRY_TRIANGLE",
        "ANARI_KHR_INSTANCE_TRANSFORM",
        "ANARI_KHR_LIGHT_DIRECTIONAL",
        "ANARI_KHR_LIGHT_HDRI",
        "ANARI_KHR_LIGHT_POINT",
        "ANARI_KHR_LIGHT_SPOT",
        "ANARI_KHR_LIGHT_RING",
        "ANARI_KHR_MATERIAL_MATTE",
        "ANARI_KHR_MATERIAL_PHYSICALLY_BASED",
        "ANARI_KHR_SAMPLER_TRANSFORM",
        "ANARI_KHR_SPATIAL_FIELD_STRUCTURED_REGULAR",
        "ANARI_KHR_SPATIAL_FIELD_UNSTRUCTURED",
        "ANARI_KHR_VOLUME_TRANSFER_FUNCTION1D",
        "ANARI_KHR_CAMERA_DEPTH_OF_FIELD",
        "ANARI_KHR_DEVICE_SYNCHRONIZATION",
        "ANARI_KHR_FRAME_ACCUMULATION",
        "ANARI_KHR_FRAME_CHANNEL_PRIMITIVE_ID",
        "ANARI_KHR_FRAME_CHANNEL_OBJECT_ID",
        "ANARI_KHR_FRAME_CHANNEL_INSTANCE_ID",
        "ANARI_KHR_FRAME_CHANNEL_NORMAL",
        "ANARI_KHR_RENDERER_AMBIENT_LIGHT",
        "ANARI_KHR_RENDERER_BACKGROUND_COLOR",
        "ANARI_KHR_RENDERER_BACKGROUND_IMAGE",
        "ANARI_KHR_SAMPLER_IMAGExD_CLAMP_TO_BORDER",
        "ANARI_KHR_CAMERA_OMNIDIRECTIONAL",
        "ANARI_KHR_GEOMETRY_ISOSURFACE",
        "ANARI_KHR_LIGHT_QUAD",
        "ANARI_KHR_RENDERER_DENOISE",
        "ANARI_KHR_SAMPLER_PRIMITIVE",
        "ANARI_KHR_SPATIAL_FIELD_NANOVDB",
        "ANARI_BN_FRAME_CHANNEL_MOTION",
        "ANARI_BN_SPATIAL_FIELD_BLOCK_STRUCTURED",
        "ANARI_BN_VOLUME_PRINCIPLED",
        "ANARI_BN_VOLUME_TRANSFER_FUNCTION1D",
        "ANARI_VISRTX_SPATIAL_FIELD_REGION_OF_INTEREST",
      };
    }

    std::vector<const char *> nullTerminated(std::vector<const char *> list)
    {
      list.push_back(nullptr);
      return list;
    }

  }
}
