// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "anari/light/Light.h"

namespace BARNEY_NS {
  namespace anari {

    /*! the 'spot' (KHR_LIGHT_SPOT) and 'ring' (KHR_LIGHT_RING) lights;
        a ring is a spot light whose emitter is a disk or annulus */
    struct SpotLight : public Light
    {
      SpotLight(BarneyGlobalState *s, bool isRing);

      void commitParameters() override;

    private:
      const char *bnSubtype() const override;
      void setBarneyParameters() override;

      const bool m_isRing;

      math::float3 m_position{0.f, 0.f, 0.f};
      math::float3 m_direction{0.f, 0.f, -1.f};
      float m_openingAngle = M_PI;
      float m_falloffAngle = 0.1f;
      /*! ring only */
      float m_radius = 0.f;
      float m_innerRadius = 0.f;

      /*! SPEC: of intensity (W/sr), power (W) and (ring only)
          radiance (W/sr/m^2), the first one that is set determines
          the brightness; NAN means 'not set' */
      float m_intensity = NAN;
      float m_power = NAN;
      float m_radiance = NAN;
    };

  }
}
