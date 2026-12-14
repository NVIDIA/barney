// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anari/light/Spot.h"

namespace BARNEY_NS {
  namespace anari {

    SpotLight::SpotLight(BarneyGlobalState *s, bool isRing)
      : Light(s), m_isRing(isRing)
    {}

    void SpotLight::commitParameters()
    {
      Light::commitParameters();
      m_position = getParam<math::float3>("position", math::float3(0.f, 0.f, 0.f));
      m_direction = getParam<math::float3>("direction", math::float3(0.f, 0.f, -1.f));
      m_openingAngle = getParam<float>("openingAngle", M_PI);
      m_falloffAngle = getParam<float>("falloffAngle", 0.1f);
      m_intensity = getParam<float>("intensity", NAN);
      m_power = getParam<float>("power", NAN);
      if (m_isRing) {
        m_radius = getParam<float>("radius", 0.f);
        m_innerRadius = getParam<float>("innerRadius", 0.f);
        m_radiance = getParam<float>("radiance", NAN);
        if (hasParam("intensityDistribution"))
          reportMessage(ANARI_SEVERITY_WARNING,
                        "ring light: 'intensityDistribution' (and 'c0') "
                        "are not supported, and get ignored");
        if (m_radius > 0.f && m_innerRadius >= m_radius)
          reportMessage(ANARI_SEVERITY_WARNING,
                        "ring light: 'innerRadius' is not smaller than "
                        "'radius'; the ring emits nothing");
      }
    }

    const char *SpotLight::bnSubtype() const
    {
      return m_isRing ? "ring" : "spot";
    }

    void SpotLight::setBarneyParameters()
    {
      if (!m_bnLight)
        return;
      bnSetVec(m_bnLight, "color", m_color);
      bnSetVec(m_bnLight, "position", m_position);
      bnSetVec(m_bnLight, "direction", m_direction);
      bnSet1f(m_bnLight, "openingAngle", m_openingAngle);
      bnSet1f(m_bnLight, "falloffAngle", m_falloffAngle);
      bnSet1f(m_bnLight, "intensity", m_intensity);
      bnSet1f(m_bnLight, "power", m_power);
      if (m_isRing) {
        bnSet1f(m_bnLight, "radius", m_radius);
        bnSet1f(m_bnLight, "innerRadius", m_innerRadius);
        bnSet1f(m_bnLight, "radiance", m_radiance);
      }
      bnCommit(m_bnLight);
    }

  }
}
