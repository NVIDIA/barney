// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anari/light/Light.h"
#include "anari/light/Directional.h"
#include "anari/light/HDRI.h"
#include "anari/light/Point.h"
#include "anari/light/Quad.h"
#include "anari/light/Spot.h"

namespace BARNEY_NS {
  namespace anari {

  Light::Light(BarneyGlobalState *s) : Object(ANARI_LIGHT, s) {}

  Light::~Light()
  {
    BANARI_TRACK_LEAKS(std::cout << "#banari: ~Light deconstructing"
                       << std::endl);
    if (m_bnLight)
      bnRelease(m_bnLight);
    m_bnLight = nullptr;
  }

  Light *Light::createInstance(std::string_view subtype, BarneyGlobalState *s)
  {
    if (subtype == "directional")
      return new Directional(s);
    if (subtype == "hdri")
      return new HDRILight(s);
    if (subtype == "point")
      return new PointLight(s);
    if (subtype == "quad")
      return new QuadLight(s);
    if (subtype == "spot")
      return new SpotLight(s, /*isRing*/false);
    if (subtype == "ring")
      return new SpotLight(s, /*isRing*/true);
    else
      return (Light *)new UnknownObject(ANARI_LIGHT, subtype, s);
  }

  void Light::markFinalized()
  {
    deviceState()->markStructuralSceneChanged();
    Object::markFinalized();
  }

  void Light::commitParameters()
  {
    m_color = getParam<math::float3>("color", math::float3(1.f, 1.f, 1.f));
  }

  void Light::finalize()
  {
    setBarneyParameters();
  }

  BNLight Light::getBarneyLight()
  {
    int slot = deviceState()->slot;
    auto context = deviceState()->tether->context;

    if (!m_bnLight)
      m_bnLight = bnLightCreate(context, slot, bnSubtype());
    setBarneyParameters();
    return m_bnLight;
  }

}
} // namespace BANARI_NS

BARNEY_ANARI_TYPEFOR_DEFINITION(BARNEY_NS::anari::Light *);
