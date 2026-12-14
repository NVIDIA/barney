// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "SpotLight.h"

namespace BARNEY_NS {
  namespace native {

    /*! integrates weight(theta) over the solid angle of directions up
        to maxTheta from the axis */
    template<typename Weight>
    static float integrateOverCone(const Weight &weight, float maxTheta)
    {
      const int N = 1024;
      const float dTheta = maxTheta / N;
      float sum = 0.f;
      for (int i = 0; i < N; i++) {
        const float theta = (i + .5f) * dTheta;
        sum += weight(theta) * sinf(theta);
      }
      return TWO_PI * sum * dTheta;
    }

    SpotLight::DD SpotLight::getDD(const affine3f &instanceXfm) const
    {
      DD dd;
      dd.color = color;
      dd.position = xfmPoint(instanceXfm, position);
      const vec3f localAxis
        = length(direction) > 0.f ? normalize(direction) : vec3f(0.f, 0.f, -1.f);
      vec3f axis = xfmNormal(instanceXfm.l, localAxis);
      // keep the emitting side following the (forward-)transformed
      // direction, even for mirroring transforms
      if (dot(axis, xfmVector(instanceXfm, localAxis)) < 0.f)
        axis = -axis;
      dd.axis = normalize(axis);

      const float halfOpening
        = fminf(fmaxf(.5f * openingAngle, 0.f), ONE_PI);
      dd.coneAngle = halfOpening;
      dd.softAngle
        = halfOpening - fminf(fmaxf(falloffAngle, 0.f), halfOpening);
      dd.lambertian = isRing;

      const float R = isRing ? fmaxf(radius, 0.f) : 0.f;
      const float r = fminf(fmaxf(innerRadius, 0.f), R);
      const float localArea = ONE_PI * (R * R - r * r);

      // the intensity along the axis, in W/sr
      float axisIntensity = 1.f;
      if (!isnan(intensity))
        axisIntensity = intensity;
      else if (!isnan(power)) {
        // the power is the intensity profile integrated over all
        // directions it emits into
        auto profile = [&](float theta) {
          return dd.coneWeight(cosf(theta))
            * (isRing ? fmaxf(cosf(theta), 0.f) : 1.f);
        };
        const float W = integrateOverCone
          (profile, isRing ? fminf(halfOpening, .5f * ONE_PI) : halfOpening);
        axisIntensity = W > 0.f ? power / W : 0.f;
      } else if (!isnan(radiance))
        // radiance only means something for a ring with an area
        axisIntensity = localArea > 0.f ? radiance * localArea : 0.f;
      axisIntensity = fmaxf(axisIntensity, 0.f);

      if (localArea > 0.f) {
        // build an in-plane frame for the ring, and transform it
        const vec3f u
          = normalize(fabsf(localAxis.x) < .9f
                      ? cross(localAxis, vec3f(1.f, 0.f, 0.f))
                      : cross(localAxis, vec3f(0.f, 1.f, 0.f)));
        const vec3f v = cross(localAxis, u);
        dd.du = xfmVector(instanceXfm, R * u);
        dd.dv = xfmVector(instanceXfm, R * v);
        dd.innerFrac2 = (r * r) / (R * R);
        dd.area = ONE_PI * length(cross(dd.du, dd.dv)) * (1.f - dd.innerFrac2);
        // radiance of the ring's surface, as seen along the axis
        dd.emission = axisIntensity / localArea;
      } else {
        dd.du = dd.dv = vec3f(0.f);
        dd.innerFrac2 = 0.f;
        dd.area = 0.f;
        dd.emission = axisIntensity;
      }
      return dd;
    }

    bool SpotLight::set1f(const std::string &member, const float &value)
    {
      if (Light::set1f(member, value))
        return true;
      if (member == "openingAngle") { openingAngle = value; return true; }
      if (member == "falloffAngle") { falloffAngle = value; return true; }
      if (member == "intensity")    { intensity    = value; return true; }
      if (member == "power")        { power        = value; return true; }
      if (isRing) {
        if (member == "radius")      { radius      = value; return true; }
        if (member == "innerRadius") { innerRadius = value; return true; }
        if (member == "radiance")    { radiance    = value; return true; }
      }
      return false;
    }

    bool SpotLight::set3f(const std::string &member, const vec3f &value)
    {
      if (Light::set3f(member, value))
        return true;
      if (member == "position")  { position  = value; return true; }
      if (member == "direction") { direction = value; return true; }
      return false;
    }

  }
}
