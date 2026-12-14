// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/common/math.h"
#include "native/light/Light.h"

namespace BARNEY_NS {
  namespace native {

    /*! a spot light (ANARI 'spot'), or a ring light (ANARI 'ring'),
        which is a spot light whose emitter is a disk or annulus
        perpendicular to the spot's axis, emitting like a Lambertian
        surface into the front hemisphere.

        Both have a cone of half angle openingAngle/2 around the axis;
        the last falloffAngle of that cone smoothly fades to zero
        (1-smoothstep in the angle). A ring with radius 0 is a point
        emitter with the ring's (cosine-weighted) profile. */
    struct SpotLight : public Light {
      struct DD : public Light::DD {
        /*! fraction of light (0..1) emitted at an angle with the
            given cosine to the axis, from the cone falloff */
        inline __rtc_both float coneWeight(float cosTheta) const
        {
          const float theta = acosf(fminf(1.f, fmaxf(-1.f, cosTheta)));
          if (!(theta < coneAngle)) return 0.f;
          if (theta <= softAngle) return 1.f;
          const float t = (theta - softAngle) / (coneAngle - softAngle);
          return 1.f - t * t * (3.f - 2.f * t);
        }

        /*! (world-space) center of the spot or ring */
        vec3f position;
        /*! unit (world-space) axis the light points along */
        vec3f axis;
        /*! (world-space) in-plane frame vectors of the ring, scaled
            to the ring's outer radius; only used if area > 0 */
        vec3f du, dv;
        /*! for a point emitter (spot, or ring of radius 0): the
            intensity along the axis, in W/sr. For a ring with area:
            its radiance along the axis, in W/sr/m^2 */
        float emission;
        /*! half opening angle of the cone, in radians */
        float coneAngle;
        /*! angle (radians) up to which the cone has full intensity */
        float softAngle;
        /*! (innerRadius/radius)^2: lower bound of the radial sample */
        float innerFrac2;
        /*! world-space area of the ring; 0 for a point emitter */
        float area;
        /*! true for a ring: emission falls off with the cosine to the
            axis (Lambertian), and nothing goes into the back */
        bool lambertian;
      };

      typedef std::shared_ptr<SpotLight> SP;
      SpotLight(Device *device, bool isRing)
        : Light(device), isRing(isRing)
      {}

      DD getDD(const affine3f &instanceXfm) const;

      std::string toString() const override
      { return isRing ? "RingLight" : "SpotLight"; }

      // ------------------------------------------------------------------
      /*! @{ parameter set/commit interface */
      bool set1f(const std::string &member, const float &value) override;
      bool set3f(const std::string &member, const vec3f &value) override;
      /*! @} */
      // ------------------------------------------------------------------

      const bool isRing;

      vec3f position     = vec3f(0.f, 0.f, 0.f);
      vec3f direction    = vec3f(0.f, 0.f, -1.f);
      float openingAngle = ONE_PI;
      float falloffAngle = 0.1f;
      float radius       = 0.f;
      float innerRadius  = 0.f;
      /*! of these, the first one that is not NAN determines the
          brightness (intensity first, then power, then radiance); if
          none is set, intensity is 1. radiance only applies to rings
          with a radius */
      float intensity    = NAN;
      float power        = NAN;
      float radiance     = NAN;
    };

  }
}
