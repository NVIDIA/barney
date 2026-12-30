// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/Object.h"
#include "native/render/HitAttributes.h"
#include "native/render/Sampler.h"
#include "native/render/MaterialRegistry.h"

namespace BARNEY_NS {
  namespace native {

    enum class AlphaMode : int { Opaque = 0, Mask, Blend };

    // struct LDGContext;
    struct DeviceMaterial;
    
    struct PossiblyMappedParameter {
      typedef enum { INVALID=0, VALUE, ATTRIBUTE, SAMPLER } Type;

      PossiblyMappedParameter() = default;
      PossiblyMappedParameter(const vec3f v)
      { type = VALUE; value = vec4f(v.x,v.y,v.z,1.f); }
      PossiblyMappedParameter(float v)
      { type = VALUE; value = vec4f(v,0.f,0.f,1.f); }
      
      struct DD {
#if RTC_DEVICE_CODE
        inline __rtc_device
        vec4f eval(const HitAttributes &hitData,
                    const Sampler::DD *samplers,
                    bool dbg=false) const;
#endif
        Type type;
        union {
          rtc::float4          value;
          HitAttributes::Which attribute;
          int                  samplerID;
        };
      };

      void set(const float &v);
      void set(const vec3f &v);
      void set(const vec4f &v);
      void set(Sampler::SP sampler);
      void set(const std::string &attributeName);
      
      DD getDD();
      
      Type type = VALUE;
      Sampler::SP          sampler;
      HitAttributes::Which attribute;
      vec4f               value { 0.f, 0.f, 0.f, 1.f };

      bool isConstantScalar(float v) const
      { return type == VALUE && value.x == v; }
      bool isConstantColor(vec3f v) const
      {
        return type == VALUE
          && value.x == v.x && value.y == v.y && value.z == v.z;
      }
      bool isConstantAlpha(float a) const
      { return type == VALUE && value.w == a; }
    };

    /*! barney 'virtual' material implementation that takes anari-like
      material paramters, and then builder device materials to be put
      into the device geometries */
    struct HostMaterial : public Object {
      typedef std::shared_ptr<HostMaterial> SP;

      /*! pretty-printer for printf-debugging */
      std::string toString() const override { return "<Material>"; }

      /*! device-data, as a union of _all_ possible device-side
        materials; we have to use a union here because no matter what
        virtual barney::Material gets created on the host, we have to
        have a single struct we put into the OWLGeom/SBT entry, else
        we'd have to have different OWLGeom type for different
        materials .... and possibly even change the actual OWLGeom
        (and even worse, its type) if the assigned material's type
        changes */

      HostMaterial(Device *device);
      ~HostMaterial() override;

      // ------------------------------------------------------------------
      /*! @{ parameter set/commit interface */
      void commit() override;
      bool setString(const std::string &member,
                     const std::string &value) override;
      bool set1f(const std::string &member, const float &value) override;
      bool set1i(const std::string &member, const int &value) override;
      /*! @} */
      // ------------------------------------------------------------------
      static HostMaterial::SP create(Device *device,
                                     const std::string &type);
    
      virtual DeviceMaterial getDD() = 0;

      void packCoverage(DeviceMaterial &dd, bool opacityIdenticallyOne) const;

      /*! whether the device material's coverage() is always 1, ie,
          whether no hit on it ever gets rejected or blended. */
      bool isOpaque() const { return packedAlphaMode == AlphaMode::Opaque; }
      
      /*! the alpha mode that packCoverage() last put into the device
          material; materials that never call it are opaque */
      mutable AlphaMode packedAlphaMode = AlphaMode::Opaque;

      /*! which HitFeatures hits on this material can need, as of the
          last getDD() */
      uint32_t hitFeatures = 0;

      bool alphaModeSet = false;
      bool alphaCutoffSet = false;
      // Only consulted when alphaModeSet is true (see packCoverage).
      AlphaMode alphaMode = AlphaMode::Opaque;
      float alphaCutoff = 0.5f;

      /*! this material's index in the device list of all DeviceMaterials */
      const int materialID;

      bool hasBeenCommittedAtLeastOnce = false;
      // DevGroup::SP const devices;
      
      // keep reference to material library, so it cannot die before
      // all materials are dead
      const MaterialRegistry::SP materialRegistry;
    };

#if RTC_DEVICE_CODE
    inline __rtc_device
    vec4f PossiblyMappedParameter::DD::eval(const HitAttributes &hitData,
                                            const Sampler::DD *samplers,
                                            bool dbg) const
    {
      if (type == VALUE) {
        return isnan(value.x) ? vec4f(0.f,0.f,0.f,1.f) : rtc::load(value);
      }
      if (type == ATTRIBUTE) {
        return hitData.get(attribute,dbg);
      } 
      if (type == SAMPLER) {
        return samplers[samplerID].eval(hitData,dbg);
      }
      return vec4f(0.f,0.f,0.f,1.f);
    }
#endif
    
  }
}
