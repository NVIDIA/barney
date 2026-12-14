// SPDX-FileCopyrightText: Copyright (c) 2025-2026NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/Object.h"
#include "native/render/WholeWaveIntersectKernel.h"
#include "native/render/HitAttributes.h"
#include "native/render/GeometryAttributes.h"
#include "native/material/HostMaterial.h"
#include "native/render/OptixGlobals.h"
#include "native/render/DeviceWorld.h"

namespace BARNEY_NS {
  namespace native {

    struct Group;
    
    struct CutPlanes {
      struct Plane { vec3f N; float d; };
      Plane *planes;
      int numPlanes;
      /*! number of the specified list of planes that a 3D point has to
        be on the "> 0" side of to be determined 'cut'. */
      int cutThreshold;
    };

    struct Geometry : public Object {
      typedef std::shared_ptr<Geometry> SP;

      struct DD {
        template<typename InterpolatePerVertex>
        inline __rtc_device
        void setHitAttributes(HitAttributes &hit,
                              const InterpolatePerVertex &interpolate,
                              const DeviceWorld &world,
                              bool dbg=false) const;

        GeometryAttributes::DD attributes;
        int userID;
        int materialID;
      };
    
      Geometry(Device *device);
      // Context *context,
      //          DevGroup::SP devices);
      virtual ~Geometry();

      static Geometry::SP create(Device *device,
                                 // Context *context,
                                 // DevGroup::SP devices,
                                 const std::string &type);
    
      /*! pretty-printer for printf-debugging */
      std::string toString() const override;

      /*! ask this geometry to build whatever owl geoms it needs to build */
      virtual void build() {}

      void setAttributesOn(Geometry::DD &dd);
        // ,
        //                    Device *device);
      void writeDD(Geometry::DD &dd);
      // ,
        //            Device *device);

      bool set1i(const std::string &member,
                 const int   &value) override;
      bool set1f(const std::string &member,
                 const float &value) override;
      bool set3f(const std::string &member,
                 const vec3f &value) override;
      bool set4f(const std::string &member,
                 const vec4f &value) override;
      bool setData(const std::string &member,
                   const Data::SP &value) override;
      bool setObject(const std::string &member,
                     const Object::SP &value) override;
    
      HostMaterial::SP getMaterial() const;
      void setMaterial(HostMaterial::SP);

      /*! @{ the different intersectable objects that this geometry
          creates during 'build' */
      // struct PLD {
      struct {
        std::vector<rtc::Geom *>  triangleGeoms;
        std::vector<rtc::Geom *>  userGeoms;
        std::vector<rtc::Group *> generatedGroups;
      } rtc;
      // };
      /*! a possible whole-wave kernel for this geom; this is not
          inside our own PLD, but can manage its own PLD by itself */
      WholeWaveIntersectKernel::SP wholeWaveKernel;
      /*! @} */
      
      // PLD *getPLD(Device *device);
      // std::vector<PLD> perLogical;
      // DevGroup::SP const devices;
    protected:
      HostMaterial::SP material;

      GeometryAttributes attributes;
      int userID = 0;
    };

    template<typename InterpolatePerVertex>
    inline __rtc_device
    void Geometry::DD::setHitAttributes(HitAttributes &hit,
                                        const InterpolatePerVertex &interpolate,
                                        const DeviceWorld &world,
                                        bool dbg) const
    {
      auto set = [&](vec4f &out,
                     const GeometryAttribute::DD &in,
                     const rtc::float4 *instanceAttribute,
                     bool dbg=false)
      {
        switch(in.scope) {
        case GeometryAttribute::INVALID:
          /* if the _geometry_ doesn't have an attribute set, it can
             still come from an instance */
          if (instanceAttribute)
            out = rtc::load(instanceAttribute[hit.instID]);
          else 
            /* nothing - leave default */
            ;
          break;
        case GeometryAttribute::CONSTANT:
          out = in.value;
          // out = rtc::load(in.value);
          break;
        case GeometryAttribute::PER_PRIM:
          out = in.fromArray.valueAt(hit.primID);
          break;
        case GeometryAttribute::PER_VERTEX:
          out = interpolate(in,/*faceVarying*/false);
          break; 
        case GeometryAttribute::FACE_VARYING:
          out = interpolate(in,/*faceVarying*/true);
          break; 
        }
      };
    
      for (int i=0;i<attributes.count;i++) {
        vec4f     &out = hit.attribute[i];
        const auto &in  = this->attributes.attribute[i];
        set(out,in,world.instanceAttributes[i]);
      }
      set(hit.color,this->attributes.colorAttribute,world.instanceAttributes[4],dbg);
      set(hit.objectNormal,this->attributes.normalAttribute,nullptr,dbg);
      set(hit.objectTangent,this->attributes.tangentAttribute,nullptr,dbg);
    }

  }
}
