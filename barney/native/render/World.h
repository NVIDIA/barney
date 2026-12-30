// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/DeviceGroup.h"
#include "native/Object.h"
#include "native/render/Sampler.h"
#include "native/render/DeviceWorld.h"
#include "native/render/WholeWaveIntersectKernel.h"

namespace BARNEY_NS {
  namespace native {

    // struct LDGContext;
    struct DeviceMaterial;
    struct HostMaterial;
    struct Group;
    struct Geometry;
    struct Volume;
    
    /*! the rendering/path racing related part of a model that describes
      global render settings like light sources, background, envmap,
      etc

      iw - TODO probably want to mege this into LDGContext; this
      already has per-LDG sampler registry etc, so could/should also
      keep this data, too
    */
    struct World : public Object {
      typedef std::shared_ptr<World> SP;

      using DD = DeviceWorld;
      struct {
        EnvMapLight::SP light;
        affine3f        xfm;
      } envMapLight;

      World(Device *device);
      virtual ~World();

      /*! pretty-printer for printf-debugging */
      std::string toString() const override
      { return "World{}"; }

      /*! (re-)builds the instance accel for the current instances */
      void build();

      void set(const std::vector<QuadLight::DD> &quadLights);
      void set(const std::vector<DirLight::DD> &dirLights);
      void set(const std::vector<PointLight::DD> &pointLights);
      void set(const std::vector<SpotLight::DD> &spotLights);
      void set(EnvMapLight::SP envMapLight, const affine3f &xfm);
      void setMotionDeltas(const std::vector<affine3f> &deltas);
      void setInstanceOrientations(const std::vector<affine3f> &transforms);

      void setInstances(Group **groups,
                        const affine3f *xfms,
                        int numInstances);
      void updateInstanceTransforms(const affine3f *xfms, int numInstances);
      void setInstanceAttributes(const std::string &which, const PODData::SP &data);
      void setInstanceMotionDeltas(const affine3f *deltas, int numInstances);
      void updateWorldLightsFromInstances();

      /*! iterate over all instanced groups, and create, for each
          whole-wave kernel attached to a group, a whole wave kernel
          instance with the proper transform */
      void updateWholeWaveInstances();
      void flattenInstancesForDevice(Device *device,
                                     std::vector<rtc::Group *> *rtcGroups,
                                     std::vector<affine3f> &rtcTransforms,
                                     std::vector<int> *inputInstIDs);

      struct {
        std::vector<std::shared_ptr<Group>> groups;
        std::vector<affine3f>  xfms;
        std::vector<int>       userIDs;
      } instances;
      /*! all (transform,kernel) pairs of whole-wave kernels from
          instanced groups; filled in by updateWholeWaveInstances() */
      std::vector<WholeWaveInstance> wholeWaveInstances;
      rtc::Group *instanceGroup = 0;
      /*! returns the instance accel, or 0 if this world has no
          instance group (eg, an empty data group on this rank) */
      rtc::AccelHandle getInstanceAccel()
      {
        if (!instanceGroup) return 0;
        return rtc::getAccelHandle(instanceGroup);
      }

      /*! whether all geometries in this world have opaque materials */
      bool allMaterialsOpaque() const;

      /*! which HitFeatures any hit in this world can need */
      uint32_t getHitFeatures() const;
      
      /*! all (different) geometries in the instanced groups, as of the
          last build() */
      std::vector<std::shared_ptr<Geometry>> uniqueGeoms;
      /*! same for volumes */
      std::vector<std::shared_ptr<Volume>>   uniqueVolumes;
      
#if BARNEY_GALAXY
      /*! set whenever this world's instance group (tlas) changes -
          ie, gets rebuilt, refit, or freed; the 'galaxy' global
          trace then has to re-exchange all ranks' world bounds. the
          galaxy code clears this once it has done that */
      bool  galaxy_dirty = true;
      /*! world-space bounds of all instances, computed from the
          instanced groups' bounds whenever the tlas changes.
          whole-wave instances are not (yet) included */
      box3f bounds;
      /*! recompute 'bounds' from the current instances, and mark the
          world as galaxy_dirty */
      void updateGalaxyBounds();
#endif

      PODData::SP instanceAttributes[5];
      PODData::SP instanceUserIDs;
      
      DD getDD();//Device *device);

      // struct PLD {
      struct {
        QuadLight::DD *quadLights = 0;
        int numQuadLights = 0;
        DirLight::DD *dirLights = 0;
        int numDirLights = 0;
        PointLight::DD *pointLights = 0;
        int numPointLights = 0;
        SpotLight::DD *spotLights = 0;
        int numSpotLights = 0;
        float *instanceOrientations = nullptr;
        affine3f *motionDeltas = 0;
        int numMotionDeltas = 0;
      } rtc;
      // };
      // PLD *getPLD(Device *device);
      
      // std::vector<PLD> perLogical;
      // DevGroup::SP const devices;
      // LDGContext *const ldgContext;
    };

  }
}
