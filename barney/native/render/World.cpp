// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/render/World.h"
#include "native/Context.h"
#include "native/material/DeviceMaterial.h"
#include "native/material/HostMaterial.h"
#include "native/render/MaterialRegistry.h"
#include "native/render/SamplerRegistry.h"
#include "native/Group.h"
#include "native/light/Light.h"
#include "native/common/InstanceTransform.h"
#include <set>

namespace BARNEY_NS {
  namespace native {

    World::World(Device *device)
      : Object(device)
    {
      // perLogical.resize(devices->numLogical);
      // for (auto device : *devices) {
      //   SetActiveGPU forDuration(device);
      //   PLD *pld = getPLD(device);
      auto pld = &this->rtc;
      auto rtc = device->rtc;
      pld->quadLights = 0;
      pld->dirLights = 0;
      pld->pointLights = 0;
      pld->spotLights = 0;
    }
    
    World::~World()
    {
      auto pld = &this->rtc;
      // for (auto device : *devices) {
      //   SetActiveGPU forDuration(device);
      //   PLD *pld = getPLD(device);
        auto rtc = device->rtc;
        if (pld->quadLights)   rtc->freeMem(pld->quadLights);
        if (pld->dirLights)    rtc->freeMem(pld->dirLights);
        if (pld->pointLights)  rtc->freeMem(pld->pointLights);
        if (pld->spotLights)   rtc->freeMem(pld->spotLights);
        if (pld->motionDeltas) rtc->freeMem(pld->motionDeltas);
        if (pld->instanceOrientations) rtc->freeMem(pld->instanceOrientations);
        if (instanceGroup) rtc->freeGroup(instanceGroup);
      // }
    }

    // World::PLD *World::getPLD(Device *device)
    // {
    //   assert(device);
    //   assert(device->contextRank() >= 0);
    //   assert(device->contextRank() < perLogical.size());
    //   return &perLogical[device->contextRank()];
    // }
    
    World::DD World::getDD() 
    {
      auto pld = &this->rtc;
      // PLD *pld = getPLD(device);
      DD dd;
      dd.quadLights
        = (QuadLight::DD *)pld->quadLights;
      dd.numQuadLights = pld->numQuadLights;
      dd.dirLights
        = (DirLight::DD *)pld->dirLights;
      dd.numDirLights = pld->numDirLights;
      dd.pointLights
        = (PointLight::DD *)pld->pointLights;
      dd.numPointLights = pld->numPointLights;
      dd.spotLights
        = (SpotLight::DD *)pld->spotLights;
      dd.numSpotLights = pld->numSpotLights;
      dd.envMapLight
        = envMapLight.light
        ? envMapLight.light->getDD(envMapLight.xfm)
        : EnvMapLight::DD{};
      dd.rank            = device->context->myRank();
      dd.instanceOrientations = pld->instanceOrientations;
      dd.motionDeltas    = pld->motionDeltas;
      dd.numMotionDeltas = pld->numMotionDeltas;
      dd.samplers        = device->samplerRegistry->getDD();
      dd.materials       = device->materialRegistry->getDD();
      
      for (int i=0;i<5;i++)
        dd.instanceAttributes[i]
          = instanceAttributes[i]
          ? (const rtc::float4*)instanceAttributes[i]->getDD()
          : nullptr;
      return dd;
    }

    void World::set(const std::vector<QuadLight::DD> &quadLights)
    {
      // for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        auto pld = &this->rtc;//getPLD(device);
        auto rtc = device->rtc;
        rtc->freeMem(pld->quadLights);
        size_t numBytes = quadLights.size()*sizeof(quadLights[0]);
        pld->quadLights = (QuadLight::DD*)rtc->allocMem(numBytes);
        rtc->copy(pld->quadLights,quadLights.data(),numBytes);
        pld->numQuadLights = (int)quadLights.size();
      // }
    }
    
    void World::set(const std::vector<DirLight::DD> &dirLights)
    {
      // for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        // auto pld = getPLD(device);
        auto pld = &this->rtc;//getPLD(device);
        auto rtc = device->rtc;
        rtc->freeMem(pld->dirLights);
        size_t numBytes = dirLights.size()*sizeof(dirLights[0]);
        pld->dirLights = (DirLight::DD*)rtc->allocMem(numBytes);
        rtc->copy(pld->dirLights,dirLights.data(),numBytes);
        pld->numDirLights = (int)dirLights.size();
      // }
    }

    void World::set(const std::vector<PointLight::DD> &pointLights)
    {
      // for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        // auto pld = getPLD(device);
        auto pld = &this->rtc;//getPLD(device);
        auto rtc = device->rtc;
        rtc->freeMem(pld->pointLights);
        size_t numBytes = pointLights.size()*sizeof(pointLights[0]);
        pld->pointLights = (PointLight::DD*)rtc->allocMem(numBytes);
        rtc->copy(pld->pointLights,pointLights.data(),numBytes);
        pld->numPointLights = (int)pointLights.size();
      // }
    }

    void World::set(const std::vector<SpotLight::DD> &spotLights)
    {
      SetActiveGPU forDuration(device);
      auto pld = &this->rtc;
      auto rtc = device->rtc;
      rtc->freeMem(pld->spotLights);
      size_t numBytes = spotLights.size()*sizeof(spotLights[0]);
      pld->spotLights = (SpotLight::DD*)rtc->allocMem(numBytes);
      rtc->copy(pld->spotLights,spotLights.data(),numBytes);
      pld->numSpotLights = (int)spotLights.size();
    }

    void World::set(EnvMapLight::SP envMapLight, const affine3f &xfm)
    {
      this->envMapLight.light = envMapLight;
      this->envMapLight.xfm = xfm;
    }

    void World::setInstanceOrientations(const std::vector<affine3f> &transforms)
    {
      // ModelSlot validates the effective transforms before publishing them.
      std::vector<float> orientations;
      orientations.reserve(transforms.size());
      for (const auto &xfm : transforms)
        orientations.push_back(xfm.l.det() < 0.f ? -1.f : 1.f);
      
      // for (auto device : *devices) {
      SetActiveGPU forDuration(device);
      auto pld = &this->rtc;//getPLD(device);
      // auto pld = getPLD(device);
      auto rtc = device->rtc;
      if (pld->instanceOrientations) rtc->freeMem(pld->instanceOrientations);
      pld->instanceOrientations = nullptr;

      if (orientations.empty()) return;//continue;
      const size_t numBytes = orientations.size() * sizeof(float);
      pld->instanceOrientations = (float *)rtc->allocMem(numBytes);
      rtc->copy(pld->instanceOrientations, orientations.data(), numBytes);
      // }
    }

    void World::setMotionDeltas(const std::vector<affine3f> &deltas)
    {
      // for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        // auto pld = getPLD(device);
        auto pld = &this->rtc;//getPLD(device);
        auto rtc = device->rtc;
        if (pld->motionDeltas) rtc->freeMem(pld->motionDeltas);
        pld->motionDeltas = nullptr;
        pld->numMotionDeltas = 0;
        
        if (deltas.empty()) return;
        const size_t numBytes = deltas.size() * sizeof(affine3f);
        pld->motionDeltas = (affine3f *)rtc->allocMem(numBytes);
        rtc->copy(pld->motionDeltas, deltas.data(), numBytes);
        pld->numMotionDeltas = (int)deltas.size();
      // }
    }

    void World::setInstances(Group **groups,
                             const affine3f *xfms,
                             int numUserInstances)
    {
      for (int i=0;i<numUserInstances;i++)
        if (!usableInstanceTransform(xfms[i]))
          throw std::runtime_error("invalid instance transform: requires a finite inverse");
      instances.groups.resize(numUserInstances);
      instances.xfms.resize(numUserInstances);
      for (int i=0;i<numUserInstances;i++) {
        auto g = groups[i];
        instances.groups[i]
          = g
          ? g->shared_from_this()->as<Group>()
          : Group::SP{};
      }
      std::copy(xfms,xfms+numUserInstances,instances.xfms.data());
      setInstanceOrientations(instances.xfms);
      device->sbtDirty = true;
      if (instanceGroup) {
        device->rtc->freeGroup(instanceGroup);
        instanceGroup = 0;
      }
#if BARNEY_GALAXY
      updateGalaxyBounds();
#endif
    }

    void World::setInstanceAttributes(const std::string &which,
                                      const PODData::SP &data)
    {
      if (which == "instID")
        instanceUserIDs = data;
      else if (which == "attribute0")
        instanceAttributes[0] = data;
      else if (which == "attribute1")
        instanceAttributes[1] = data;
      else if (which == "attribute2")
        instanceAttributes[2] = data;
      else if (which == "attribute3")
        instanceAttributes[3] = data;
      else if (which == "attribute4" || which == "color")
        instanceAttributes[4] = data;
      else
        std::cout << "#barney: un-recognized instance attribute '" << which << "'" << std::endl;
    }

    void World::updateWorldLightsFromInstances()
    {
      std::vector<QuadLight::DD> quadLights;
      std::vector<DirLight::DD>  dirLights;
      std::vector<PointLight::DD> pointLights;
      std::vector<SpotLight::DD>  spotLights;
      std::pair<EnvMapLight::SP,affine3f> envLight;

      for (int i = 0; i < (int)instances.groups.size(); i++) {
        Group *group = instances.groups[i].get();
        if (!group || !group->lights)
          continue;
        for (auto &light : group->lights->items) {
          if (!light)
            continue;
          if (QuadLight::SP quadLight = light->as<QuadLight>()) {
            quadLights.push_back(quadLight->getDD(instances.xfms[i]));
            continue;
          }
          if (DirLight::SP dirLight = light->as<DirLight>()) {
            dirLights.push_back(dirLight->getDD(instances.xfms[i]));
            continue;
          }
          if (PointLight::SP pointLight = light->as<PointLight>()) {
            pointLights.push_back(pointLight->getDD(instances.xfms[i]));
            continue;
          }
          if (SpotLight::SP spotLight = light->as<SpotLight>()) {
            spotLights.push_back(spotLight->getDD(instances.xfms[i]));
            continue;
          }
          if (EnvMapLight::SP el = light->as<EnvMapLight>()) {
            envLight = {el, instances.xfms[i]};
            continue;
          }
          throw std::runtime_error("un-handled type of light!?");
        }
      }
      set(envLight.first, envLight.second);
      set(quadLights);
      set(dirLights);
      set(pointLights);
      set(spotLights);
    }

    /*! flattens the list of (user) instances into a list of rtc
        instances; note each Group can contain more than one rtc
        group, so there's not a one-to-one mapping between those */
    void World::flattenInstancesForDevice(Device *device,
                                          std::vector<rtc::Group *> *rtcGroups,
                                          std::vector<affine3f> &rtcTransforms,
                                          std::vector<int> *inputInstIDs)
    {
      for (int i = 0; i < (int)instances.groups.size(); i++) {
        Group *group = instances.groups[i].get();
        if (!group)
          continue;
        auto &groupRTC = group->rtc;

        auto append = [&](rtc::Group *rtcGroup) {
          if (!rtcGroup)
            return;
          if (rtcGroups)
            rtcGroups->push_back(rtcGroup);
          rtcTransforms.push_back(instances.xfms[i]);
          if (inputInstIDs)
            inputInstIDs->push_back(i);
        };

        append(groupRTC.userGeomGroup);
        append(groupRTC.volumeGeomsGroup);
        append(groupRTC.triangleGeomGroup);
        for (auto volumeGroup : groupRTC.volumeGroups)
          append(volumeGroup);
      }
    }

    void World::setInstanceMotionDeltas(const affine3f *deltas,
                                        int numInstances)
    {
      if (!deltas || numInstances <= 0) {
        setMotionDeltas({});
        return;
      }
      if (numInstances != (int)instances.groups.size()) {
        std::cout << "#barney: ignoring motion-delta update with mismatched instance count"
                  << std::endl;
        return;
      }
      std::vector<affine3f> flat;
      flat.reserve(instances.groups.size());
      for (int i = 0; i < (int)instances.groups.size(); i++) {
        Group *group = instances.groups[i].get();
        if (!group) continue;
        auto &groupRTC = group->rtc;
        int appendCount = 0;
        if (groupRTC.userGeomGroup)     appendCount++;
        if (groupRTC.volumeGeomsGroup)  appendCount++;
        if (groupRTC.triangleGeomGroup) appendCount++;
        appendCount += (int)groupRTC.volumeGroups.size();
        for (int k = 0; k < appendCount; k++)
          flat.push_back(deltas[i]);
      }
      setMotionDeltas(flat);
    }
    
    void World::updateInstanceTransforms(const affine3f *xfms,
                                         int numInstances)
    {
      if (numInstances != (int)instances.groups.size()) {
        std::cout << "#barney: ignoring transform-only update with mismatched instance count"
                  << std::endl;
        return;
      }
      for (int i=0;i<numInstances;i++)
        if (!usableInstanceTransform(xfms[i]))
          throw std::runtime_error("invalid instance transform: requires a finite inverse");
      std::copy(xfms, xfms + numInstances, instances.xfms.data());
      setInstanceOrientations(instances.xfms);

      updateWorldLightsFromInstances();
      updateWholeWaveInstances();

      if (!instanceGroup)
        return;
      
      std::vector<affine3f> rtcTransforms;
      flattenInstancesForDevice(device, nullptr, rtcTransforms, nullptr);
      
      instanceGroup->setTransforms(rtcTransforms);
      instanceGroup->refitAccel();
#if BARNEY_GALAXY
      updateGalaxyBounds();
#endif
    }

    void World::updateWholeWaveInstances()
    {
      wholeWaveInstances.clear();
      for (int i=0;i<(int)instances.groups.size();i++) {
        auto group = instances.groups[i].get();
        if (!group) continue;

        const affine3f &xfm = instances.xfms[i];
        for (auto wwk : group->generatedWholeWaveKernels)
          wholeWaveInstances.push_back({xfm,wwk});
      }
    }
    
    bool World::allMaterialsOpaque() const
    {
      for (auto &geom : uniqueGeoms)
        if (!geom->getMaterial()->isOpaque())
          return false;
      return true;
    }
    
    uint32_t World::getHitFeatures() const
    {
      uint32_t features = 0;
      for (auto &geom : uniqueGeoms)
        features |= geom->getMaterial()->hitFeatures;
      for (auto &volume : uniqueVolumes)
        features |= volume->hitFeatures;
      return features;
    }

    void World::build()
    {
      // Keep light extraction identical to transform-only updates.
      updateWorldLightsFromInstances();
      updateWholeWaveInstances();
      
      std::vector<int>          inputInstIDs;
      std::vector<affine3f>     rtcTransforms;
      std::vector<rtc::Group *> rtcGroups;
      flattenInstancesForDevice(device,
                                &rtcGroups,
                                rtcTransforms,
                                &inputInstIDs);
      
      if (instanceGroup) {
        device->rtc->freeGroup(instanceGroup);
        instanceGroup = 0;
      }
      instanceGroup
        = device->rtc->createInstanceGroup(rtcGroups,
                                           inputInstIDs,
                                           rtcTransforms);
      if (instanceGroup)
        instanceGroup->buildAccel();

      uniqueGeoms.clear();
      uniqueVolumes.clear();
      std::set<Object *> alreadyDone;
      for (auto &group : instances.groups) {
        if (!group || !alreadyDone.insert(group.get()).second) continue;
        for (auto &geom : group->geoms)
          if (geom && alreadyDone.insert(geom.get()).second)
            uniqueGeoms.push_back(geom);
        for (auto &volume : group->volumes)
          if (volume && alreadyDone.insert(volume.get()).second)
            uniqueVolumes.push_back(volume);
      }
#if BARNEY_GALAXY
      updateGalaxyBounds();
#endif
    }

#if BARNEY_GALAXY
    void World::updateGalaxyBounds()
    {
      bounds = box3f();
      for (int i=0;i<(int)instances.groups.size();i++) {
        Group *group = instances.groups[i].get();
        if (!group || group->bounds.empty())
          continue;
        bounds.extend(xfmBounds(instances.xfms[i],group->bounds));
      }
      galaxy_dirty = true;
    }
#endif
    
  } // ::BARNEY_NS::native
} // ::BARNEY_NS
