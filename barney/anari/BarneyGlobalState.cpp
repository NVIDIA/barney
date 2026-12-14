// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define ANARI_BARNEY_MATH_DEFINITIONS 1

#include "anari/BarneyGlobalState.h"
#include "anari/Frame.h"
#include "anari/common.h"

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)

namespace BARNEY_NS {
  namespace anari {
    
    Tether::~Tether()
    {
      BANARI_TRACK_LEAKS(std::cout << "#banari: tether destructing - "
                         "releasing barney context" << std::endl);
      if (context) { bnContextDestroy(context); context = 0; }
    }

    BarneyGlobalState::BarneyGlobalState(ANARIDevice d)
      : helium::BaseGlobalDeviceState(d)
    {
      PluginInfrastructure::get()->initPlugins();
    }

    BarneyGlobalState::~BarneyGlobalState()
    {
      BANARI_TRACK_LEAKS(std::cout << "#banari: barneyglobalstate destructing"
                         " - releasing tether" << std::endl);
    }
  
    void BarneyGlobalState::markSceneChanged()
    {
      objectUpdates.lastSceneChange = helium::newTimeStamp();
    }

    void BarneyGlobalState::markStructuralSceneChanged()
    {
      auto ts = helium::newTimeStamp();
      objectUpdates.lastSceneChange = ts;
      objectUpdates.lastStructuralChange = ts;
    }

    bool Tether::allDevicesPresent()
    {
      for (auto dev : devices)
        if (dev == 0) return false;
      return true;
    }

    // ==================================================================
    // plugin infrastructure - should at some point more to a separate
    // compilation unit
    // ==================================================================

    PluginInfrastructure *PluginInfrastructure::get()
    {
      static PluginInfrastructure singleton;
      return &singleton;
    }
    
    /*! expects a string of the form '<geomtype>@<pluginname>'. may
      return null if either the plugin cannot be found (ie, it's not
      included in the build), or that plugin for some reason cannot
      create that geometry. */
    Geometry *PluginInfrastructure::newGeometry(const std::string_view &name,
                                                BarneyGlobalState *banari)
    {
      if (auto creatorIt = supportedGeometries.find(name); creatorIt != cend(supportedGeometries)) {
        return creatorIt->second(banari);
      }
      return nullptr;
    }

    /*! expects a string of the form '<geomtype>@<pluginname>'. may
      return null if either the plugin cannot be found (ie, it's not
      included in the build), or that plugin for some reason cannot
      create that geometry. */
    SpatialField *PluginInfrastructure::newSpatialField(const std::string_view &name,
                                                BarneyGlobalState *banari)
    {
      if (auto creatorIt = supportedSpatialFields.find(name); creatorIt != cend(supportedSpatialFields)) {
        return creatorIt->second(banari);
      }
      return nullptr;
    }

    // called by plugin registry function to declare a new geometry type */
    void PluginInfrastructure
    ::exportGeometry(const std::string &typeName,
                     Geometry*(*creatorFunction)(BarneyGlobalState*))
    {
      supportedGeometries[typeName] = creatorFunction;
    }
    
    // called by plugin registry function to declare a new spatial field type */
    void PluginInfrastructure
    ::exportSpatialField(const std::string &typeName,
                         SpatialField*(*creatorFunction)(BarneyGlobalState*))
    {
      supportedSpatialFields[typeName] = creatorFunction;
    }

    /*! we defer initializing the plugins until the first device
      gets created, to make sure that all other stuff is already
      loaded and initialized */
    void PluginInfrastructure::initPlugins()
    {
      [[maybe_unused]] static const bool initialized = [this] {
        for (auto &[name, init] : registeredPluginInitFunctions)
          init();
        return true;
      }();
    }
    
    int PluginInfrastructure::registerPlugin(const std::string &name,
                                             void (*initFct)())
    {
      std::cout << OWL_TERMINAL_LIGHT_BLUE;
      std::cout << "#banari: globally registering plugin '"
                << BARNEY_BACKEND_STRING << "::" << name << "'\n";
      std::cout << OWL_TERMINAL_DEFAULT;
      
      PluginInfrastructure *pi = PluginInfrastructure::get();
      pi->registeredPluginInitFunctions[name] = initFct;
      return pi->registeredPluginInitFunctions.size();
    }
    
  }
}
