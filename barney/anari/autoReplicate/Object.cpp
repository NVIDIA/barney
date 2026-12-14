// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "anari/autoReplicate/Object.h"
#include <stdexcept>

namespace BARNEY_NS {
  namespace anari {
    namespace autoReplicate {

      Proxy::Proxy(Device *device, std::vector<ANARIObject> children)
        : device(device),
          children(std::move(children))
      {}

      Proxy::~Proxy()
      {
        for (int slot=0;slot<(int)children.size();slot++)
          if (children[slot])
            anariRelease(device->childDevice(slot),children[slot]);
      }

      ANARIObject Proxy::childOf(helium::BaseObject *object, int slot)
      {
        if (!object)
          return nullptr;
        Proxy *proxy = dynamic_cast<Proxy *>(object);
        if (!proxy)
          throw std::runtime_error
            ("#banari.autoReplicate: object parameter that was not created "
             "on an autoReplicate device");
        return proxy->children[slot];
      }

      void Proxy::forwardParameters(helium::BaseObject *self)
      {
        const std::vector<std::string> names = self->paramNames();
        for (int slot=0;slot<(int)children.size();slot++) {
          ANARIDevice dev = device->childDevice(slot);
          ANARIObject child = children[slot];
          anariUnsetAllParameters(dev,child);
          for (auto &name : names) {
            helium::AnariAny value = self->getParamDirect(name);
            const ANARIDataType type = value.type();
            if (::anari::isObject(type)) {
              ANARIObject childValue
                = childOf(value.getObject<helium::BaseObject>(),slot);
              anariSetParameter(dev,child,name.c_str(),type,&childValue);
            } else if (type == ANARI_STRING) {
              const std::string s = value.getString();
              anariSetParameter(dev,child,name.c_str(),type,s.c_str());
            } else if (type == ANARI_STRING_LIST) {
              self->reportMessage(ANARI_SEVERITY_WARNING,
                                  "#banari.autoReplicate: ignoring string-list "
                                  "parameter '%s'",name.c_str());
            } else {
              /* this includes pointers and callbacks: children live
                 in the same process, so those remain valid */
              anariSetParameter(dev,child,name.c_str(),type,value.data());
            }
          }
          anariCommitParameters(dev,child);
        }
      }

      bool Proxy::forwardGetProperty(const std::string_view &name,
                                     ANARIDataType type,
                                     void *ptr,
                                     uint64_t size,
                                     uint32_t flags)
      {
        if (children.empty() || !children[0])
          return false;
        const std::string nameString(name);
        return anariGetProperty(device->childDevice(0),children[0],
                                nameString.c_str(),type,ptr,size,
                                (flags & ANARI_WAIT) ? ANARI_WAIT : ANARI_NO_WAIT);
      }

      Object::Object(Device *device, ANARIDataType type, const char *subtype)
        : helium::BaseObject(type,device->state()),
          Proxy(device,device->newChildObjects(type,subtype))
      {}

      bool Object::getProperty(const std::string_view &name,
                               ANARIDataType type,
                               void *ptr,
                               uint64_t size,
                               uint32_t flags)
      {
        return forwardGetProperty(name,type,ptr,size,flags);
      }

      void Object::commitParameters()
      {
        forwardParameters(this);
      }

    }
  }
}
