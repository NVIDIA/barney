// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/volume/MCGrid.h"
// #include "native/volume/Volume.h"

namespace BARNEY_NS {
  namespace native {

    struct Volume;
    struct VolumeAccel;
    struct IsoSurface;
    struct IsoSurfaceAccel;
    struct ModelSlot;

    /*! abstracts any sort of scalar field (unstructured, amr,
      structured, rbfs....) _before_ any transfer function(s) get
      applied to it */
    struct SpatialField : public Object
    {
      typedef std::shared_ptr<SpatialField> SP;

      /*! Device-side data common to all SpatialFields that live on the device */
      struct DD {
        /*! world bounds, CLIPPED TO DOMAIN (if non-empty domain is present!) */
        box3f                worldBounds;
        /*! worldBounds, clipped to the field's region of interest (if
          set). This is what accels have to restrict their rays to;
          worldBounds still describes the un-clipped field */
        box3f                clipBounds;
      };
      DD getDD() const { return { worldBounds, getClipBounds() }; }
    
      SpatialField(Device *device,
                  // Context *context,
                  // const DevGroup::SP &devices,
                  const box3f &domain=box3f());

      /*! pretty-printer for printf-debugging */
      std::string toString() const override;
      
      static SpatialField::SP create(Device *device,
                                    // Context *context,
                                    // const DevGroup::SP &devices,
                                    const std::string &type);

      /*! creates an acceleration structure for a 'volume' object using
        this scalar field type */
      virtual std::shared_ptr<VolumeAccel>
      createAccel(Volume *volume) = 0;

      /*! creates an acceleration structure for a 'isoSurface' geometry
        using this scalar field type */
      virtual std::shared_ptr<IsoSurfaceAccel>
      createIsoAccel(IsoSurface *isoSurface)
      { return {}; }

      MCGrid::SP getMCs()
      { if (!mcGrid) mcGrid = buildMCs(); return mcGrid; }

      /*! drop the cached macro cells; called by every field's commit(),
        so that changed scalar values get new value ranges at the next group
        build instead of stale ones */
      void invalidateMCs() { mcGrid.reset(); }

      /*! create, fill, and return a macrocell grid for this field */
      virtual MCGrid::SP buildMCs();

      /*! @{ parameter set/commit interface; "roi.lower" and
        "roi.upper" specify the region of interest */
      bool set3f(const std::string &member, const vec3f &value) override;
      /*! @} */

      /*! the part of worldBounds that is inside the region of
        interest; a single point if there is no overlap */
      box3f getClipBounds() const;

      MCGrid::SP  mcGrid;
      box3f       worldBounds;

      /*! region of interest, in the field's object space (ie, same
        space as worldBounds): anything outside this box gets clipped
        away. This only clips _where_ the field gets sampled, samples
        inside the box can still interpolate values from outside of
        it. Default is unbounded */
      box3f       roi = box3f(vec3f(-BARNEY_INF),vec3f(+BARNEY_INF));
    
      /*! a clipping box used to restrict whatever primitives the volume
        may be made up to down to a specific 3d box. e.g., if there's
        ghost cells, or if this is a spatial partitioning of a umesh,
        etc */
      const box3f domain;
      // DevGroup::SP const devices;
    };
  
    /*! abstraction for a class that can sample a given scalar
      field. it's up to that class to create the right sampler for its
      data, and to do that only for the kind of traversers/accels that
      actually need to be able to sample.

      For the device side, all the actual sampling functionality will be
      in the DD's of the derived classes; the parent class doesnt' even
      have a DD, because all the device-side sampling code will (have to
      be) resolved through templates, in which case the classes using
      the sampler will know the actual type of that sampler (and it's
      DD)
    */
    struct SpatialFieldSampler {
      virtual void build() = 0;
      struct DD {
        /* derived classes ned to implement:
         
           inline __both__ float sample(vec3f P, bool dbg)
         
        */
      };
    };

  }
}

