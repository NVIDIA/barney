// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>

#include "native/geometry/Triangles.h"

namespace BARNEY_NS {
  namespace native {
    
    struct TrianglesPrograms {
#if RTC_DEVICE_CODE
      static inline __rtc_device
      void closestHit(rtc::TraceInterface &rt)
      {}

      static inline __rtc_device
      void anyHit(rtc::TraceInterface &ti)
      {
        auto &ray = *(MergedRay *)ti.getPRD();
        // Cut-plane: reject hits on the invisible side
        if (OptixGlobals::hitOnInvisibleSide(OptixGlobals::get(ti),
                                             ti.getRayTmax(), ti)) {
          ti.ignoreIntersection();
          return;
        }
        processHit<true>(ti,ray);
      }

      /*! the triangle that got hit */
      struct Surface {
        vec3i triangle;
        vec3f v0, v1, v2;
      };

      /*! compute all of the current hit's attributes other than the
          tangents */
      static inline __rtc_device
      void computeAttributes(rtc::TraceInterface &ti,
                             bool isShadowRay,
                             Surface &surface,
                             HitAttributes &hitData,
                             bool dbg)
      {
        const World::DD &world = OptixGlobals::get(ti).world;
        auto &self = *(Triangles::DD*)ti.getProgramData();
        const float u = ti.getTriangleBarycentrics().x;
        const float v = ti.getTriangleBarycentrics().y;
        int primID    = ti.getPrimitiveIndex();
        int instID    = ti.getInstanceID();
        float depth   = ti.getRayTmax();

        const vec3i triangle
          = surface.triangle = self.indices[primID];
        const vec3f v0 = surface.v0 = self.vertices[triangle.x];
        const vec3f v1 = surface.v1 = self.vertices[triangle.y];
        const vec3f v2 = surface.v2 = self.vertices[triangle.z];
        // Geometric face normal is the seed/fallback; a per-vertex
        // vertex.normal (if any) overrides it via normalAttribute in
        // setHitAttributes below, exactly like tangents.
        const vec3f n = normalize(cross(v1 - v0, v2 - v0));
        const vec3f osN = normalize(n);
        // n = ti.transformNormalFromObjectToWorldSpace(n);
        // n = normalize(n);

        // ------------------------------------------------------------------
        // get texture coordinates
        // ------------------------------------------------------------------
        const vec3f osP  = (1.f-u-v)*v0 + u*v1 + v*v2;
        vec3f P  = ti.transformPointFromObjectToWorldSpace(osP);

        hitData.worldPosition   = P;
        hitData.worldGeometricNormal = normalizeSurfaceNormal(
          ti.transformNormalFromObjectToWorldSpace(osN));
        hitData.objectPosition  = osP;
        hitData.objectNormal    = make_vec4f(osN);
        hitData.primID          = primID;
        hitData.instID          = instID;
        hitData.t               = depth;
        hitData.isShadowRay     = isShadowRay;

        auto interpolator
          = [triangle,u,v,primID,dbg](const GeometryAttribute::DD &attrib,
                                      bool faceVarying) -> vec4f
          {
            vec3i indices
              = faceVarying
              ? (vec3i(3*primID)+vec3i(0,1,2))
              : triangle;
            const vec4f value_a = attrib.fromArray.valueAt(indices.x,dbg);
            const vec4f value_b = attrib.fromArray.valueAt(indices.y,dbg);
            const vec4f value_c = attrib.fromArray.valueAt(indices.z,dbg);
            const vec4f ret = (1.f-u-v)*value_a + u*value_b + v*value_c;
            return ret;
          };
        self.setHitAttributes(hitData,interpolator,world,dbg);
        hitData.worldShadingNormal
          = normalizeSurfaceNormal(ti.transformNormalFromObjectToWorldSpace
          ((const vec3f&)hitData.objectNormal));
      }

      /*! whether a surface with given coverage should count as hit, or
          get ignored. Rays that can report transparency accept
          everything that isn't fully transparent; all others decide
          randomly */
      static inline __rtc_device
      bool acceptCoverage(float coverage,
                          bool canReportTransparency,
                          const vec3f &objectPosition,
                          RNGSeed &rngSeed)
      {
        if (coverage < minOpacity)
          return false;
        if (coverage >= 1.f || canReportTransparency)
          return true;
        rngSeed.next(std::bit_cast<uint32_t>(objectPosition.x));
        rngSeed.next(std::bit_cast<uint32_t>(objectPosition.y));
        rngSeed.next(std::bit_cast<uint32_t>(objectPosition.z));
        Random rng(rngSeed,290374u);
        return !(rng() > coverage);
      }

      /*! only decide whether the current hit should be accepted, without
          computing any shading data. Does not check the cut plane */
      static inline __rtc_device
      bool acceptHit(rtc::TraceInterface &ti,
                     bool isShadowRay,
                     bool canReportTransparency,
                     RNGSeed &rngSeed)
      {
        const World::DD &world = OptixGlobals::get(ti).world;
        auto &self = *(Triangles::DD*)ti.getProgramData();
        const DeviceMaterial &material
          = world.materials[self.materialID];
        if (material.alphaMode == AlphaMode::Opaque)
          return true;
        Surface surface;
        HitAttributes hitData;
        computeAttributes(ti,isShadowRay,surface,hitData,false);
        const float coverage
          = material.coverage(hitData,world.samplers,false);
        return acceptCoverage(coverage,canReportTransparency,
                              hitData.objectPosition,rngSeed);
      }
      
      /*! compute the current hit's shading data, and write it to the
          ray. If canReject is true this may also reject the hit because
          of its opacity; if not, then this hit is already known to be
          the closest one. */
      template<bool canReject>
      static inline __rtc_device
      void processHit(rtc::TraceInterface &ti, MergedRay &ray)
      {
        const OptixGlobals &globals = OptixGlobals::get(ti);
        const World::DD &world = globals.world;
#ifdef NDEBUG
        bool dbg = false;
#else
        bool dbg = ray.dbg();
#endif
        auto &self = *(Triangles::DD*)ti.getProgramData();
        const int primID = ti.getPrimitiveIndex();
        const int instID = ti.getInstanceID();

        Surface surface;
        HitAttributes hitData;
        computeAttributes(ti,ray.isShadowRay,surface,hitData,dbg);
        const vec3i triangle = surface.triangle;
        const vec3f v0 = surface.v0;
        const vec3f v1 = surface.v1;
        const vec3f v2 = surface.v2;
        
        const DeviceMaterial &material
          = world.materials[self.materialID];

        // If the application did not provide tangents, derive the UV frame
        // only for hits whose material actually uses a normal map. This
        // avoids a persistent float4 per triangle corner and the much larger
        // tangent-generation scratch allocation.
        if (hitData.objectTangent.w == 0.f && material.usesTangentFrame()) {
          const auto &uvs = self.attributes.attribute[0];
          vec3i uvIndices;
          bool varyingUVs = true;
          if (uvs.scope == GeometryAttribute::PER_VERTEX)
            uvIndices = triangle;
          else if (uvs.scope == GeometryAttribute::FACE_VARYING)
            uvIndices = vec3i(3*primID)+vec3i(0,1,2);
          else
            varyingUVs = false;

          if (varyingUVs) {
            const vec4f uv0 = uvs.fromArray.valueAt(uvIndices.x,dbg);
            const vec4f uv1 = uvs.fromArray.valueAt(uvIndices.y,dbg);
            const vec4f uv2 = uvs.fromArray.valueAt(uvIndices.z,dbg);
            const float du1 = uv1.x-uv0.x;
            const float dv1 = uv1.y-uv0.y;
            const float du2 = uv2.x-uv0.x;
            const float dv2 = uv2.y-uv0.y;
            const float det = du1*dv2-dv1*du2;
            if (isfinite(det) && fabsf(det) > 1e-20f) {
              const vec3f e1 = v1-v0;
              const vec3f e2 = v2-v0;
              const vec3f tangent = (e1*dv2-e2*dv1)/det;
              const vec3f bitangent = (e2*du1-e1*du2)/det;
              const float tangentLength2 = dot(tangent,tangent);
              const float bitangentLength2 = dot(bitangent,bitangent);
              if (isfinite(tangentLength2) && tangentLength2 > 1e-20f
                  && isfinite(bitangentLength2)
                  && bitangentLength2 > 1e-20f) {
                const vec3f T = tangent/sqrtf(tangentLength2);
                const vec3f objectShadingNormal
                  = normalize((const vec3f&)hitData.objectNormal);
                const float handedness
                  = dot(cross(objectShadingNormal,T),bitangent) < 0.f
                  ? -1.f : 1.f;
                hitData.objectTangent
                  = vec4f(T.x,T.y,T.z,handedness);
              }
            }
          }
        }

        // Tangents transform as vectors (model matrix), unlike normals. w
        // carries glTF handedness; it is interpolated per-vertex so collapse
        // it back to a sign. w==0 means no tangent array was set.
        if (hitData.objectTangent.w != 0.f) {
          const vec3f wt = ti.transformVectorFromObjectToWorldSpace(
            (const vec3f &)hitData.objectTangent);
          const float handedness = (hitData.objectTangent.w < 0.f) ? -1.f : 1.f;
          hitData.worldTangent = make_vec4f(wt);
          // Normals use A^-T without a winding sign. Compensate the frame
          // once here, keeping shared object-space tangents unchanged.
          hitData.worldTangent.w = handedness * world.instanceOrientations[instID];
        }
      
        const float coverage
          = (canReject || ray.canReportTransparency)
          ? material.coverage(hitData,world.samplers,dbg)
          : 1.f;
        if (canReject
            && !acceptCoverage(coverage,ray.canReportTransparency,
                               hitData.objectPosition,ray.rngSeed)) {
          ti.ignoreIntersection();
          return;
        }
        material.setHit(ray,hitData,world.samplers,dbg,
                        ray.canReportTransparency ? coverage : 1.f);
        OptixGlobals::recordHitIDs(globals,ray,ti,
                                   primID,instID,self.userID);
      }
#endif
    };
  }
}
