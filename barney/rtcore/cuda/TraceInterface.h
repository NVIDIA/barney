// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// #include <owl/owl.h>
#include "rtcore/cudaCommon/ComputeInterface.h"
#include "rtcore/cuda/TraceKernel.h"
#include "rtcore/cuda/Group.h"
#include "rtcore/cuda/Device.h"
#include "rtcore/cuda/TrianglesTrace.h"

#include "rtcore/cuda/ProgramInterface.h"
#include "rtcore/cudaCommon/Device.h"

#include <cuBQL/bvh.h>
#include <cuBQL/math/Ray.h>
#include <cuBQL/queries/triangleData/Triangle.h>
#include <cuBQL/queries/triangleData/math/rayTriangleIntersections.h>
#include <cuBQL/traversal/rayQueries.h>

namespace BARNEY_NS {
  namespace rtc {

    inline __device__
    void TraceInterface::setCurrentHit(rtc::AccelHandle _world,
                                       const TriangleHit &hit)
    {
      const InstanceGroup::DeviceRecord *model
        = (const InstanceGroup::DeviceRecord *)_world;
      currentInstance = model->instanceRecords + hit.instID;
      const GeomGroup::DeviceRecord &group = currentInstance->group;
      geomData
        = (const Geom::SBTHeader *)(group.sbt + hit.geomID*group.sbtEntrySize)
        + 1;
      current.primID = hit.primID;
      current.geomID = hit.geomID;
      current.instID = hit.instID;
      current.tMax   = hit.t;
      current.triangleBarycentrics = hit.barycentrics;
    }
    
    inline __device__
    void TraceInterface::traceRay(rtc::AccelHandle _world,
                                  vec3f org,
                                  vec3f dir,
                                  float t0,
                                  float t1,
                                  void *prdPtr)
    {
      bool dbg = false;
      
      using Triangle3f = cuBQL::triangle_t<float>;
      using RayTriangleIntersection = cuBQL::RayTriangleIntersection_t<float>;
      
      if (fabsf(dir.x) < 1e-6f) dir.x = 1e-6f;
      if (fabsf(dir.y) < 1e-6f) dir.y = 1e-6f;
      if (fabsf(dir.z) < 1e-6f) dir.z = 1e-6f;

      prd = prdPtr;
      world.org = org;
      world.dir = dir;
      tMin = t0;
      // 4-wide traversal needs this to be finite
      accepted.tMax = fminf(t1,3.402823466e38f);
      accepted.primID = -1;
      accepted.instID = -1;
      acceptedSBT = 0;

      InstanceGroup::DeviceRecord *model
        = (InstanceGroup::DeviceRecord *)_world;
      // Rejecting invalid instance transforms can leave an empty world.
      if (!model || !model->instanceRecords)
        return;
      
      ::cuBQL::ray3f ray((const cuBQL::vec3f&)world.org,
                         (const cuBQL::vec3f&)world.dir,
                         t0,accepted.tMax);

      auto intersectPrim = [&,this](uint32_t primIdx) -> float
      {
        GeomGroup::DeviceRecord *group 
          = (GeomGroup::DeviceRecord *)&this->currentInstance->group;
        GeomGroup::Prim *prims = group->prims;
        GeomGroup::Prim prim = prims[primIdx];
        current.primID = prim.primID;
        current.geomID = prim.geomID;
        current.tMax = accepted.tMax;
        uint8_t *geomSBT = group->sbt + prim.geomID  * group->sbtEntrySize;
        Geom::SBTHeader *header
          = (Geom::SBTHeader *)geomSBT;
        this->geomData = (header+1);
        if (group->isTrianglesGroup) {
          vec3i indices = header->triangles.indices[prim.primID];
          vec3f v0 = header->triangles.vertices[indices.x];
          vec3f v1 = header->triangles.vertices[indices.y];
          vec3f v2 = header->triangles.vertices[indices.z];

          Triangle3f tri;
          tri.a = (const cuBQL::vec3f&)v0;
          tri.b = (const cuBQL::vec3f&)v1;
          tri.c = (const cuBQL::vec3f&)v2;

          RayTriangleIntersection isec;
          bool hadHit = isec.compute(ray,tri,dbg);
          
          if (!hadHit)
            return accepted.tMax;
          this->current.triangleBarycentrics.x = isec.u;
          this->current.triangleBarycentrics.y = isec.v;
          this->current.tMax = isec.t;
        } else {
          if (header->user.intersect)
            header->user.intersect(*this);
          if (current.tMax >= accepted.tMax)
            return accepted.tMax;
        }
        rejectThisHit = false;
        if (header->ah) header->ah(*this);
        if (!rejectThisHit) {
          accepted.tMax = current.tMax;
          accepted.primID = current.primID;
          accepted.geomID = current.geomID;
          accepted.instID = current.instID;
          accepted.triangleBarycentrics = current.triangleBarycentrics;
          acceptedSBT = header;
        }
        return accepted.tMax;
      };
      auto intersectInstance = [&,this,model](uint32_t instID) -> float
      {
        this->current.instID  = instID;
        this->currentInstance = model->instanceRecords+instID;
        this->object.org
          = xfmPoint(currentInstance->worldToObjectXfm,world.org);
        this->object.dir
          = xfmVector(currentInstance->worldToObjectXfm,world.dir);
        ray = ::cuBQL::ray3f((const cuBQL::vec3f&)object.org,
                             (const cuBQL::vec3f&)object.dir,
                             t0,accepted.tMax);
        if (ray.direction.x == 0.f) ray.direction.x = 1e-20f;
        if (ray.direction.y == 0.f) ray.direction.y = 1e-20f;
        if (ray.direction.z == 0.f) ray.direction.z = 1e-20f;
        if (currentInstance->group.wideNodes) {
          tri::wideForEachPrim(currentInstance->group.wideNodes,
                               ray,intersectPrim);
        } else {
          // prims are already in bvh order, so there are no primIDs
          cuBQL::bvh3f blas = {0,0,0,0};
          blas.nodes = currentInstance->group.bvhNodes;
          auto intersectLeaf = [&](const uint32_t *leaf, uint32_t count) -> float
          {
            const uint32_t begin = uint32_t(leaf - (const uint32_t *)0);
            for (uint32_t i=0;i<count;i++)
              ray.tMax = intersectPrim(begin+i);
            return ray.tMax;
          };
          ::cuBQL::shrinkingRayQuery::forEachLeaf(intersectLeaf,blas,ray);
        }
        currentInstance = 0;
        return accepted.tMax;
      };
      ::cuBQL::ray3f worldRay = ray;
      ::cuBQL::shrinkingRayQuery::forEachPrim
          (intersectInstance,model->bvh,worldRay);

      if (acceptedSBT && acceptedSBT->ch) {
        current = accepted;
        this->geomData = (acceptedSBT+1);
        // Restore currentInstance for closestHit transform calls:
        // leaveBlas() zeroed it, but closestHit needs it for
        // object-to-world space transforms.
        this->currentInstance = model->instanceRecords + accepted.instID;
        acceptedSBT->ch(*this);
      }
    }
    
    inline __device__
    vec3f TraceInterface::transformNormalFromObjectToWorldSpace(vec3f v) const
    {
      return xfmVector(currentInstance->worldToObjectXfm.l.transposed(),
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformPointFromObjectToWorldSpace(vec3f v) const
    { 
      return xfmPoint(currentInstance->objectToWorldXfm,
                      (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformVectorFromObjectToWorldSpace(vec3f v) const
    { 
      return xfmVector(currentInstance->objectToWorldXfm.l,
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformNormalFromWorldToObjectSpace(vec3f v) const
    {
      return xfmVector(currentInstance->objectToWorldXfm.l.transposed(),
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformPointFromWorldToObjectSpace(vec3f v) const
    { 
      return xfmPoint(currentInstance->worldToObjectXfm,
                      (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformVectorFromWorldToObjectSpace(vec3f v) const
    { 
      return xfmVector(currentInstance->worldToObjectXfm.l,
                       (const owl::common::vec3f &)v);
    }
    
  }
}

#if RTC_DEVICE_CODE
# define RTC_CUDA_KERNEL_BODY(...) { __VA_ARGS__; }
#else
# define RTC_CUDA_KERNEL_BODY(...) ;
#endif

/*! the general trace kernel, which calls device programs for each hit;
    and the ones for triangles-only worlds (see TrianglesTrace.h):
    traversal without and with cut plane, or with a test for both cut
    plane and opacity, and 'resolve', which computes
    the shading data for the hits that those found. The traversal
    kernels' launch bounds limit how many registers these can use, such
    that 1024 threads can run on each SM at the same time. */
#define RTC_CUDA_TRACEKERNELS(name,Class)                               \
  __global__                                                            \
  void rtc_cuda_run_##name(rtc::TraceInterface ti)                      \
  RTC_CUDA_KERNEL_BODY(Class::run(ti))                                  \
                                                                        \
  __global__ __launch_bounds__(rtc::tri::BLOCK,16)                      \
  void rtc_cuda_traverse_##name(const void *lpData,                     \
                                rtc::TriangleHit *triangleHits)         \
  RTC_CUDA_KERNEL_BODY(Class::traverse<false>(lpData,triangleHits))     \
                                                                        \
  __global__ __launch_bounds__(rtc::tri::BLOCK,16)                      \
  void rtc_cuda_traverseCut_##name(const void *lpData,                  \
                                   rtc::TriangleHit *triangleHits)      \
  RTC_CUDA_KERNEL_BODY(Class::traverse<true>(lpData,triangleHits))      \
                                                                        \
  __global__ __launch_bounds__(rtc::tri::BLOCK)                         \
  void rtc_cuda_traverseAlpha_##name(const void *lpData,                \
                                     rtc::TriangleHit *triangleHits)    \
  RTC_CUDA_KERNEL_BODY(Class::traverseAlpha(lpData,triangleHits))       \
                                                                        \
  __global__ __launch_bounds__(256)                                     \
  void rtc_cuda_resolve_##name(const void *lpData,                      \
                               const rtc::TriangleHit *triangleHits)    \
  RTC_CUDA_KERNEL_BODY(Class::resolve(lpData,triangleHits))

/*! Class::getTraceMode(h_lpData) is a host function that says which
    kernel(s) to run */
#define RTC_EXPORT_TRACE2D(name,Class)                                  \
  RTC_CUDA_TRACEKERNELS(name,Class)                                     \
  void rtc_cuda_launch_##name(rtc::Device *device,                      \
                              ::owl::common::vec2i dims,                \
                              const void *d_lpData,                     \
                              const void *h_lpData)                     \
  {                                                                     \
    const rtc::TraceMode mode = Class::getTraceMode(h_lpData);          \
    if (mode == rtc::TRACE_GENERAL) {                                   \
      ::owl::common::vec2i bs(16,16);                                   \
      ::owl::common::vec2i nb                                           \
          = ::owl::common::divRoundUp(dims,bs);                         \
      rtc::TraceInterface ti;                                           \
      ti.lpData = d_lpData;                                             \
      rtc_cuda_run_##name                                               \
        <<<dim3{(unsigned)nb.x,(unsigned)nb.y,(unsigned)1},             \
        dim3{(unsigned)bs.x,(unsigned)bs.y,(unsigned)1},                \
        0,device->stream>>>(ti);                                        \
      return;                                                           \
    }                                                                   \
    const int numRays = dims.x*dims.y;                                  \
    rtc::TriangleHit *triangleHits = (rtc::TriangleHit *)               \
      device->getTraceScratch(numRays*sizeof(rtc::TriangleHit));        \
    const int bs = rtc::tri::BLOCK;                                     \
    const int nb = ::owl::common::divRoundUp(numRays,bs);               \
    if (mode == rtc::TRACE_TRIANGLES_CUT)                               \
      rtc_cuda_traverseCut_##name<<<nb,bs,0,device->stream>>>           \
        (d_lpData,triangleHits);                                        \
    else if (mode == rtc::TRACE_TRIANGLES_ALPHA)                        \
      rtc_cuda_traverseAlpha_##name<<<nb,bs,0,device->stream>>>         \
        (d_lpData,triangleHits);                                        \
    else                                                                \
      rtc_cuda_traverse_##name<<<nb,bs,0,device->stream>>>              \
        (d_lpData,triangleHits);                                        \
    rtc_cuda_resolve_##name                                             \
      <<<::owl::common::divRoundUp(numRays,256),256,0,device->stream>>> \
      (d_lpData,triangleHits);                                          \
  }                                                                     \

