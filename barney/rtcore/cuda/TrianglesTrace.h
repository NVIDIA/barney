// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file TrianglesTrace.h Specialized closest-hit traversal for worlds
    in which every instance is a triangle group with a 4-wide BVH (see
    WideBVH.h).

    Unlike TraceInterface::traceRay() this doesn't call any device
    programs (other than an inlined filter that can reject hits); it only records the closest hit, and a second kernel then
    computes that hit's shading data, once per ray. This allows for
    keeping all traversal state in registers (the general traceRay()
    keeps it in the TraceInterface, whose address goes to the device
    programs, so all accesses go to memory) */

#pragma once

#include "rtcore/cuda/Group.h"
#include <cuBQL/math/Ray.h>
#include <type_traits>

namespace BARNEY_NS {
  namespace rtc {

    /*! what the traversal kernel stores for each ray */
    struct TriangleHit {
      vec2f barycentrics;
      /*! -1 means 'no hit' */
      int   primID;
      int   geomID;
      int   instID;
      float t;
    };

#ifdef __CUDACC__
    namespace tri {
      /*! kernels that call trace() are 1D launches with blocks of
          BLOCK threads. The traversal stack's first
          SMEM_DEPTH entries are in shared memory, everything
          beyond that in local memory. */
      enum {
        BLOCK = 64,
        SMEM_DEPTH = 16,
        LOCAL_DEPTH = 80
      };
      using Node = cuBQL::bvh3f::Node;

      /*! slab test of one child; true iff [tin,tout] overlaps [t0,t1] */
      __device__ __forceinline__
      bool slab(const float4 &p, const float4 &q,
                const vec3f &rcp, const vec3f &ood,
                float t0, float t1, float &tin)
      {
        // p = (lo.x, lo.y, lo.z, hi.x), q = (hi.y, hi.z, admin)
        const float lx = fmaf(p.x,rcp.x,-ood.x), hx = fmaf(p.w,rcp.x,-ood.x);
        const float ly = fmaf(p.y,rcp.y,-ood.y), hy = fmaf(q.x,rcp.y,-ood.y);
        const float lz = fmaf(p.z,rcp.z,-ood.z), hz = fmaf(q.y,rcp.z,-ood.z);
        tin = fmaxf(fmaxf(fminf(lx,hx),fminf(ly,hy)),fmaxf(fminf(lz,hz),t0));
        const float tout
          = fminf(fminf(fmaxf(lx,hx),fmaxf(ly,hy)),fminf(fmaxf(lz,hz),t1));
        return tin <= tout;
      }

      __device__ __forceinline__ uint64_t adminOf(const float4 &q)
      { return ((uint64_t)__float_as_uint(q.w) << 32) | __float_as_uint(q.z); }

      __device__ __forceinline__ uint64_t loadAdmin(const Node *nodes, uint32_t i)
      {
        const uint2 a = __ldg((const uint2 *)&nodes[i].admin);
        return ((uint64_t)a.y << 32) | a.x;
      }
      __device__ __forceinline__ uint32_t countOf(uint64_t admin)
      { return (uint32_t)(admin >> Node::offset_bits); }
      __device__ __forceinline__ uint32_t offsetOf(uint64_t admin)
      { return (uint32_t)(admin & ((1ull << Node::offset_bits)-1)); }

      /*! one wide node's child boxes and refs, each .x/.y/.z/.w is one child */
      struct WideChildren {
        float4 lx, ly, lz, hx, hy, hz;
        uint4  rr;
      };
      
      __device__ __forceinline__
      WideChildren loadWide(const WideNode4 *nodes, uint32_t idx)
      {
        // same as wideSlot(), on byte offsets
        const uintptr_t base = (uintptr_t)(nodes + idx);
        const uint32_t  s    = (idx & 7u) << 4;
        auto at = [&](uint32_t c)
        { return (const float4 *)(base | (s ^ (c << 4))); };
        WideChildren c;
        c.lx = __ldg(at(0)); c.ly = __ldg(at(1)); c.lz = __ldg(at(2));
        c.hx = __ldg(at(3)); c.hy = __ldg(at(4)); c.hz = __ldg(at(5));
        c.rr = __ldg((const uint4 *)at(6));
        return c;
      }

      __device__ __forceinline__ float rcpApprox(float x)
      { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

      /*! branchless Moller-Trumbore on (v0, v1-v0, v2-v0); same barycentric
          convention as cuBQL's test (P = v0 + u*e1 + v*e2) */
      __device__ __forceinline__
      bool intersectTriangle(const float4 &V0, const float4 &E1, const float4 &E2,
                             const vec3f &o, const vec3f &d, float t0, float t1,
                             float &t, float &u, float &v)
      {
        const vec3f e1(E1.x,E1.y,E1.z), e2(E2.x,E2.y,E2.z);
        const vec3f pv = cross(d,e2);
        const float det = dot(e1,pv);
        const float inv = rcpApprox(det);
        const vec3f tv = o - vec3f(V0.x,V0.y,V0.z);
        u = dot(tv,pv) * inv;
        const vec3f qv = cross(tv,e1);
        v = dot(d,qv) * inv;
        t = dot(e2,qv) * inv;
        return (det != 0.f) & (u >= 0.f) & (v >= 0.f) & (u+v <= 1.f)
          & (t > t0) & (t < t1);
      }

      /*! x = node index (or leaf ref), y = entry distance (as bits). In
          shared memory, a thread's entries are BLOCK apart */
      using StackEntry = uint2;

      /*! filter for trace() that accepts all hits */
      struct AcceptAll {
        __device__ __forceinline__
        bool operator()(const TriangleHit &) const { return true; }
      };
      
      /*! cut plane to reject hits with, in world space */
      struct CutPlane {
        vec3f org, dir;
        vec4f plane;
        __device__ __forceinline__ bool rejects(float t) const
        {
          const vec3f P = org + t * dir;
          return dot(vec3f(plane.x,plane.y,plane.z),P) + plane.w < 0.f;
        }
      };

      __device__ __forceinline__ void cswap(float &da, uint32_t &ra,
                                            float &db, uint32_t &rb)
      {
        const bool s = db < da;
        const float    td = s ? db : da; db = s ? da : db; da = td;
        const uint32_t tr = s ? rb : ra; rb = s ? ra : rb; ra = tr;
      }

      /*! walk one BLAS as a 4-wide BVH from its root; the stack starts
          at 'spBase' (entries below belong to the TLAS). Returns true iff
          an occlusion-only ray found its hit. s_my: this thread's column
          of the shared stack; deeper entries go to l_ent. tmax must be
          finite (see WideNode4::EMPTY) */
      template<bool CUT, typename Filter>
      __device__ __forceinline__
      bool traverseWide4(const CutPlane &cut, const Filter &filter,
                         const GeomGroup::DeviceRecord &group, int instID,
                         const vec3f &o, const vec3f &d, float t0,
                         float &tmax, int &bestPrim,
                         vec2f &bary, bool terminateOnHit,
                         int spBase, StackEntry *s_my, StackEntry *l_ent)
      {
        const WideNode4 *const nodes = group.wideNodes;
        const float4    *const triV  = group.triangles;
        const vec3f rcp(1.f/d.x,1.f/d.y,1.f/d.z);
        const vec3f ood = o * rcp;
        const float INF = __int_as_float(0x7f800000);
        int sp = spBase;
        uint32_t ref = 0;
        while (true) {
          if (!(ref & WideNode4::LEAF)) {
            float dd[4];
            const WideChildren wc = loadWide(nodes,ref);
            const float4 lx = wc.lx, ly = wc.ly, lz = wc.lz;
            const float4 hx = wc.hx, hy = wc.hy, hz = wc.hz;
            const uint4  rr = wc.rr;
            uint32_t rf[4] = { rr.x, rr.y, rr.z, rr.w };
            const float LX[4] = {lx.x,lx.y,lx.z,lx.w}, LY[4] = {ly.x,ly.y,ly.z,ly.w};
            const float LZ[4] = {lz.x,lz.y,lz.z,lz.w}, HX[4] = {hx.x,hx.y,hx.z,hx.w};
            const float HY[4] = {hy.x,hy.y,hy.z,hy.w}, HZ[4] = {hz.x,hz.y,hz.z,hz.w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const float x0 = fmaf(LX[k],rcp.x,-ood.x), x1 = fmaf(HX[k],rcp.x,-ood.x);
              const float y0 = fmaf(LY[k],rcp.y,-ood.y), y1 = fmaf(HY[k],rcp.y,-ood.y);
              const float z0 = fmaf(LZ[k],rcp.z,-ood.z), z1 = fmaf(HZ[k],rcp.z,-ood.z);
              const float tin
                = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),t0));
              const float tout
                = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),tmax));
              dd[k] = (tin <= tout) ? tin : INF;
            }
            cswap(dd[0],rf[0],dd[1],rf[1]);
            cswap(dd[2],rf[2],dd[3],rf[3]);
            cswap(dd[0],rf[0],dd[2],rf[2]);
            cswap(dd[1],rf[1],dd[3],rf[3]);
            cswap(dd[1],rf[1],dd[2],rf[2]);
            if (dd[0] != INF) {
              // push the other hits, farthest deepest. Sorted, so the hits
              // are a prefix of dd[1..3]: entry k goes to sp+np-k, no
              // branches unless the shared part of the stack could overflow
              const bool v1 = dd[1] != INF, v2 = dd[2] != INF, v3 = dd[3] != INF;
              const int np = (int)v1 + (int)v2 + (int)v3;
              if (sp + 3 <= SMEM_DEPTH) {
                StackEntry *top = s_my + (sp + np) * BLOCK;
                if (v1) top[-1*BLOCK] = make_uint2(rf[1],__float_as_uint(dd[1]));
                if (v2) top[-2*BLOCK] = make_uint2(rf[2],__float_as_uint(dd[2]));
                if (v3) top[-3*BLOCK] = make_uint2(rf[3],__float_as_uint(dd[3]));
                sp += np;
              } else {
#pragma unroll
                for (int k = 3; k >= 1; k--) {
                  if (dd[k] == INF) continue;
                  const StackEntry ent = make_uint2(rf[k],__float_as_uint(dd[k]));
                  if (sp < SMEM_DEPTH) s_my[sp*BLOCK] = ent;
                  else if (sp < SMEM_DEPTH+LOCAL_DEPTH) l_ent[sp-SMEM_DEPTH] = ent;
                  else continue; // overflow (cannot happen for sane trees)
                  ++sp;
                }
              }
              ref = rf[0];
              continue;
            }
          } else {
            const uint32_t ofs = ref & ((1u << WideNode4::OFS_BITS)-1);
            const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
            const float4 *tp = triV + 3*ofs;
            for (uint32_t i = 0; i < cnt; i++, tp += 3) {
              const float4 A = __ldg(tp+0), B = __ldg(tp+1), C = __ldg(tp+2);
              float t, u, v;
              bool hit = intersectTriangle(A,B,C,o,d,t0,tmax,t,u,v);
              if constexpr (CUT) hit = hit && !cut.rejects(t);
              if constexpr (!std::is_same<Filter,AcceptAll>::value)
                if (hit) {
                  const GeomGroup::Prim prim = group.prims[ofs+i];
                  hit = filter(TriangleHit{vec2f(u,v),prim.primID,
                                           prim.geomID,instID,t});
                }
              if (hit) {
                // (the caller sets bestInst when tmax shrank)
                tmax = t;
                bestPrim = (int)(ofs+i);
                bary = vec2f(u,v);
              }
            }
            if (terminateOnHit && bestPrim >= 0) return true;
          }
          // pop the nearest pending entry still in front of tmax
          while (true) {
            if (sp == spBase) return false;
            --sp;
            const StackEntry ent
              = (sp < SMEM_DEPTH) ? s_my[sp*BLOCK] : l_ent[sp-SMEM_DEPTH];
            if (__uint_as_float(ent.y) <= tmax) { ref = ent.x; break; }
          }
        }
      }

      /*! 4-wide traversal of one triangle group for the general
          traceRay(): calls intersectPrim(primIdx) for each candidate,
          like cuBQL's forEachPrim(). 'ray' is in object space, and must
          have a finite tMax, which gets updated. Uses local memory for
          its stack, because traceRay() can be used in kernels of any
          block size. */
      template<typename IntersectPrim>
      __device__ __forceinline__
      void wideForEachPrim(const WideNode4 *nodes, ::cuBQL::ray3f &ray,
                           const IntersectPrim &intersectPrim)
      {
        enum { DEPTH = 64 };
        uint2 s_ent[DEPTH];   // (ref, entry distance bits)
        int sp = 0;
        const float INF = __int_as_float(0x7f800000);
        const vec3f d = (const vec3f&)ray.direction;
        const vec3f rcp(1.f/d.x,1.f/d.y,1.f/d.z);
        const vec3f ood = (const vec3f&)ray.origin * rcp;
        uint32_t ref = 0;
        while (true) {
          bool popNext = false;
          if (!(ref & WideNode4::LEAF)) {
            const WideChildren wc = loadWide(nodes,ref);
            const float4 lx = wc.lx, ly = wc.ly, lz = wc.lz;
            const float4 hx = wc.hx, hy = wc.hy, hz = wc.hz;
            const uint4  rr = wc.rr;
            float dd[4]; uint32_t rf[4] = { rr.x, rr.y, rr.z, rr.w };
            const float LX[4] = {lx.x,lx.y,lx.z,lx.w}, LY[4] = {ly.x,ly.y,ly.z,ly.w};
            const float LZ[4] = {lz.x,lz.y,lz.z,lz.w}, HX[4] = {hx.x,hx.y,hx.z,hx.w};
            const float HY[4] = {hy.x,hy.y,hy.z,hy.w}, HZ[4] = {hz.x,hz.y,hz.z,hz.w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const float x0 = fmaf(LX[k],rcp.x,-ood.x), x1 = fmaf(HX[k],rcp.x,-ood.x);
              const float y0 = fmaf(LY[k],rcp.y,-ood.y), y1 = fmaf(HY[k],rcp.y,-ood.y);
              const float z0 = fmaf(LZ[k],rcp.z,-ood.z), z1 = fmaf(HZ[k],rcp.z,-ood.z);
              const float tin
                = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),ray.tMin));
              const float tout
                = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),ray.tMax));
              dd[k] = (tin <= tout) ? tin : INF;
            }
            cswap(dd[0],rf[0],dd[1],rf[1]);
            cswap(dd[2],rf[2],dd[3],rf[3]);
            cswap(dd[0],rf[0],dd[2],rf[2]);
            cswap(dd[1],rf[1],dd[3],rf[3]);
            cswap(dd[1],rf[1],dd[2],rf[2]);
            if (dd[0] == INF) popNext = true;
            else {
              // farthest deepest; the hits are a prefix of dd[1..3]
              const bool v1 = dd[1] != INF, v2 = dd[2] != INF, v3 = dd[3] != INF;
              const int np = (int)v1 + (int)v2 + (int)v3;
              if (sp + 3 <= DEPTH) {
                if (v1) s_ent[sp+np-1] = make_uint2(rf[1],__float_as_uint(dd[1]));
                if (v2) s_ent[sp+np-2] = make_uint2(rf[2],__float_as_uint(dd[2]));
                if (v3) s_ent[sp+np-3] = make_uint2(rf[3],__float_as_uint(dd[3]));
                sp += np;
              } else {
#pragma unroll
                for (int k = 3; k >= 1; k--)
                  if (dd[k] != INF && sp < DEPTH)
                    s_ent[sp++] = make_uint2(rf[k],__float_as_uint(dd[k]));
              }
              ref = rf[0];
            }
          } else {
            const uint32_t ofs = ref & ((1u << WideNode4::OFS_BITS)-1);
            const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
            for (uint32_t i = 0; i < cnt; i++) {
              ray.tMax = fminf(ray.tMax,intersectPrim(ofs+i));
              if (ray.tMax < 0.f) return;
            }
            popNext = true;
          }
          if (popNext) {
            bool found = false;
            while (sp > 0) {
              const uint2 e = s_ent[--sp];
              if (__uint_as_float(e.y) <= ray.tMax) { ref = e.x; found = true; break; }
            }
            if (!found) return;
          }
        }
      }

      /*! two-level traversal: binary BVH over the instances, 4-wide BVHs
          over each instance's triangles. CUT: reject hits on the
          invisible side of the cut plane. filter(TriangleHit) gets
          called for each hit that's closer than the closest one so far,
          and returns whether to accept it. If terminateOnHit is set this
          returns the first hit it finds, not the closest one */
      template<bool CUT, typename Filter>
      __device__ __forceinline__
      TriangleHit trace(rtc::AccelHandle world,
                        vec3f org,
                        vec3f dir,
                        float t0,
                        float t1,
                        bool terminateOnHit,
                        vec4f cutPlane,
                        const Filter &filter)
      {
        __shared__ StackEntry s_ent[SMEM_DEPTH][BLOCK];
        StackEntry l_ent[LOCAL_DEPTH];
        StackEntry *s_my = &s_ent[0][threadIdx.x];
        
        TriangleHit h;
        h.primID = -1;
        h.geomID = 0;
        h.instID = -1;
        h.t      = t1;
        h.barycentrics = vec2f(0.f);
        const InstanceGroup::DeviceRecord *model
          = (const InstanceGroup::DeviceRecord *)world;
        // a world without any valid instances has no records
        if (!model || !model->instanceRecords)
          return h;

        const CutPlane cut{org,dir,cutPlane};
        const Node     *nodes   = model->bvh.nodes;
        const uint32_t *primIDs = model->bvh.primIDs;
        const vec3f rcp(1.f/dir.x,1.f/dir.y,1.f/dir.z);
        const vec3f ood = org * rcp;
        float tmax = fminf(t1,3.402823466e38f);

        int  bestPrim = -1, bestInst = -1;
        int  sp = 0;
        uint64_t admin = loadAdmin(nodes,0);
        while (true) {
          // ---- descend until we've done an instance, or miss both children
          while (true) {
            if (countOf(admin) != 0) {
              // instance leaf; always a single instance
              const uint32_t ofs = offsetOf(admin);
              const int instID = primIDs ? primIDs[ofs] : ofs;
              const InstanceGroup::InstanceRecord *inst
                = model->instanceRecords + instID;
              const vec3f o = xfmPoint(inst->worldToObjectXfm,org);
              vec3f d = xfmVector(inst->worldToObjectXfm,dir);
              if (d.x == 0.f) d.x = 1e-20f;
              if (d.y == 0.f) d.y = 1e-20f;
              if (d.z == 0.f) d.z = 1e-20f;
              const float tBefore = tmax;
              const bool done
                = traverseWide4<CUT>(cut,filter,inst->group,instID,
                                     o,d,t0,tmax,bestPrim,h.barycentrics,
                                     terminateOnHit,sp,s_my,l_ent);
              // hits are only accepted below tmax, so it shrank iff
              // the best hit is in this instance
              if (tmax < tBefore) bestInst = instID;
              if (done) sp = 0;
              break;
            }
            const uint32_t c = offsetOf(admin);
            const float4 *np = (const float4 *)(nodes + c);
            const float4 a0 = __ldg(np+0), a1 = __ldg(np+1);
            const float4 b0 = __ldg(np+2), b1 = __ldg(np+3);
            float tinA, tinB;
            const bool hA = slab(a0,a1,rcp,ood,t0,tmax,tinA);
            const bool hB = slab(b0,b1,rcp,ood,t0,tmax,tinB);
            if (hA && hB) {
              const bool aFirst = tinA <= tinB;
              const StackEntry ent
                = make_uint2(aFirst ? c+1 : c,
                             __float_as_uint(aFirst ? tinB : tinA));
              if (sp < SMEM_DEPTH)
                s_my[sp++*BLOCK] = ent;
              else if (sp < SMEM_DEPTH+LOCAL_DEPTH)
                l_ent[sp++-SMEM_DEPTH] = ent;
              admin = adminOf(aFirst ? a1 : b1);
            } else if (hA) {
              admin = adminOf(a1);
            } else if (hB) {
              admin = adminOf(b1);
            } else
              break;
          }

          // ---- pop the nearest pending node still in front of tmax
          bool found = false;
          while (sp > 0 && !found) {
            --sp;
            const StackEntry ent
              = (sp < SMEM_DEPTH) ? s_my[sp*BLOCK] : l_ent[sp-SMEM_DEPTH];
            if (__uint_as_float(ent.y) > tmax) continue;
            admin = loadAdmin(nodes,ent.x);
            found = true;
          }
          if (!found) break;
        }

        if (bestPrim >= 0) {
          const GeomGroup::Prim prim
            = model->instanceRecords[bestInst].group.prims[bestPrim];
          h.primID = prim.primID;
          h.geomID = prim.geomID;
          h.instID = bestInst;
          h.t      = tmax;
        }
        return h;
      }
    }
#endif

  }
}
