// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/cuda/Device.h"
#include "rtcore/cuda/WideBVH.h"
#include <vector>

namespace BARNEY_NS {
  namespace rtc {

    /*! SAH-optimal collapse of a binary into a 4-wide BVH (dynamic
        program after Ylitie et al. 2017, "Efficient incoherent ray
        traversal on GPUs through compressed wide BVHs"). Per binary
        node, C[i-1] = cheapest cover of its subtree with at most i
        child slots of a wide node, where a slot is a wide node (cost
        costNode x area plus its own slots), a leaf of the subtree's
        prims if they are contiguous in BVH order and at most MAX_LEAF
        (cost (costLeaf + costPrim x prims) x area), or the subtree
        split further. Bottom-up on the GPU: a thread starts at each
        binary leaf, and the second child to arrive at a parent
        computes it (as in a bounds refit). */

    // costs relative to that of a wide-node visit
#define costNode 1.f
#define costLeaf .2f
#define costPrim .8f

    struct alignas(16) WideDP {
      float    C[4];        // [i-1]: cost with at most i slots
      uint32_t N, lo, hi;   // prims, prim range [lo,hi) in BVH order
      uint8_t  k[3];        // [j-2]: left share when j slots are split
      uint8_t  flags;       // DP_*
    };
    static_assert(sizeof(WideDP) == 32, "WideDP layout");
    enum { DP_LEAF = 1,     // the single-slot cover is a leaf
           DP_CONTIG = 2,   // prims of the subtree are contiguous
           DP_SPLIT = 4 };  // << (i-2): C[i-1] splits into children

    __device__ inline float halfArea(const cuBQL::box3f &b)
    {
      const float dx = b.upper.x-b.lower.x, dy = b.upper.y-b.lower.y,
        dz = b.upper.z-b.lower.z;
      return dx*dy+dy*dz+dz*dx;
    }

    __global__ void k_wideParents(const cuBQL::bvh3f::Node *bin,
                                  uint32_t numNodes, uint32_t *parent)
    {
      const uint32_t i = threadIdx.x + blockIdx.x*blockDim.x;
      if (i >= numNodes || bin[i].admin.count != 0) return;
      const uint32_t c = (uint32_t)bin[i].admin.offset;
      parent[c] = i; parent[c+1] = i;
    }

    __device__ inline WideDP ldcgDP(const WideDP *p)
    {
      WideDP r;
      ((uint4 *)&r)[0] = __ldcg((const uint4 *)p);
      ((uint4 *)&r)[1] = __ldcg((const uint4 *)p + 1);
      return r;
    }

    __global__ void k_wideDP(const cuBQL::bvh3f::Node *bin, uint32_t numNodes,
                             const uint32_t *parent, uint32_t *arrived,
                             WideDP *dp, int *err)
    {
      uint32_t n = threadIdx.x + blockIdx.x*blockDim.x;
      if (n >= numNodes || bin[n].admin.count == 0) return;
      // cuBQL doesn't use node 1
      if (n != 0 && parent[n] == 0xffffffffu) return;
      {
        const cuBQL::bvh3f::Node &b = bin[n];
        WideDP I;
        I.N = (uint32_t)b.admin.count;
        I.lo = (uint32_t)b.admin.offset; I.hi = I.lo + I.N;
        if (I.N > WideNode4::MAX_LEAF
            || b.admin.offset >= (1ull << WideNode4::OFS_BITS)) *err = 1;
        const float c = halfArea(b.bounds) * (costLeaf + costPrim*I.N);
        for (int i = 0; i < 4; i++) I.C[i] = c;
        I.k[0] = I.k[1] = I.k[2] = 0;
        I.flags = DP_LEAF | DP_CONTIG;
        dp[n] = I;
      }
      while (true) {
        const uint32_t p = parent[n];
        if (p == 0xffffffffu) return;
        __threadfence();
        if (atomicAdd(&arrived[p],1u) == 0) return; // the sibling finishes p
        __threadfence();
        const uint32_t c = (uint32_t)bin[p].admin.offset;
        const WideDP L = ldcgDP(dp+c), R = ldcgDP(dp+c+1);
        const float A = halfArea(bin[p].bounds);
        const float INF = __int_as_float(0x7f800000);
        WideDP I;
        I.N = L.N + R.N;
        I.lo = min(L.lo,R.lo); I.hi = max(L.hi,R.hi);
        const bool contig = (L.flags & R.flags & DP_CONTIG) && (I.hi - I.lo == I.N);
        float dist[5] = { INF, INF, INF, INF, INF };
        I.k[0] = I.k[1] = I.k[2] = 1;
        for (int j = 2; j <= 4; j++)
          for (int k = 1; k < j; k++) {
            const float v = L.C[k-1] + R.C[j-k-1];
            if (v < dist[j]) { dist[j] = v; I.k[j-2] = (uint8_t)k; }
          }
        const float cInner = A*costNode + dist[4];
        const float cLeaf
          = (contig && I.N <= WideNode4::MAX_LEAF
             && I.lo < (1u << WideNode4::OFS_BITS))
          ? A*(costLeaf + costPrim*I.N) : INF;
        I.flags = (contig ? DP_CONTIG : 0) | (cLeaf <= cInner ? DP_LEAF : 0);
        I.C[0] = fminf(cLeaf,cInner);
        for (int i = 2; i <= 4; i++) {
          const bool split = dist[i] < I.C[0];
          if (split) I.flags |= DP_SPLIT << (i-2);
          I.C[i-1] = split ? dist[i] : I.C[0];
        }
        dp[p] = I;
        n = p;
      }
    }

    /*! writes one level of wide nodes (breadth first) from the
        decisions made in k_wideDP: node i of this level takes the
        slots of binary subtree rootsIn[i]; its inner children become
        the next level's roots, and get node IDs nextBase + slot */
    __global__ void k_wideEmitLevel(const cuBQL::bvh3f::Node *bin,
                                    const WideDP *dp, WideNode4 *level,
                                    const int *rootsIn, int nIn,
                                    int *rootsOut, int *nOut,
                                    uint32_t nextBase, bool rootLevel)
    {
      const int i = threadIdx.x + blockIdx.x*blockDim.x;
      if (i >= nIn) return;
      auto isLeaf = [&](int n) { return bin[n].admin.count != 0; };
      const int b = rootsIn[i];
      int slots[4], ns = 0;
      if (isLeaf(b) || (rootLevel && (dp[b].flags & DP_LEAF))) {
        slots[ns++] = b;
      } else {
        // b is a wide node: split its 4 slots down the DP decisions
        struct E { int m, i; bool force; } st[8];
        int sp = 0;
        st[sp++] = { b, 4, true };
        while (sp > 0 && ns < 4) {
          const E e = st[--sp];
          const uint8_t f = dp[e.m].flags;
          if (!isLeaf(e.m) && e.i >= 2
              && (e.force || (f & (DP_SPLIT << (e.i-2))))) {
            const int k = dp[e.m].k[e.i-2];
            const int c = (int)bin[e.m].admin.offset;
            st[sp++] = { c+1, e.i-k, false };
            st[sp++] = { c,   k,     false };
          } else
            slots[ns++] = e.m;
        }
      }
      WideNode4 node;
      for (int k = 0; k < 4; k++) {
        node.pad[k] = 0;
        if (k >= ns) {
          const float E = __int_as_float(0x7f800000); // always a miss
          node.lo[0][k] = node.lo[1][k] = node.lo[2][k] = E;
          node.hi[0][k] = node.hi[1][k] = node.hi[2][k] = E;
          node.ref[k] = WideNode4::EMPTY;
          continue;
        }
        const int s = slots[k];
        const auto &bb = bin[s].bounds;
        node.lo[0][k] = bb.lower.x; node.hi[0][k] = bb.upper.x;
        node.lo[1][k] = bb.lower.y; node.hi[1][k] = bb.upper.y;
        node.lo[2][k] = bb.lower.z; node.hi[2][k] = bb.upper.z;
        if (isLeaf(s) || (dp[s].flags & DP_LEAF)) {
          node.ref[k] = WideNode4::LEAF
            | (dp[s].N << WideNode4::OFS_BITS) | dp[s].lo;
        } else {
          const int slot = atomicAdd(nOut,1);
          rootsOut[slot] = s;
          node.ref[k] = nextBase + (uint32_t)slot;
        }
      }
      const uint32_t gi = nextBase - (uint32_t)nIn + (uint32_t)i;
      const float4 *src = (const float4 *)&node;
      float4 *dst = (float4 *)&level[i];
      for (int c = 0; c < 8; c++)
        dst[wideSlot(c,gi)] = src[c];
    }

    WideNode4 *buildWideBVH(Device *device,
                            const cuBQL::bvh3f::Node *bin,
                            uint32_t numNodes)
    {
      SetActiveGPU forDuration(device);
      const int numBlocks = divRoundUp((int)numNodes,128);
      
      // ------------------------------------------------------------------
      // find the best way to collapse each subtree
      // ------------------------------------------------------------------
      WideDP   *dp = 0;
      uint32_t *parent = 0, *arrived = 0;
      int      *d_err = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&dp,numNodes*sizeof(*dp)));
      BARNEY_CUDA_CALL(Malloc((void**)&parent,numNodes*sizeof(*parent)));
      BARNEY_CUDA_CALL(Malloc((void**)&arrived,numNodes*sizeof(*arrived)));
      BARNEY_CUDA_CALL(Malloc((void**)&d_err,sizeof(int)));
      /* these have to go into the same (non-blocking) stream as the
         kernels: a plain cudaMemset() is asynchronous, too, and could
         otherwise run after them */
      BARNEY_CUDA_CALL(MemsetAsync(parent,0xff,numNodes*sizeof(*parent),
                                   device->stream));
      BARNEY_CUDA_CALL(MemsetAsync(arrived,0,numNodes*sizeof(*arrived),
                                   device->stream));
      BARNEY_CUDA_CALL(MemsetAsync(d_err,0,sizeof(int),device->stream));
      k_wideParents<<<numBlocks,128,0,device->stream>>>
        (bin,numNodes,parent);
      k_wideDP<<<numBlocks,128,0,device->stream>>>
        (bin,numNodes,parent,arrived,dp,d_err);
      int err = 0;
      BARNEY_CUDA_CALL(MemcpyAsync(&err,d_err,sizeof(int),
                                   cudaMemcpyDefault,device->stream));
      device->sync();
      BARNEY_CUDA_CALL(Free(parent));
      BARNEY_CUDA_CALL(Free(arrived));
      BARNEY_CUDA_CALL(Free(d_err));
      if (err) {
        BARNEY_CUDA_CALL(Free(dp));
        return 0;
      }

      // ------------------------------------------------------------------
      // write the wide nodes, level by level
      // ------------------------------------------------------------------
      int *roots[2] = { 0, 0 };
      int *d_nOut = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&roots[0],numNodes*sizeof(int)));
      BARNEY_CUDA_CALL(Malloc((void**)&roots[1],numNodes*sizeof(int)));
      BARNEY_CUDA_CALL(Malloc((void**)&d_nOut,sizeof(int)));
      BARNEY_CUDA_CALL(MemsetAsync(roots[0],0,sizeof(int),device->stream));
      std::vector<std::pair<WideNode4*,int>> levels;
      int n = 1, cur = 0;
      uint32_t base = 0;
      while (n > 0) {
        WideNode4 *level = 0;
        BARNEY_CUDA_CALL(Malloc((void**)&level,n*sizeof(*level)));
        BARNEY_CUDA_CALL(MemsetAsync(d_nOut,0,sizeof(int),device->stream));
        k_wideEmitLevel<<<divRoundUp(n,128),128,0,device->stream>>>
          (bin,dp,level,roots[cur],n,roots[1-cur],d_nOut,base+n,base == 0);
        int nNext = 0;
        BARNEY_CUDA_CALL(MemcpyAsync(&nNext,d_nOut,sizeof(int),
                                     cudaMemcpyDefault,device->stream));
        device->sync();
        levels.push_back({level,n});
        base += n;
        n = nNext;
        cur = 1-cur;
      }
      BARNEY_CUDA_CALL(Free(dp));
      BARNEY_CUDA_CALL(Free(roots[0]));
      BARNEY_CUDA_CALL(Free(roots[1]));
      BARNEY_CUDA_CALL(Free(d_nOut));

      // ------------------------------------------------------------------
      // and put them all into a single array
      // ------------------------------------------------------------------
      WideNode4 *wide = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&wide,(size_t)base*sizeof(*wide)));
      size_t ofs = 0;
      for (auto &level : levels) {
        BARNEY_CUDA_CALL(MemcpyAsync(wide+ofs,level.first,
                                     level.second*sizeof(*wide),
                                     cudaMemcpyDefault,device->stream));
        ofs += level.second;
      }
      device->sync();
      for (auto &level : levels)
        BARNEY_CUDA_CALL(Free(level.first));
      return wide;
    }

  }
}
