// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file WideBVH.h 4-wide BVH over the triangles of a triangle group,
    used by the triangles-only trace kernels (see TrianglesTrace.h) */

#pragma once

#include "rtcore/cudaCommon/Device.h"
#include <cuBQL/bvh.h>

namespace BARNEY_NS {
  namespace rtc {

    struct Device;
    
    /*! 4-wide BVH node. One 128-byte node = one cache line: the 4
        children's boxes in SoA order, plus 4 child refs:
        - inner child: index of its wide node (< EMPTY)
        - leaf: LEAF | count << OFS_BITS | offset into the BVH-ordered prims
        - EMPTY: unused slot; its box is all +inf, which every ray with
          a finite tMax misses.
        
        Nodes are stored 'swizzled': 16-byte chunk c of node i is in
        slot c ^ (i & 7) (see wideSlot()). Without that, all threads of
        a warp read the same offsets of different nodes, and thus
        always hit the same L1 data banks. */
    struct alignas(128) WideNode4 {
      enum : uint32_t {
        LEAF     = 0x80000000u,
        OFS_BITS = 27,
        MAX_LEAF = 15,
        EMPTY    = 0x7fffffffu
      };
      float    lo[3][4];   // [axis][child]
      float    hi[3][4];
      uint32_t ref[4];
      uint32_t pad[4];
    };
    static_assert(sizeof(WideNode4) == 128, "WideNode4 must be one cache line");

    /*! which 16-byte slot of node 'nodeID' its 16-byte chunk c is in */
    inline __host__ __device__
    uint32_t wideSlot(uint32_t c, uint32_t nodeID)
    { return c ^ (nodeID & 7u); }

    /*! collapses the given (device-side) binary BVH into a 4-wide one
        that has the same leaves, or merged ones; the caller has to free
        the returned (device) memory. Returns null if a leaf doesn't
        fit the child ref encoding. */
    WideNode4 *buildWideBVH(Device *device,
                            const cuBQL::bvh3f::Node *nodes,
                            uint32_t numNodes);

  }
}
