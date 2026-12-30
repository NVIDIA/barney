// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/common/half.h"
#include "native/common/PackedNormal.h"
#include "native/render/Hits.h"
#include "native/packedBSDF/PackedBSDF.h"
#include "native/common/random.h"
#include <bit>

namespace BARNEY_NS {
  namespace native {
    /* path state/shade info that does _not_ go over the network */

#define NEW_RNG 1

    /*! how many semi-transparent surfaces a 'straight visibility' path
        can pass through with proper blending; after that (and for all
        other rays, and all but the first sample of a pixel) transparency is handled by stochastically accepting
        or rejecting hits. 0 means all transparency is stochastic. */
    constexpr int maxTransparencySteps = BARNEY_MAX_TRANSPARENCY_STEPS;

    /*! surfaces with less opacity than this count as fully
        transparent, and never report any hits */
    constexpr float minOpacity = 1e-3f;

    struct PathState {
      // HDR lighting and path weights must not be limited to half range.
      vec3f    throughput;
      int32_t  pixelID;
      float    misWeight;
      struct {
        vec3f color;
        float alpha;
      } miss;
      int      numDiffuseBounces;
      int      numVolumeBounces;
      /*! how many semi-transparent surfaces this path went straight
          through (by blending, not by rejected hits) before it got
          here. those do not count towards max path depth */
      int      numTransparencySteps = 0;
      /*! number of ray segments this path had before this one; primary
          rays are generation 0. Waves can contain rays of different
          generations, so this has to be tracked per path */
      int      generation = 0;
      /*! whether this path belongs to the first sample since the last
          accumulation reset; only those write the alpha channel */
      bool     isFirstSample = false;
    };

    /*! what the all2all and two-stage modes send to the other ranks
        to trace: everything of a MergedRay that trace reads */
    struct Ray {
      vec3f    org;
      vec3f    dir;
      float    tMax;
      struct {
        uint32_t isInMedium : 1;
        uint32_t isShadowRay: 1;
        uint32_t dbg        : 1;
        uint32_t crosshair  : 1;
        /*! see MergedRay */
        uint32_t isStraight : 1;
        uint32_t canReportTransparency : 1;
        uint32_t isTransparencyRay : 1;
        uint32_t writesAuxChannels : 1;
      };
      /*! volumes and other stochastic geometry draw their random
          numbers from it; without it, the rays traced for other ranks
          share whatever seed was in the staging queue. Last, so its
          8-byte alignment adds no padding (40 bytes, not 48) */
      RNGSeed  rngSeed;
    };

#if RTC_DEVICE_CODE
    inline __rtc_device vec3f normalizeSurfaceNormal(vec3f n)
    {
      // Scaling first avoids float overflow/underflow for valid inverse
      // transforms. Preserve the zero normal that identifies volume hits.
      const float scale = max(fabsf(n.x),max(fabsf(n.y),fabsf(n.z)));
      if (scale == 0.f) return n;
      n = n / scale;
      return normalize(n);
    }
#endif

    struct MergedRay {
#if RTC_DEVICE_CODE
      inline __rtc_device void setVolumeHit(vec3f P, float t, vec3f albedo,
                                            float anisotropy,
                                            float scatteringAlbedo);
      inline __rtc_device void setVolumeHitWithEmission(vec3f P, float t,
                                                        vec3f albedo,
                                                        float anisotropy,
                                                        float scatteringAlbedo,
                                                        vec3f emission);
      inline __rtc_device void setVolumeHit(vec3f P, float t, vec3f albedo);
      inline __rtc_device PackedBSDF getBSDF() const;
      inline __rtc_device void setHit(vec3f P, vec3f N, float t,
                                    const PackedBSDF &packedBSDF,
                                    vec3f geometricNormal = vec3f(0.f));
      
      inline __rtc_device bool hadHit() const { return bsdfType != PackedBSDF::INVALID; }
      inline __rtc_device void clearHit(float newTMax = BARNEY_INF)
      { bsdfType = PackedBSDF::INVALID; tMax = newTMax; }
      
      inline __rtc_device void packNormal(vec3f N);
      inline __rtc_device vec3f unpackNormal() const;
      inline __rtc_device vec3f getShadingNormal() const  { return unpackNormal(); }
      inline __rtc_device vec3f getGeometricNormal() const
      { return geometricNormal; }

      inline __rtc_device void markAsInvalid() { tMax = -1.f; }
      inline __rtc_device bool valid() const { return tMax > 0.f; };
#endif

      vec3f   org;
      vec3f   dir;
      float   tMax;
      RNGSeed rngSeed;

      vec3f       P;
      PackedNormal shadingNormal;
      PackedNormal geometricNormal;
      struct {
        uint16_t bsdfType   : 4;
        uint16_t isInMedium : 1;
        uint16_t isShadowRay: 1;
        uint16_t crosshair  : 1;
        uint16_t _dbg       : 1;
        /*! this is a 'straight visibility' ray, ie, a primary ray, or
            the continuation of one behind a transparent surface; not
            set for shadow rays or anything that got scattered */
        uint16_t isStraight : 1;
        /*! semi-transparent surfaces should report their hits, with
            opacity, rather than stochastically accept/reject them. Only
            ever set on straight rays of a pixel's first sample, and
            only for the first maxTransparencySteps generations of a
            path */
        uint16_t canReportTransparency : 1;
        /*! this ray started right behind a transparent surface */
        uint16_t isTransparencyRay : 1;
        /*! this is the primary ray of a pixel's first sample, whose hit
            gets written into the depth, normal, ID, etc channels */
        uint16_t writesAuxChannels : 1;
      };
      /*! opacity of the current hit; always 1 unless the ray
          has canReportTransparency set */
      float hitOpacity;
      inline __rtc_device bool dbg() const {
        return _dbg;
      }
      
      PackedBSDF::Data hitBSDF;
    };
  
#if RTC_DEVICE_CODE
    inline __rtc_device PackedBSDF MergedRay::getBSDF() const
    {
      return PackedBSDF((PackedBSDF::Type)bsdfType,hitBSDF);
    }
    
    inline __rtc_device void MergedRay::setHit(vec3f P, vec3f N, float t,
                                       const PackedBSDF &packedBSDF,
                                       vec3f geometricNormal)
    {
      this->packNormal(N);
      const vec3f ng = normalizeSurfaceNormal(geometricNormal);
      this->geometricNormal = dot(ng,ng) > 0.f
        ? ng : normalizeSurfaceNormal(N);
      this->hitBSDF   = packedBSDF.data;
      this->bsdfType  = packedBSDF.type;
      this->tMax      = t;
      this->P         = P;
      this->hitOpacity = 1.f;
    }
    
    inline __rtc_device
    void MergedRay::setVolumeHit(vec3f P,
                           float t,
                           vec3f albedo,
                           float anisotropy,
                           float scatteringAlbedo)
    {
      if (this->dbg()) printf("setting volume hit %f %f %f g=%f\n",
                            albedo.x, albedo.y, albedo.z, anisotropy);
      setHit(P, vec3f(0.f), t,
             packedBSDF::HGPhase(albedo, scatteringAlbedo, anisotropy));
    }

    inline __rtc_device
    void MergedRay::setVolumeHitWithEmission(vec3f P,
                                       float t,
                                       vec3f albedo,
                                       float anisotropy,
                                       float scatteringAlbedo,
                                       vec3f emission)
    {
      packedBSDF::HGPhase phase(albedo, scatteringAlbedo, anisotropy);
      (vec3f&)phase.emission = emission;
      setHit(P, vec3f(0.f), t, phase);
    }

    inline __rtc_device void MergedRay::setVolumeHit(vec3f P,
                                             float t,
                                             vec3f albedo)
    {
      if (this->dbg()) printf("setting volume hit %f %f %f\n",
                            albedo.x, albedo.y, albedo.z);
      setHit(P, vec3f(0.f), t, packedBSDF::SimplePhase(albedo));
    }

    inline __rtc_device vec3f directLightContribution(vec3f incoming,
                                                      const EvalRes &bsdf,
                                                      vec3f radiance,
                                                      float lightProbability,
                                                      float competingPdf)
    {
      // competingPdf folds MIS into the denominator: it is the density of
      // the eligible continuation estimator, zero when there is none.
      return incoming * (bsdf.value / (lightProbability + competingPdf))
          * radiance;
    }

    inline __rtc_device
    void makeShadowRay(MergedRay &ray,
                       PathState &state,
                       vec3f _tp, vec3f _org, vec3f _dir, float len)
    {
      ray.bsdfType = PackedBSDF::INVALID;
      ray.isShadowRay = 1;
      ray.isStraight            = 0;
      ray.canReportTransparency = 0;
      ray.isTransparencyRay     = 0;
      ray.writesAuxChannels     = 0;
      // iw: issue #66: initialize the dbg and crosshair flags; they
      // can still be overwritten but shouldn't be left uninitialized.
      ray._dbg        = 0;
      ray.crosshair   = 0;

      ray.dir = _dir;
      ray.org = _org;
      ray.tMax = len;
      state.throughput = _tp;
      state.misWeight = 1.f;
    }

    inline __rtc_device void MergedRay::packNormal(vec3f N)
    {
      this->shadingNormal = normalizeSurfaceNormal(N);
    }
  
    inline __rtc_device vec3f MergedRay::unpackNormal() const
    { return shadingNormal; }

    /*! the ray queue stores rays and hits separately, but the device
        programs (trace, intersection, shading) still operate on
        MergedRays; these helpers convert between the two. */

    /*! the ray part of a merged ray; note that this takes the merged
        ray's _current_ tMax, so after shading (where tMax is the new
        ray's length) this is the outgoing ray */
    inline __rtc_device Ray getRay(const MergedRay &mr)
    {
      Ray ray;
      ray.org         = mr.org;
      ray.dir         = mr.dir;
      ray.tMax        = mr.tMax;
      ray.isInMedium  = mr.isInMedium;
      ray.isShadowRay = mr.isShadowRay;
      ray.dbg         = mr._dbg;
      ray.crosshair   = mr.crosshair;
      ray.isStraight            = mr.isStraight;
      ray.canReportTransparency = mr.canReportTransparency;
      ray.isTransparencyRay     = mr.isTransparencyRay;
      ray.writesAuxChannels     = mr.writesAuxChannels;
      ray.rngSeed     = mr.rngSeed;
      return ray;
    }

    /*! a merged ray for the given ray, with no hit yet */
    inline __rtc_device MergedRay makeMergedRay(const Ray &ray)
    {
      MergedRay mr;
      mr.org         = ray.org;
      mr.dir         = ray.dir;
      mr.rngSeed     = ray.rngSeed;
      mr.isInMedium  = ray.isInMedium;
      mr.isShadowRay = ray.isShadowRay;
      mr._dbg        = ray.dbg;
      mr.crosshair   = ray.crosshair;
      mr.isStraight            = ray.isStraight;
      mr.canReportTransparency = ray.canReportTransparency;
      mr.isTransparencyRay     = ray.isTransparencyRay;
      mr.writesAuxChannels     = ray.writesAuxChannels;
      mr.hitOpacity  = 1.f;
      mr.clearHit(ray.tMax);
      return mr;
    }

    // ------------------------------------------------------------------
    // Hits
    // ------------------------------------------------------------------

    inline __rtc_device float Hits::getDistance(size_t i) const
    { return std::bit_cast<float>(wordsOf(i)[0]); }

    inline __rtc_device bool Hits::isMiss(size_t i) const
    { return (wordsOf(i)[6] & 0xffff) == PackedBSDF::INVALID; }

    inline __rtc_device void Hits::setMiss(size_t i, float tMax) const
    {
      uint32_t *const words = wordsOf(i);
      words[0] = std::bit_cast<uint32_t>(tMax);
      words[6] = PackedBSDF::INVALID;
    }

    inline __rtc_device
    void Hits::copy(size_t i, const Hits &from, size_t j) const
    {
      uint32_t       *const dst = wordsOf(i);
      const uint32_t *const src = from.wordsOf(j);
      const int numWords = stride / sizeof(uint32_t);
      for (int w=0;w<numWords;w++)
        dst[w] = src[w];
    }

    inline __rtc_device
    void Hits::store(size_t i, const MergedRay &ray) const
    {
      if (!ray.hadHit()) {
        setMiss(i,ray.tMax);
        return;
      }
      uint32_t *words = wordsOf(i);
      const uint32_t *const bsdf = ray.hitBSDF.words;
      words[0] = std::bit_cast<uint32_t>(ray.tMax);
      words[1] = std::bit_cast<uint32_t>(ray.P.x);
      words[2] = std::bit_cast<uint32_t>(ray.P.y);
      words[3] = std::bit_cast<uint32_t>(ray.P.z);
      words[4] = ray.shadingNormal.bits;
      words[5] = ray.geometricNormal.bits;
      words[6] = uint32_t(ray.bsdfType)
        | (uint32_t(ray.hitOpacity * 65535.f + .5f) << 16);
      for (int w=0;w<4;w++)
        words[7+w] = bsdf[w];

      if (features == 0) return;
      words += numBaseWords;
      const bool isPBR = ray.bsdfType == PackedBSDF::TYPE_PhysicallyBased;
      /* order and offsets are those of the parts of PhysicallyBased */
      auto storePart = [&](uint32_t feature, int ofs, int count) {
        if (!(features & feature)) return;
        if (isPBR)
          for (int w=0;w<count;w++)
            words[w] = bsdf[ofs+w];
        words += count;
      };
      storePart(HIT_HAS_MAPPED_NORMAL,4,1);
      storePart(HIT_HAS_TRANSMISSION, 5,2);
      storePart(HIT_HAS_CLEARCOAT,    7,2);
      storePart(HIT_HAS_SHEEN,        9,2);
      storePart(HIT_HAS_IRIDESCENCE, 11,2);
      storePart(HIT_HAS_EMISSION,    13,3);
      if ((features & HIT_HAS_EMISSION)
          && ray.bsdfType == PackedBSDF::TYPE_HGPhase)
        for (int w=0;w<3;w++)
          words[w-3] = bsdf[4+w];
    }

    inline __rtc_device
    void Hits::load(size_t i, MergedRay &ray) const
    {
      const uint32_t *words = wordsOf(i);
      ray.tMax       = std::bit_cast<float>(words[0]);
      ray.bsdfType   = words[6] & 0xf;
      ray.hitOpacity = 1.f;
      if (!ray.hadHit())
        return;

      ray.P = vec3f(std::bit_cast<float>(words[1]),
                    std::bit_cast<float>(words[2]),
                    std::bit_cast<float>(words[3]));
      ray.shadingNormal.bits   = words[4];
      ray.geometricNormal.bits = words[5];
      ray.hitOpacity = (words[6] >> 16) / 65535.f;
      uint32_t *const bsdf = ray.hitBSDF.words;
      for (int w=0;w<4;w++)
        bsdf[w] = words[7+w];

      if (ray.bsdfType == PackedBSDF::TYPE_HGPhase) {
        const uint32_t *const emission
          = words + stride/sizeof(uint32_t) - 3;
        for (int w=0;w<3;w++)
          bsdf[4+w] = (features & HIT_HAS_EMISSION) ? emission[w] : 0;
      }
      if (ray.bsdfType != PackedBSDF::TYPE_PhysicallyBased)
        return;

      /* anything this doesn't have has no effect if it's zero, except
         for the normal, and for ior (which must not be) */
      words += numBaseWords;
      auto loadPart = [&](uint32_t feature, int ofs, int count) {
        const bool haveIt = features & feature;
        for (int w=0;w<count;w++)
          bsdf[ofs+w] = haveIt ? words[w] : 0;
        if (haveIt) words += count;
      };
      loadPart(HIT_HAS_MAPPED_NORMAL,4,1);
      loadPart(HIT_HAS_TRANSMISSION, 5,2);
      loadPart(HIT_HAS_CLEARCOAT,    7,2);
      loadPart(HIT_HAS_SHEEN,        9,2);
      loadPart(HIT_HAS_IRIDESCENCE, 11,2);
      loadPart(HIT_HAS_EMISSION,    13,3);
      if (!(features & HIT_HAS_MAPPED_NORMAL))
        ray.hitBSDF.physicallyBased.normal = ray.shadingNormal;
      if (!(features & HIT_HAS_CLEARCOAT))
        ray.hitBSDF.physicallyBased.clearcoatNormal = ray.shadingNormal;
      if (!(features & HIT_HAS_TRANSMISSION))
        ray.hitBSDF.physicallyBased.ior = 1.5f;
    }

    inline __rtc_device
    bool boxTest(vec3f org, vec3f dir,
                 float &t0, float &t1,
                 const box3f &box)
    {
      vec3f t_lo = (box.lower - org) * rcp(dir);
      vec3f t_hi = (box.upper - org) * rcp(dir);
      vec3f t_nr = min(t_lo,t_hi);
      vec3f t_fr = max(t_lo,t_hi);
      t0 = max(t0,reduce_max(t_nr));
      t1 = min(t1,reduce_min(t_fr));
      return t0 <= t1;
    }

    inline __rtc_device
    bool boxTest(const MergedRay &ray,
                 range1f &tRange,
                 const box3f &box)
    {
      vec3f org = ray.org;
      vec3f dir = ray.dir;
      return boxTest(org,dir,tRange.lower,tRange.upper,box);
    }

    inline __rtc_device
    bool boxTest(float &t0, float &t1,
                 box3f box,
                 const vec3f org,
                 const vec3f dir)
    {
      vec3f t_lo = (box.lower - org) * rcp(dir);
      vec3f t_hi = (box.upper - org) * rcp(dir);
      vec3f t_nr = min(t_lo,t_hi);
      vec3f t_fr = max(t_lo,t_hi);
      t0 = max(t0,reduce_max(t_nr));
      t1 = min(t1,reduce_min(t_fr));
      return t0 <= t1;
    }

    inline __rtc_device
    bool boxTest(float &t0, float &t1,
                 box4f box,
                 const vec3f org,
                 const vec3f dir)
    {
      return boxTest(t0,t1,box3f({box.lower.x,box.lower.y,box.lower.z},
                                 {box.upper.x,box.upper.y,box.upper.z}),
                     org,dir);
    }
#endif
    
  }  
}
