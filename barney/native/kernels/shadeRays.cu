// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/render/Bounce.h"
#include "native/Camera.h"
#include "native/FromEnv.h"
#include "native/GlobalModel.h"
#include "native/fb/FrameBuffer.h"
#include "native/fb/TiledFB.h"
#include "native/render/ShadingInteraction.h"
#include "native/render/RayQueue.h"
#include "native/render/Renderer.h"
#include "native/render/World.h"

namespace BARNEY_NS {
  namespace native {

    __rtc_global
    void _shadeRays(const rtc::ComputeInterface &rt,
                    World::DD world,
                    Renderer::DD renderer,
                    Camera::DD camera,
                    vec2i fbSize,
                    AccumTile *accumTiles,
                    AuxTiles auxTiles,
                    int accumID,
                    RayQueue::DD rayQueue,
                    // SingleQueue readQueue,
                    // int numRays,
                    // SingleQueue writeQueue,
                    // int *d_nextWritePos,
                    int generation)
    {
#if RTC_DEVICE_CODE
      const uint32_t tid = rt.getLaunchIndex().x;
      if (tid >= rayQueue.currentGen.numActive)
        return;
      HitIDs   *hitIDs = rayQueue.currentGen.hitIDs;
      /* shading still operates on merged rays; build one from this
         ray and the hit that trace found for it */
      MergedRay ray
        = makeMergedRay(rayQueue.currentGen.rays[tid],
                        rayQueue.currentGen.hits[tid]);
      PathState state  = rayQueue.currentGen.states[tid];
      const float opacity
        = ray.hadHit()
        ? ray.hitOpacity
        : 1.f;
      /*! value to be written into (or added to) the alpha channel; only
          straight-visibility rays ever contribute to that. Throughput
          of those is always gray, since all they ever do is pass
          through transparent surfaces. */
      const float alpha
        = !ray.isStraight
        ? 0.f
        : (state.throughput.x
           * (ray.hadHit()
              ? opacity
              : /* if not hit, alpha comes from background*/state.miss.alpha));
      const float incomingZ = ray.tMax;
      /* this is used for shading, but for generation==0 is ALSO
         written into the normal buffer, so make sure it's initialized
         even if there is no hit */
      const vec3f incomingN
        = ray.hadHit()
        ? ray.getShadingNormal()
        : vec3f(0.f);
      /*! what we write to / add to the color channel */
      vec3f fragment(0.f);
      MergedRay shadowRay;
      PathState shadowState;
      shadowRay.tMax = -1.f;

      /* if this is a semi-transparent hit, continue behind that surface
         with whatever it lets through, and weigh everything bounce()
         does (emission, shadow ray, and bounce ray) with its opacity.
         note this can't use tMax to tell if there is such a ray: one
         clipped by a cut plane may be left with length 0, but still has
         to come back as a miss, to get its share of the background. */
      MergedRay transparencyRay;
      PathState transparencyState;
      const bool haveTransparencyRay
        = maxTransparencySteps > 0 && opacity < 1.f;
      if (haveTransparencyRay) {
        makeTransparencyRay(transparencyRay,
                            transparencyState,
                            ray,
                            state,
                            rayQueue.currentGen.rays[tid].tMax,
                            generation);
        state.throughput = state.throughput * opacity;
      }

      /* for any given input ray ('ray') this can generate: a)
         possibly, a secondary 'bounce' ray (if so, this will modify
         the 'ray' and 'state' of the incoming ray to store the
         outgoing one; if no, ray.t will be set to <= 0); b) possibly,
         a shadow ray (if so, this will set shadowRay and shadowState;
         if not, it will set shadowRay.tMax to <= 0.f); and c)
         possibly, a fragment that needs to be written to the frame
         buffer (if the path hit an emsssive surface, or a shadow ray
         was found to be not occluded).  */
      bounce(world,
             renderer,
             fragment,
             ray,
             state,
             shadowRay,
             shadowState,
             generation);
#ifndef NDEBUG
      if (ray.crosshair && !ray.dbg())
        fragment = vec3f(1.f, 0.f, 0.f);
#endif
      const bool haveShadowRay = shadowRay.valid();
      const bool haveBounceRay = ray.valid();
      int numRaysToWrite
        = (int)haveShadowRay
        + (int)haveBounceRay
        + (int)haveTransparencyRay;
      if (numRaysToWrite > 0) {
        QueueCounters *counters = rayQueue.nextGen.counters;
        int writePos = rt.atomicAdd(&counters->numActive, numRaysToWrite);
        if (maxTransparencySteps > 0) {
          /* only needed for computing how large the queue has to be */
          if (haveShadowRay)
            rt.atomicAdd(&counters->numShadow, 1);
          if (haveTransparencyRay && transparencyRay.canReportTransparency)
            rt.atomicAdd(&counters->numCanReportTransparency, 1);
        }
        /* write shadow ray to output queue, but only if valid */
        if (haveShadowRay) {
          /* no need to write hitIDs, shadow rays never write those anyway */
          rayQueue.nextGen.rays[writePos]   = getRay(shadowRay);
          rayQueue.nextGen.states[writePos] = shadowState;
          ++writePos;
        }
        /* write bounce ray to output queue, but only if valid */
        if (haveBounceRay) {
          rayQueue.nextGen.rays[writePos]   = getRay(ray);
          rayQueue.nextGen.states[writePos] = state;
          ++writePos;
        }
        if (haveTransparencyRay) {
          rayQueue.nextGen.rays[writePos]   = getRay(transparencyRay);
          rayQueue.nextGen.states[writePos] = transparencyState;
        }
      }
      const int tileID = int(state.pixelID / pixelsPerTile);
      const int tileOfs = int(state.pixelID % pixelsPerTile);
      vec4f &out = accumTiles[tileID].accum[tileOfs];
      if (accumID == 0 && generation == 0) {
        // aux tiles will only get written for first ray through each
        // pixel (which should be center pixel). colors will get
        // accumulated (ie averaged) over multiple frames, but for
        // alpha, normal, and IDs 'averaging' doesn't really make
        // sense
        out = vec4f(fragment.x, fragment.y, fragment.z, alpha);
        accumTiles[tileID].normal[tileOfs] = incomingN;
        if (auxTiles.depth)
          auxTiles.depth[tileID].f[tileOfs]   =
            //incomingZ;
            hitIDs[tid].depth;
        if (auxTiles.primID)
          auxTiles.primID[tileID].ui[tileOfs] = hitIDs[tid].primID;
        if (auxTiles.objID)
          auxTiles.objID[tileID].ui[tileOfs]  = hitIDs[tid].objID;
        if (auxTiles.instID)
          auxTiles.instID[tileID].ui[tileOfs] = hitIDs[tid].instID;
        if (auxTiles.motion && camera.haveMotionMatrices && incomingZ < 1e19f) {
          const int instID = hitIDs[tid].instID;
          const vec3f worldHit = ray.P;
          const vec3f prevWorld =
            world.motionDeltas && instID >= 0 && instID < world.numMotionDeltas
            ? xfmPoint(world.motionDeltas[instID], worldHit)
            : worldHit;
          auto reproject = [](const float *m, vec3f p) {
            const float x = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
            const float y = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
            const float w = m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15];
            const float invW = w != 0.f ? 1.f / w : 0.f;
            return vec2f(x * invW, y * invW);
          };
          const vec2f delta = .5f
            * (reproject(camera.currViewProj, worldHit)
               - reproject(camera.prevViewProj, prevWorld));
          auxTiles.motion[tileID].mv[tileOfs] =
            vec2f(delta.x * fbSize.x, delta.y * fbSize.y);
        }
      } else {
#if DO_AUX_CHANNELS_ONLY_ON_FIRST_FRAME
        /* aux channels only get written in first frame, and by the
           primary ray; but alpha also has to include whatever that
           ray's path finds behind transparent surfaces */
        if (accumID == 0 && alpha > 0.f)
          rt.atomicAdd(&out.w, alpha);
#else
        /* iw - this is debatable: currently alpha channel and aux
           tiles will always get updated/accumulated across multiple
           accumulated frames. this means that after N frames the
           depth channel will show the closest of all N frames' depth
           - and the alpha one the average alpha of all N frames -
           rather than just the first frame's. this may be
           undesirable */
        if (alpha > 0.f)
          rt.atomicAdd(&out.w, alpha);
        if (generation == 0) {
          if (auxTiles.depth && incomingZ < auxTiles.depth[tileID].f[tileOfs])
            auxTiles.depth[tileID].f[tileOfs] = incomingZ;
        }
#endif
        
        /* any non-zero _fragment_ will always get accumulated, for every
           wave and every genertaion */
        if (fragment.x > 0.f)
          rt.atomicAdd(&out.x, fragment.x);
        if (fragment.y > 0.f)
          rt.atomicAdd(&out.y, fragment.y);
        if (fragment.z > 0.f)
          rt.atomicAdd(&out.z, fragment.z);
      }
#endif
    }
    
    /*! computes how many rays shading the given rays can at most
        generate, given the hits that trace found for them */
    __rtc_global
    void _countShadeOutputBound(const rtc::ComputeInterface &rt,
                                const Ray *rays,
                                const Hit *hits,
                                int numRays,
                                int *pBound)
    {
#if RTC_DEVICE_CODE
      const int tid = rt.getLaunchIndex().x;
      if (tid >= numRays) return;
      if (rays[tid].isShadowRay) return;
      const Hit &hit = hits[tid];
      if (hit.bsdfType == PackedBSDF::INVALID) return;
      const bool isTransparent = hit.opacity < 4095;
      rt.atomicAdd(pBound, isTransparent ? 3 : 2);
#endif
    }

    int RayQueue::computeExactShadeOutputBound()
    {
      if (numActive == 0) return 0;
      SetActiveGPU forDuration(device);
      resetWriteQueue();
      const int bs = 1024;
      __rtc_launch(device->rtc,
                   _countShadeOutputBound,
                   divRoundUp(numActive,bs),bs,
                   (const Ray *)traceAndShadeReadQueue.rays,
                   (const Hit *)traceAndShadeReadQueue.hits,
                   numActive,
                   &d_counters->shadeOutputBound);
      device->rtc->copyAsync(h_counters,d_counters,sizeof(QueueCounters));
      device->rtc->sync();
      return h_counters->shadeOutputBound;
    }

    void Context::ensureRayQueuesLargeEnoughForShading(int generation)
    {
      /* without transparency rays every pixel can only ever have one
         bounce and one shadow ray, which is what the queues always have
         space for. With them, the most space is needed when shading
         generation maxTransparencySteps; after that no path can split
         any more, so the number of rays can only go down */
      if (maxTransparencySteps == 0 || generation > maxTransparencySteps)
        return;

      int required = 0;
      for (auto device : devices) {
        RayQueue *rayQueue = device->rayQueue;
        int bound = rayQueue->cheapShadeOutputBound();
        if (bound > rayQueue->size)
          bound = rayQueue->computeExactShadeOutputBound();
        required = std::max(required,bound);
      }
      /* global trace requires that all queues, on all devices and all
         ranks, are of the same size - so all have to grow if any does */
      required = maxAcrossAllRanks(required);
      for (auto device : devices) {
        RayQueue *rayQueue = device->rayQueue;
        if (required > rayQueue->size)
          /* grow by at least 25%, to not re-alloc in every frame if,
             say, the camera slowly moves towards a transparent object */
          rayQueue->growAndKeepActiveRays
            (std::max(required,rayQueue->size+rayQueue->size/4));
      }
    }
    
    void Context::shadeRaysLocally(const std::vector<Renderer *> &renderers,
                                   const std::vector<World *> &worlds,
                                   Camera *camera,
                                   FrameBuffer *fb,
                                   int generation,
                                   uint32_t rngSeed)
    {
      assert(renderers.size() == devices.size());
      assert(worlds.size() == devices.size());
      const Camera::DD devCamera = camera->getDD();
      const vec2i fbSize = fb->getNumPixels();
      for (int did=0;did<devices.size();did++) {
        World *world = worlds[did];
        auto device = devices[did];
        SetActiveGPU forDuration(device);
        RayQueue *rayQueue = device->rayQueue;
        rayQueue->resetWriteQueue();
        const int numRays = rayQueue->numActive;
        if (numRays == 0)
          continue;
        const int bs = 128, nb = divRoundUp(numRays, bs);
        TiledFB *devFB = fb->getFor(device);
        const World::DD devWorld = world->getDD();
        Renderer *renderer = renderers[did];
        const Renderer::DD devRenderer = renderer->getDD();
        if (FromEnv::logQueues)
          std::cout << "#bn" << myRank() << ": ## ray queue kernel SHADE "
                    << std::endl
                    << "  from " << rayQueue->traceAndShadeReadQueue.rays << " + "
                    << rayQueue->traceAndShadeReadQueue.states << std::endl
                    << "  to " << rayQueue->receiveAndShadeWriteQueue.rays
                    << " + " << rayQueue->receiveAndShadeWriteQueue.states
                    << std::endl;
        __rtc_launch(/* device     */device->rtc,
                     /* kernel     */_shadeRays,
                     /* launchdims */ nb, bs,
                     /* -----kernel args ----- */
                     devWorld,
                     devRenderer,
                     devCamera,
                     fbSize,
                     devFB->accumTiles,
                     devFB->auxTiles,
                     (int)fb->accumID,
                     rayQueue->getDD(),
                     generation);
      }
      for (auto device : this->devices) {
        SetActiveGPU forDuration(device);
        device->rtc->sync();
        device->rayQueue->swapAfterShade();
        device->rayQueue->readCounters();
      }
    }
    
  } // namespace native
} // namespace BARNEY_NS
