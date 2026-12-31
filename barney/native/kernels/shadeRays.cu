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
                    RayQueue::DD rayQueue)
    {
#if RTC_DEVICE_CODE
      const uint32_t tid = rt.getLaunchIndex().x;
      if (tid >= rayQueue.numRays)
        return;
      /* shading still operates on merged rays; build one from this
         ray and the hit that trace found for it */
      MergedRay ray
        = makeMergedRay(rayQueue.rays[tid]);
      rayQueue.hits.load(tid,ray);
      PathState state  = rayQueue.states[tid];
      const int  generation        = state.generation;
      const bool hadHit            = ray.hadHit();
      const bool writesAuxChannels = ray.writesAuxChannels;
      const float opacity
        = hadHit
        ? ray.hitOpacity
        : 1.f;
      /*! value to be added to the alpha channel; only
          straight-visibility rays ever contribute to that. Throughput
          of those is always gray, since all they ever do is pass
          through transparent surfaces. */
      const float alpha
        = !ray.isStraight
        ? 0.f
        : (state.throughput.x
           * (ray.hadHit()
              ? opacity
              : /* if not hit, alpha comes from what is behind: either a
                   visible env map (always opaque), or the background */
              (world.envMapLight.texture && world.envMapLight.visible)
              ? 1.f
              : state.miss.alpha));
      const float incomingZ = ray.tMax;
      /* this gets written into the normal buffer, so make sure it's
         initialized even if there is no hit */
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
                            rayQueue.rays[tid].tMax);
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
        const int numTransparencyStepsLeft
          = maxTransparencySteps - (generation+1);
        const int sumWeights
          = (haveBounceRay
             ? RayQueue::weightOfBounceRay : 0)
          + (haveTransparencyRay
             ? RayQueue::weightOfStraightRay(numTransparencyStepsLeft) : 0);
        auto &emit = rayQueue.emit;
        int writePos = rt.atomicAdd(&emit.counters->numActive, numRaysToWrite);
        if (sumWeights > 0)
          rt.atomicAdd(&emit.counters->sumWeights, sumWeights);
        /* write shadow ray to output queue, but only if valid */
        if (haveShadowRay) {
          shadowState.generation = generation+1;
          emit.rays[writePos]   = getRay(shadowRay);
          emit.states[writePos] = shadowState;
          ++writePos;
        }
        /* write bounce ray to output queue, but only if valid */
        if (haveBounceRay) {
          state.generation = generation+1;
          emit.rays[writePos]   = getRay(ray);
          emit.states[writePos] = state;
          ++writePos;
        }
        if (haveTransparencyRay) {
          transparencyState.generation = generation+1;
          emit.rays[writePos]   = getRay(transparencyRay);
          emit.states[writePos] = transparencyState;
        }
      }
      const int tileID = int(state.pixelID / pixelsPerTile);
      const int tileOfs = int(state.pixelID % pixelsPerTile);
      vec4f &out = accumTiles[tileID].accum[tileOfs];
      /* tiles got cleared before the first sample, and waves can mix
         different samples of the same pixel, so this always has to
         accumulate */
      if (fragment.x > 0.f)
        rt.atomicAdd(&out.x, fragment.x);
      if (fragment.y > 0.f)
        rt.atomicAdd(&out.y, fragment.y);
      if (fragment.z > 0.f)
        rt.atomicAdd(&out.z, fragment.z);
      /* 'averaging' doesn't really make sense for alpha, so that only
         comes from the first sample; but has to include whatever that
         sample's path finds behind transparent surfaces */
      if (alpha > 0.f
          && (state.isFirstSample || !DO_AUX_CHANNELS_ONLY_ON_FIRST_FRAME))
        rt.atomicAdd(&out.w, alpha);
      
      if (writesAuxChannels) {
        // aux tiles will only get written by the first ray through each
        // pixel (which should be center pixel)
        const HitIDs ids
          = rayQueue.hitIDs
          ? rayQueue.hitIDs[tid]
          : HitIDs();
        accumTiles[tileID].normal[tileOfs] = incomingN;
        if (auxTiles.depth)
          auxTiles.depth[tileID].f[tileOfs]   = hadHit ? incomingZ : BARNEY_INF;
        if (auxTiles.primID)
          auxTiles.primID[tileID].ui[tileOfs] = ids.primID;
        if (auxTiles.objID)
          auxTiles.objID[tileID].ui[tileOfs]  = ids.objID;
        if (auxTiles.instID)
          auxTiles.instID[tileID].ui[tileOfs] = ids.instID;
        if (auxTiles.motion && camera.haveMotionMatrices && hadHit) {
          const int instID = ids.instID;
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
      }
#endif
    }
    
    void Context::shadeRaysLocally(const std::vector<Renderer *> &renderers,
                                   const std::vector<World *> &worlds,
                                   Camera *camera,
                                   FrameBuffer *fb)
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
        rayQueue->beginEmit();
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
                    << "  from " << rayQueue->traced.rays << " + "
                    << rayQueue->tracedStates << std::endl
                    << "  to " << rayQueue->emitRays
                    << " + " << rayQueue->emitStates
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
                     rayQueue->getDD());
      }
      for (auto device : this->devices) {
        SetActiveGPU forDuration(device);
        device->rayQueue->finishEmit();
      }
    }
    
  } // namespace native
} // namespace BARNEY_NS
