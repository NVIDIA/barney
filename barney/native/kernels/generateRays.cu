// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifdef __CUDACC__
# define OWL_DISABLE_TBB
#endif
#include "native/common/barney-common.h"
#include "native/DeviceGroup.h"
#include "native/render/Ray.h"
#include "native/render/RayQueue.h"
#include "native/Camera.h"
#include "native/ImageRegion.h"
#include "native/render/Renderer.h"
#include "native/fb/FrameBuffer.h"
#include "native/FromEnv.h"

namespace BARNEY_NS {
  namespace native {
#if RTC_DEVICE_CODE
    inline __rtc_device
    vec3f uvToWorld(const affine3f &toWorld,
                    float f_x,
                    float f_y) 
    {
      const float phi   = TWO_PI * f_x;
      const float theta = ONE_PI * f_y;
      
      vec3f dir;
      dir.z = cosf(theta);
      dir.x = cosf(phi)*sinf(theta);
      dir.y = sinf(phi)*sinf(theta);
      
      return xfmVector(toWorld,dir);
    }
#endif

    /*! generates the next 'numRays' primary rays for a frame, starting
        with the 'firstRay'th. A frame's rays are ordered by sample
        first, then by tile, then by pixel within that tile. */
    __rtc_global
    void _generateRays(const rtc::ComputeInterface &rt,
                       Camera::DD camera,
                       Renderer::DD renderer,
                       /*! accumID of this frame's first sample */
                       int firstAccumID,
                       /*! full frame buffer size, to check if a given
                         tile's pixel ID is still valid */
                       vec2i fbSize,
                       /*! where to write the rays (and their path
                         states) to */
                       Ray       *raysOut,
                       PathState *statesOut,
                       size_t firstRay,
                       int    numRays,
                       /*! tile descriptors for the tiles that the
                         frame buffer owns on this device; rays
                         should only get generated for these tiles */
                       TileDesc *tileDescs,
                       int       numTiles,
                       bool enablePerRayDebug
                      )
#if !RTC_DEVICE_CODE
      ;
#else
    {
      // ------------------------------------------------------------------
      const int launchID = rt.getLaunchIndex().x;
      if (launchID >= numRays) return;
      const size_t raysPerSample = size_t(numTiles) * pixelsPerTile;
      const size_t rayInFrame    = firstRay + launchID;
      const int accumID    = firstAccumID + int(rayInFrame / raysPerSample);
      const int fbPixelID  = int(rayInFrame % raysPerSample);
      const int tileID     = fbPixelID / pixelsPerTile;
      const int lPixelID   = fbPixelID % pixelsPerTile;

      // if (tileID == 0 && lPixelID == 0)
      //   printf("pixel 0/0, accum %i\n",accumID);

      vec2i tileOffset = tileDescs[tileID].lower;
      int ix = (lPixelID % tileSize) + tileOffset.x;
      int iy = (lPixelID / tileSize) + tileOffset.y;

      MergedRay ray;
      PathState state;
      state.misWeight = 0.f;
      state.pixelID = fbPixelID;
      state.isFirstSample = (accumID == 0);
      Random rand(unsigned(ix+fbSize.x*accumID),
                  unsigned(iy+fbSize.y*accumID));
      ray.rngSeed.seed(ix+accumID*fbSize.x,iy);

      float pixel_u = ((accumID == 0) ? .5f : rand());
      float pixel_v = ((accumID == 0) ? .5f : rand());
      const float pixelNDC_u = ((ix+pixel_u)/float(fbSize.x));
      const float pixelNDC_v = ((iy+pixel_v)/float(fbSize.y));
      const float image_u
        = remapImageRegionCoordinate(camera.imageRegion.x,
                                     camera.imageRegion.z,
                                     pixelNDC_u);
      const float image_v
        = remapImageRegionCoordinate(camera.imageRegion.y,
                                     camera.imageRegion.w,
                                     pixelNDC_v);
      if (camera.type == Camera::PERSPECTIVE) {
        auto &perspective = camera.perspective;
        const float aspect
          = perspective.aspect > 0.f
          ? perspective.aspect
          : fbSize.x / float(fbSize.y);
        ray.org  = perspective.lens_00;
        vec3f ray_dir
          = perspective.dir_00
          + (1.f*aspect*(image_u - .5f)) * perspective.dir_du
          + (1.f*(image_v - .5f)) * perspective.dir_dv;
      
        if (perspective.apertureRadius > 0.f) {
          vec3f lens_du = normalize(perspective.dir_du);
          vec3f lens_dv = normalize(perspective.dir_dv);
          vec3f lensNormal  = cross(lens_du,lens_dv);

          vec3f D = normalize(ray_dir);
          vec3f pointOnImagePlane
            = D * (perspective.focusDistance / fabsf(dot(D,lensNormal)));
          float lu, lv;
          if (accumID == 0) {
            lu = lv = 0.f;
          } else {
            while (true) {
              lu = 2.f*rand()-1.f;
              lv = 2.f*rand()-1.f;
              float f = lu*lu+lv*lv;
              if (f > 1.f) continue;
              break;
            }
          }
          vec3f lensOffset
            = (perspective.apertureRadius * lu) * lens_du
            + (perspective.apertureRadius * lv) * lens_dv;
          ray.org += lensOffset;
          ray_dir = normalize(pointOnImagePlane - lensOffset);
        } else {
          ray_dir = normalize(ray_dir);
        }
        ray.dir = ray_dir;
        ray.org += camera.perspective.nearClip * ray_dir;
      } else if (camera.type == Camera::ORTHOGRAPHIC) {
        auto &orthographic = camera.orthographic;
        ray.dir = normalize(orthographic.dir);
        ray.org
          = orthographic.org_00
          + ((image_u-.5f)*orthographic.aspect*orthographic.height)
          * orthographic.org_du
          + ((image_v-.5f)*orthographic.height)
          * orthographic.org_dv;
      } else if (camera.type == Camera::OMNIDIRECTIONAL) {
        auto &omni = camera.omni;
        ray.org
          = omni.toWorld.p;
        ray.dir =
          uvToWorld(omni.toWorld,image_u,image_v);
      }
      
      ray._dbg        = 0;
      ray.crosshair   = 0;
#ifdef NDEBUG
      // debug prints and crosshairs always off
#else
      if (enablePerRayDebug) {
        int dbg_target_x = fbSize.x/2;
        int dbg_target_y = fbSize.y/2;
        
        bool crossHair_x = (ix == dbg_target_x);
        bool crossHair_y = (iy == dbg_target_y);
        
        ray._dbg
          = (crossHair_x && crossHair_y);
        ray.crosshair
          = (crossHair_x || crossHair_y);
      }
#endif


      ray.clearHit();
      ray.isShadowRay = false;
      ray.isInMedium  = false;
      ray.isStraight            = true;
      /* blending traces two paths, which only pays off for the first
         sample: that way even a single sample per pixel shows clean
         transparency (and alpha channel, which only that sample
         writes), while later ones average out faster by tracing more
         samples instead. */
      ray.canReportTransparency
        = (maxTransparencySteps > 0) && state.isFirstSample;
      ray.isTransparencyRay     = false;
      ray.writesAuxChannels     = (accumID == 0);
      ray.tMax        = 1e30f;
      // Apply cutting plane (disabled if w < -1e28f)
      if (renderer.cutPlane.w > -1e28f) {
        vec3f N = vec3f(renderer.cutPlane.x,
                        renderer.cutPlane.y,
                        renderer.cutPlane.z);
        float d_plane  = renderer.cutPlane.w;
        float dist_org = dot(N, ray.org) + d_plane;
        float denom    = dot(N, ray.dir);
        if (dist_org >= 0.f) {
          // camera on visible side: clip where ray exits the half-space
          if (denom < 0.f) {
            float t_cut  = -dist_org / denom;
            ray.tMax = min(ray.tMax, t_cut);
          }
        } else {
          // camera on invisible side: advance origin to where ray enters
          // the visible half-space, so interior geometry is reachable
          if (denom > 0.f) {
            float t_entry = -dist_org / denom;
            ray.org += t_entry * ray.dir;
            // ray now starts on the plane; tMax stays 1e30f
          } else {
            ray.tMax = 0.f; // ray never enters visible side: show nothing
          }
        }
      }
      // ray.rngSeed     = rand.next;//state;
      state.numDiffuseBounces = 0;
      state.numVolumeBounces = 0;
      if (0 && ray.dbg())
        printf("-------------------------------------------------------\n");
             
      if (1 && ray.dbg())
        printf("======================\nspawned %f %f %f dir %f %f %f\n",
               ray.org.x,
               ray.org.y,
               ray.org.z,
               (float)ray.dir.x,
               (float)ray.dir.y,
               (float)ray.dir.z);

      const float t = (iy+.5f)/float(fbSize.y);
      // for *primary* rays we pre-initialize basecolor to a background
      // color; this way the shaderays function doesn't have to reverse
      // engineer pixel pos etc
      
      vec4f bgColor
        = (renderer.bgColor.w >= 0.f)
        ? renderer.bgColor
        : ((1.0f - t)*vec4f(0.9f, 0.9f, 0.9f,1.f)
           + t *      vec4f(0.15f, 0.25f, .8f,1.f));

      if (renderer.bgTexture) {
        float bg_u = ((ix + pixel_u+.5f) / float(fbSize.x-1.f));
        float bg_v = ((iy + pixel_v+.5f) / float(fbSize.y-1.f));
        vec4f v = rtc::tex2D<vec4f>(renderer.bgTexture, bg_u, bg_v);
        bgColor = v;
      }

      state.miss.color = (const vec3f &)bgColor;
      state.miss.alpha = bgColor.w;
      if (1 && ray.dbg())
        printf("== spawn ray has bg tex %p bg color %f %f %f %f\n",
                                 (void*)renderer.bgTexture,
                                 bgColor.x,
                                 bgColor.y,
                                 bgColor.z,
                                 bgColor.w);
      state.throughput = 1.f;
      
      /* write in reverse order, so that rays of the first sample (the
         only ones that need any hit IDs) are always the last ones in
         the queue */
      const int pos = numRays-1-launchID;
      raysOut[pos]   = getRay(ray);
      statesOut[pos] = state;
    }
#endif
  
    bool Context::generateRays(Camera *camera,
                               const std::vector<Renderer *> &renderers,
                               FrameBuffer *fb,
                               std::vector<size_t> &numGenerated)
    {
      auto getPerRayDebug = [&]()
      {
        const char *fromEnv = getenv("BARNEY_DBG_RENDER");
        return fromEnv && std::stoi(fromEnv);
      };
      static bool enablePerRayDebug = getPerRayDebug();

      assert(fb);
      bool haveAuxRays = false;
      Camera::DD cameraDD = camera->getDD();
      // ------------------------------------------------------------------
      // launch all GPUs to do their stuff
      // ------------------------------------------------------------------
      for (auto device : devices) {
        SetActiveGPU forDuration(device);
        TiledFB  *devFB    = fb->getFor(device);
        RayQueue *rayQueue = device->rayQueue;
        size_t   &numDone  = numGenerated[device->deviceIdx];

        const size_t raysPerSample
          = size_t(devFB->numActiveTilesThisGPU) * pixelsPerTile;
        const size_t raysInFrame
          = raysPerSample * renderers[0]->pathsPerPixel;
        const int numNew
          = (int)std::min(raysInFrame-numDone,
                          (size_t)rayQueue->numPrimaryRaysWeCanAdd
                          (fb->accumID == 0));
        if (FromEnv::logQueues)
          printf("#bn(%i): ## ray queue: adding %i primary rays to %i active\n",
                 device->globalRank(),numNew,rayQueue->numActive);
        if (numNew == 0) continue;

        if (fb->accumID == 0 && numDone < raysPerSample)
          haveAuxRays = true;
        __rtc_launch(//device
                     device->rtc,
                     //kernel
                     _generateRays,
                     // launch config
                     divRoundUp(numNew,1024),1024,
                     // args
                     cameraDD,
                     renderers[device->deviceIdx]->getDD(),
                     (int)fb->accumID,
                     fb->renderPixels,
                     rayQueue->emitRays+rayQueue->numActive,
                     rayQueue->emitStates+rayQueue->numActive,
                     numDone,
                     numNew,
                     devFB->tileDescs,
                     devFB->numActiveTilesThisGPU,
                     enablePerRayDebug
                    );
        numDone             += numNew;
        rayQueue->numActive += numNew;
      }
      // ------------------------------------------------------------------
      // wait for all GPUs' completion
      // ------------------------------------------------------------------
      for (auto device : devices) {
        SetActiveGPU forDuration(device);
        device->rtc->sync();
      }
      return haveAuxRays;
    }

  }
}
