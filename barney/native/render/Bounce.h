// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <bit>
#include "native/render/Ray.h"
#include "native/render/Renderer.h"
#include "native/render/World.h"

namespace BARNEY_NS {
namespace native {
constexpr int MAX_PATH_DEPTH = 10;
constexpr int MAX_DIFFUSE_BOUNCES = 1;

#if RTC_DEVICE_CODE

inline __rtc_device float safe_eps(float f, vec3f v)
{
  return max(f, 1e-6f * reduce_max(abs(v)));
}

// A diffuse proposal past the diffuse bounce budget is discarded, so its
// density is not part of the continuation estimator.
inline __rtc_device float continuationPdf(
    float pdf, float diffusePdf, bool isDiffuseBudgetSpent)
{
  return isDiffuseBudgetSpent ? max(pdf - diffusePdf, 0.f) : pdf;
}

inline __rtc_device bool hasEnvironment(
    const World::DD &w, const Renderer::DD &r)
{
  return w.envMapLight.texture || r.ambientRadiance > 0.f;
}

inline __rtc_device int lightCount(const World::DD &w, const Renderer::DD &r)
{
  return w.numQuadLights + w.numDirLights + w.numPointLights
      + w.numSpotLights
      + int(hasEnvironment(w, r));
}

inline __rtc_device float environmentProbability(
    const World::DD &w, const Renderer::DD &r, vec3f dir)
{
  if (!hasEnvironment(w, r))
    return 0.f;
  return (w.envMapLight.texture ? w.envMapLight.pdf(dir) : ONE_OVER_FOUR_PI)
      / float(lightCount(w, r));
}

inline __rtc_device bool sampleLights(Light::Sample &s,
    const World::DD &w,
    const Renderer::DD &r,
    vec3f P,
    Random &random)
{
  const int count = lightCount(w, r);
  if (!count)
    return false;
  int index = min(int(random() * count), count - 1);
  s = {};
  s.selectionProbability = 1.f / float(count);
  if (index < w.numQuadLights) {
    const auto &light = w.quadLights[index];
    const vec3f delta =
        light.corner + random() * light.edge0 + random() * light.edge1 - P;
    const float d2 = dot(delta, delta);
    if (!(d2 > 0.f) || !(light.area > 0.f))
      return false;
    s.distance = sqrtf(d2);
    s.direction = delta / s.distance;
    const float cosine = -dot(light.normal, s.direction);
    if (!(cosine > 0.f))
      return false;
    s.radiance = light.emission;
    s.pdf = d2 / (light.area * cosine);
  } else if ((index -= w.numQuadLights) < w.numDirLights) {
    const auto &light = w.dirLights[index];
    s.direction = -light.direction;
    s.distance = BARNEY_INF;
    s.radiance = light.color * light.radiance;
    s.delta = true;
  } else if ((index -= w.numDirLights) < w.numPointLights) {
    const auto &light = w.pointLights[index];
    const vec3f delta = light.position - P;
    const float d2 = dot(delta, delta);
    if (!(d2 > 0.f))
      return false;
    s.distance = sqrtf(d2);
    s.direction = delta / s.distance;
    s.radiance = light.radianceTowards(P) / d2;
    s.delta = true;
  } else if ((index -= w.numPointLights) < w.numSpotLights) {
    // spot light, or ring light (a spot light with a Lambertian disk or
    // annulus as emitter)
    const auto &light = w.spotLights[index];
    vec3f lightP = light.position;
    if (light.area > 0.f) {
      // uniform sample on the (transformed) ring
      const float rho = sqrtf(
          light.innerFrac2 + random() * (1.f - light.innerFrac2));
      const float phi = TWO_PI * random();
      lightP = lightP + (rho * cosf(phi)) * light.du
          + (rho * sinf(phi)) * light.dv;
    }
    const vec3f delta = lightP - P;
    const float d2 = dot(delta, delta);
    if (!(d2 > 0.f))
      return false;
    s.distance = sqrtf(d2);
    s.direction = delta / s.distance;
    const float cosine = -dot(light.axis, s.direction);
    float profile = light.coneWeight(cosine);
    if (light.lambertian)
      profile *= fmaxf(cosine, 0.f);
    if (!(profile > 0.f))
      return false;
    if (light.area > 0.f) {
      // the ring's radiance is that along its axis; the Lambertian
      // cosine is part of the area-to-solid-angle conversion
      s.radiance = light.color * (light.emission * light.coneWeight(cosine));
      s.pdf = d2 / (light.area * cosine);
    } else {
      s.radiance = light.color * (light.emission * profile / d2);
      s.delta = true;
    }
  } else {
    if (w.envMapLight.texture) {
      s = w.envMapLight.sample(random);
      s.selectionProbability = 1.f / float(count);
    } else {
      s.direction = randomDirection(random);
      s.distance = BARNEY_INF;
      s.radiance = vec3f(r.ambientRadiance);
      s.pdf = ONE_OVER_FOUR_PI;
    }
    s.environment = true;
  }
  return s.delta || (s.pdf > 0.f && isfinite(s.pdf));
}

inline __rtc_device vec3f radianceFromEnv(
    const World::DD &w, const Renderer::DD &r, const MergedRay &ray)
{
  const auto &env = w.envMapLight;
  if (!env.texture)
    return vec3f(r.ambientRadiance);
  const vec3f d = normalize(xfmVector(env.toLocal, normalize((vec3f)ray.dir)));
  const vec4f c = rtc::tex2D<vec4f>(env.texture,
      sphericalPhi(d) * ONE_OVER_TWO_PI,
      sphericalTheta(d) * ONE_OVER_PI);
  return env.scale * vec3f(c.x, c.y, c.z);
}

/*! for a straight-visibility ray that found a semi-transparent hit,
    create the ray that continues behind that surface. Has to be called
    _before_ bounce(), which overwrites the incoming ray and state. */
inline __rtc_device void makeTransparencyRay(MergedRay &transparencyRay,
    PathState &transparencyState,
    const MergedRay &ray,
    const PathState &state,
    /*! tMax that 'ray' had before it got traced */
    float incomingTMax)
{
  transparencyRay = ray;
  transparencyRay.isTransparencyRay = 1;
  transparencyRay.writesAuxChannels = 0;
  // straight rays never do anything but pass through surfaces, so
  // generation is also the number of surfaces already passed through
  transparencyRay.canReportTransparency
      = (state.generation + 1) < maxTransparencySteps;

  vec3f N = ray.getGeometricNormal();
  if (dot(N, ray.dir) > 0.f)
    N = -N;
  if (N == vec3f(0.f))
    N = -normalize(ray.dir);
  // Some geometries (capsules) shift their hit point off the surface by up
  // to 1e-5 (relative); have to undo that first to really get behind it.
  const float maxShift = 2e-5f * max(1.f, reduce_max(abs(ray.P)));
  const float shift = clamp(
      dot(ray.P - (ray.org + ray.tMax * ray.dir), N), 0.f, maxShift);
  transparencyRay.org = ray.P - (safe_eps(1e-4f, ray.P) + shift) * N;
  transparencyRay.clearHit(incomingTMax >= 1e29f
      ? incomingTMax
      : max(incomingTMax - ray.tMax, 0.f));
  // must not use the same random numbers as the bounce and shadow rays
  transparencyRay.rngSeed.next(
      std::bit_cast<uint32_t>(ray.tMax) ^ 0x5bd1e995u);

  transparencyState = state;
  transparencyState.throughput = state.throughput * (1.f - ray.hitOpacity);
  transparencyState.numTransparencySteps = state.numTransparencySteps + 1;
}

inline __rtc_device void bounce(const World::DD &world,
    const Renderer::DD &renderer,
    vec3f &fragment,
    MergedRay &ray,
    PathState &state,
    MergedRay &shadowRay,
    PathState &shadowState,
/* primary rays have generation 0, first bounce rays (as well as first
   shadow ray) are generation 1, etc */ 
    int generation)
{
  const bool missed = !ray.hadHit();
  if (ray.isShadowRay) {
    if (missed)
      fragment = (vec3f)state.throughput * (float)state.misWeight;
    ray.markAsInvalid();
    return;
  }
  if (missed) {
    // Only directly visible paths (ie, primary rays, and what continues
    // straight behind transparent surfaces) ever see the background, and an
    // explicitly specified one takes precedence over the env map.
    fragment
      = ray.isStraight
      ? state.throughput * (world.envMapLight.texture && world.envMapLight.visible
         && !renderer.bgSpecified
         ? radianceFromEnv(world, renderer, ray)
         : state.miss.color)
      : state.throughput * radianceFromEnv(world, renderer, ray)
      * (float)state.misWeight;
    ray.markAsInvalid();
    return;
  }
  const vec3f geometricNormal = ray.getGeometricNormal();
  const bool volume = geometricNormal == vec3f(0.f);
  const vec3f V = -normalize((vec3f)ray.dir);
  const bool front = dot(geometricNormal, V) > 0.f;
  const vec3f orientedGeometricNormal = front ? geometricNormal : -geometricNormal;
  const PackedBSDF bsdf = ray.getBSDF();
  const vec3f incoming = state.throughput;
  fragment += incoming * bsdf.getEmission();
  ShadingInteraction interaction;
  interaction.P = ray.P;
  interaction.geometricNormal = orientedGeometricNormal;
  interaction.shadingNormal = ray.getShadingNormal();
  interaction.wo = V;
  interaction.insideMedium = ray.isInMedium;
  const float epsilon = safe_eps(1e-4f, interaction.P);
  Random random(ray.rngSeed, std::bit_cast<uint32_t>(ray.tMax));
  bool canContinue
      = generation - state.numTransparencySteps < MAX_PATH_DEPTH;
  const bool isDiffuseBudgetSpent =
      state.numDiffuseBounces >= MAX_DIFFUSE_BOUNCES;
  // Degenerate surfaces also lack a normal, so only the BSDF type identifies
  // a volume collision.
  const bool isPhaseFunction = bsdf.type == PackedBSDF::TYPE_HGPhase
      || bsdf.type == PackedBSDF::TYPE_SimplePhase;
  if (isPhaseFunction) {
#if BARNEY_USE_MULTI_SCATTERING
    canContinue = canContinue && renderer.volumeMultiScatter
        && state.numVolumeBounces < renderer.maxVolumeBounces;
#else
    canContinue = false;
#endif
  }
  Light::Sample light;
  if (sampleLights(light, world, renderer, interaction.P, random)) {
    const EvalRes e = bsdf.evalProjected(interaction, light.direction);
    const float probability =
        light.selectionProbability * (light.delta ? 1.f : light.pdf);
    if (probability > 0.f && reduce_max(e.value) > 0.f) {
      const vec3f offset =
          volume ? V : (dot(orientedGeometricNormal, light.direction) > 0.f ? orientedGeometricNormal : -orientedGeometricNormal);
      makeShadowRay(shadowRay,
          shadowState,
          directLightContribution(incoming, e, light.radiance, probability,
              light.environment && canContinue
                  ? continuationPdf(e.pdf, e.diffusePdf, isDiffuseBudgetSpent)
                  : 0.f),
          interaction.P + epsilon * offset,
          light.direction,
          light.distance * (1.f - 2.f * epsilon));
      shadowRay.rngSeed = ray.rngSeed;
      ray.rngSeed.next(std::bit_cast<uint32_t>(ray.tMax));
      shadowRay._dbg = ray._dbg;
      shadowRay.crosshair = ray.crosshair;
      shadowState.pixelID = state.pixelID;
    }
  }
  ray.markAsInvalid();
  if (!canContinue)
    return;
  ScatterResult s;
  bsdf.scatter(s, interaction, random);
  if (!s.valid())
    return;
  const bool transmission = (s.event == ScatterResult::TRANSMISSION);
  if (!volume
      && (transmission
          ? dot(orientedGeometricNormal, s.dir) >= 0.f
          : dot(orientedGeometricNormal, s.dir) <= 0.f))
    return;
  if (s.event == ScatterResult::VOLUME_EVENT)
    state.numVolumeBounces = state.numVolumeBounces + 1;
  if (s.type == ScatterResult::DIFFUSE) {
    if (isDiffuseBudgetSpent)
      return;
    state.numDiffuseBounces = state.numDiffuseBounces + 1;
  }
  ray.clearHit();
  ray.isStraight            = 0;
  ray.canReportTransparency = 0;
  ray.isTransparencyRay     = 0;
  ray.writesAuxChannels     = 0;
  ray.tMax = BARNEY_INF;
  ray.dir = normalize(s.dir);
  ray.org = interaction.P
      + epsilon * (volume ? (vec3f)ray.dir : (transmission ? -orientedGeometricNormal : orientedGeometricNormal));
  if (transmission)
    ray.isInMedium = !ray.isInMedium;
  state.throughput = incoming * s.weight;
  const float lightPdf = environmentProbability(world, renderer, ray.dir);
  // Without a competing environment density the weight is irrelevant, and
  // dividing by a fully diffuse density would not be finite.
  state.misWeight = (s.delta || lightPdf == 0.f)
      ? 1.f
      : s.pdf / (continuationPdf(s.pdf, s.diffusePdf, isDiffuseBudgetSpent)
            + lightPdf);
}
#endif

} // namespace native
} // namespace BARNEY_NS
