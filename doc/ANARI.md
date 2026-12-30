 # Barney ANARI API Layer: Supported Entities and Parameters

Barney can be driven using two different APIs: ANARI, or Barney
Native. While barney native is not ANARI compliant (and may or may not
offer features not exposed through ANARI), the ANARI API layer
basically follows the ANARI API Spec (see
https://registry.khronos.org/ANARI/specs/1.0/ANARI-1.0.html).

<THIS FILE IS CURRENTLY INCOMPLETE>

## Non-Subtyped Objects

### `Frame` (`anariNewFrame()`)

- `int1 enableDenoising` : If set to 0, denoising will be skipped even
  if support for denoising is enabled during build, and offered by the
  chosen rtc backend. Any other value will turn denoising on
  (conditional upon the chosen backend offering it in the first place)

- `int1 enableUpscaling` : If set to non-zero, renders at half
  resolution and uses the OptiX AI upscaler (UPSCALE2X) for
  full-resolution output. Requires OptiX 8+ and NVIDIA RTX GPU.

## Spatial Fields

### Region of Interest (`structuredRegular`, `nanovdb`, `unstructured`, `blockStructured`)

- `box3 roi` (`ANARI_FLOAT32_BOX3`, default: unbounded) : clips the
  field - and any volume or iso-surface using it - to the given box.
  The box is in the field's object space, ie, after the field's own
  `origin`/`spacing` (or NanoVDB grid transform) have been applied,
  but before any instance transform. This only restricts where the
  field gets sampled: samples inside the box still interpolate values
  that lie outside of it. World, group, etc bounds shrink to the
  box, too. Apps can check for this through the
  `ANARI_VISRTX_SPATIAL_FIELD_REGION_OF_INTEREST` extension.

## Transparency (`matte` and `physicallyBased` materials)

How a surface's `opacity` (and color alpha) gets used depends on
`alphaMode`:

- `opaque`: opacity gets ignored.

- `mask`: hits with an opacity below `alphaCutoff` get rejected, all
  others are fully opaque. This is never stochastic.

- `blend`: along directly visible paths (primary rays, and what
  continues straight behind transparent surfaces) the surface gets
  shaded weighted by its opacity, and a second ray continues behind it
  with the remaining weight. This is done for the first
  `BARNEY_MAX_TRANSPARENCY_STEPS` transparent surfaces along a path;
  that is a cmake option, and defaults to 1. It also only applies to
  the first sample of each pixel, where it makes the biggest difference;
  after that, rendering more samples reduces noise faster than blending
  does. In all other cases (and for all shadow and bounce rays) hits get
  stochastically accepted or rejected with a probability of `opacity`.
  Setting that option to 0 makes all `blend` transparency stochastic.

Each such step can create additional paths, so larger values mean that
fewer of those first samples' primary rays can be in flight at the same time; see
`BARNEY_MAX_RAY_QUEUE_SIZE` below.

Exceptions: `isosurface` geometries with `blend` are always stochastic;
`cone` and `cylinder` geometries currently ignore opacity altogether.

## Ray Queue Size

Barney renders in waves of rays, using ray queues. In every wave,
secondary rays go first, and as many new primary rays get added as is
possible without any risk of later waves overflowing the queue.
Different samples of the same pixel can be part of the same wave.

Queues start with the size that the first frame needs, and grow if later
frames have more pixels or samples, but only up to a maximum that gets
set with the `BARNEY_MAX_RAY_QUEUE_SIZE` cmake option (default: 4194304
rays). Larger frames simply need more waves. This maximum is the total
for all GPUs that together hold one copy of the scene, each of which gets
an equal share. Smaller values reduce memory usage and MPI message sizes,
but require more waves per frame.

How much memory that takes depends on how rays get traced across GPUs:
with cycling each GPU only needs buffers for its own share of the rays,
but with two-stage and all2all it needs buffers for the rays of all GPUs.
If GPU memory is tight, cycling therefore needs by far the least.

## Using Multiple GPUs with MPI

Applications that use barney's MPI device should make sure that each rank
has an active CUDA context on the GPU it is going to use *before* they
call `MPI_Init()`, for example by calling `cudaSetDevice()` and then
allocating a few bytes of GPU memory. Open MPI (at least up to 5.0.10)
otherwise silently disables direct GPU-to-GPU transfers between ranks on
the same node, and copies everything through host memory, which is several
times slower. Barney cannot fix this once MPI is initialized.

Barney picks the method for tracing rays across GPUs by itself: two-stage
if there is exactly one GPU per rank, all ranks together hold one copy of
the scene, and all nodes have the same number of GPUs; and cycling in all
other cases. To use a specific one, set the `BARNEY_CONFIG` environment
variable to `cycling=1`, `two-stage=1`, or `all2all=1` (on all ranks). The
latter two fail if they do not support the given configuration.

## Depth and ID Channels

`channel.depth`, `channel.normal`, and all ID channels describe the
first surface (or volume sample) that a pixel's first sample sees. For
surfaces with transparency that is the first one that is not fully
transparent at that point.

## Lights (`bnLightCreate(<subtype>)`)

### Environment Map/HDRI Light (`hdri`)

- `float scale = 1.f` : Scale factor applied to the value read from
  the `radiance[]` array.
- `float3 direction = (1,0,0)` : Direction that the env map should be
  oriented towards. This effectively 'rotates' the env-map around the
  `up` vector until direction points to the vertical center line of
  the env-map. If orthogonal to up direction will point to exactly the
  center pixel.
- `float3 up = (0,0,1)`: Specifies the logical (world-space) up vector
  for the specified environment map. Will point to the (top) pole of
  the sphere of directions.
- `float3 radiance [][]`: 2D Array of radiance values. The
  `radiance[0][0]` value will appear in the *lower left* of the map.
- `bool visible = true`: Whether primary (camera) rays see the env
  map. If the renderer's `background` (color or image) is set, primary
  rays that miss all geometry always see that `background`, no matter
  what `visible` is. If `background` is not set they see the env map if
  `visible` is true, and the default background (black) if not. In all
  cases the env map illuminates the scene, and shows up in reflections
  and refractions.





