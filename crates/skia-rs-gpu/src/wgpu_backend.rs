//! WebGPU backend implementation using wgpu.

use crate::command::{CommandBuffer, DrawCommand};
use crate::pipeline::{
    BlendFactor as CrateBlendFactor, BlendOperation as CrateBlendOperation,
    BlendState as CrateBlendState, ColorWriteMask, IndexFormat as CrateIndexFormat, PipelineKey,
    PrimitiveTopology as CratePrimitiveTopology, RenderPipelineDescriptor,
    VertexFormat as CrateVertexFormat,
};
use crate::{
    GpuAdapterInfo, GpuBackendType, GpuCaps, GpuContext, GpuDeviceType, GpuError, GpuResult,
    GpuSurface, GpuSurfaceProps, RenderPassDescriptor, TextureFormat,
};
use parking_lot::Mutex;
use skia_rs_core::Color;
use std::collections::HashMap;
use std::sync::Arc;

/// Run `f` inside wgpu error scopes and turn any captured validation or
/// out-of-memory error into an `Err(message)`.
///
/// Without a scope, wgpu routes such errors to the device's *uncaptured
/// error* handler, which panics by default -- so an API returning
/// `GpuResult` would abort instead of reporting. On wasm32 the scope result
/// is only available asynchronously, so there `f` runs unscoped (errors go
/// to the browser's uncaptured-error event rather than a panic).
///
/// wgpu keeps one error-scope stack per *device*, not per thread. Two
/// threads running scoped operations on the same device at the same time
/// therefore share the stack: an error raised by one may be reported to the
/// other (or to neither). Nothing is unsound, but callers that need
/// reliable error attribution must not use one device's executors,
/// surfaces and image backend from several threads at once; separate
/// devices are independent.
fn with_error_scope<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = f();
        let validation = pollster::block_on(device.pop_error_scope());
        let out_of_memory = pollster::block_on(device.pop_error_scope());
        validation
            .or(out_of_memory)
            .map_or_else(|| Ok(value), |error| Err(error.to_string()))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = device;
        Ok(f())
    }
}

/// Sample counts every WebGPU implementation supports for render targets.
/// Other counts need `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, which this
/// crate does not request.
const SUPPORTED_SAMPLE_COUNTS: [u32; 2] = [1, 4];

/// Check surface properties before they reach wgpu (where an invalid value
/// is a validation error, i.e. a panic by default).
fn validate_surface_props(props: &GpuSurfaceProps, max_dimension: u32) -> GpuResult<()> {
    if props.width == 0 || props.height == 0 {
        return Err(GpuError::SurfaceCreation(format!(
            "surface size {}x{} must be non-zero",
            props.width, props.height
        )));
    }
    if props.width > max_dimension || props.height > max_dimension {
        return Err(GpuError::SurfaceCreation(format!(
            "surface size {}x{} exceeds the device limit of {max_dimension}",
            props.width, props.height
        )));
    }
    if !SUPPORTED_SAMPLE_COUNTS.contains(&props.sample_count) {
        return Err(GpuError::SurfaceCreation(format!(
            "unsupported sample count {} (supported: 1, 4)",
            props.sample_count
        )));
    }
    Ok(())
}

/// Number of bytes a caller-provided pixel buffer must hold for `height`
/// rows of `row_len` bytes laid out `stride` bytes apart, or `None` if the
/// layout is invalid (`stride < row_len` with more than one row, or the size
/// overflows).
fn required_pixel_bytes(row_len: usize, height: usize, stride: usize) -> Option<usize> {
    if height == 0 || row_len == 0 {
        return Some(0);
    }
    // A single row never advances by the stride, so any stride is fine.
    if stride < row_len && height > 1 {
        return None;
    }
    (height - 1).checked_mul(stride)?.checked_add(row_len)
}

/// Round a row length up to wgpu's buffer-copy row alignment.
// Only the (non-wasm) synchronous read-back paths need this.
#[cfg(any(not(target_arch = "wasm32"), test))]
const fn padded_row_bytes(unpadded: u32) -> Option<u32> {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded.div_ceil(align).checked_mul(align)
}

/// True if a device created with `limits` on an adapter with the given
/// downlevel `flags` can run compute shaders.
///
/// Downlevel adapters (GLES 3.0, WebGL2) have no compute stage at all, and a
/// device created with the downlevel limit sets has every compute limit at
/// zero even on an adapter that could do better -- reporting
/// `compute_support: true` there sent callers down a path whose first
/// compute pipeline fails validation.
const fn compute_supported(flags: wgpu::DownlevelFlags, limits: &wgpu::Limits) -> bool {
    flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        && limits.max_compute_workgroups_per_dimension > 0
        && limits.max_compute_invocations_per_workgroup > 0
}

/// How a [`WgpuContext`] creates its wgpu instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WgpuContextOptions {
    /// Backends wgpu may pick an adapter from. Default: all.
    pub backends: wgpu::Backends,
    /// Pass object labels to the driver (`wgpu::InstanceFlags::DEBUG`), so
    /// that tools such as `RenderDoc` show them. Default: `false`, in every
    /// build profile.
    ///
    /// On Vulkan this flag enables `VK_EXT_debug_utils`, and wgpu then
    /// names every object it creates through
    /// `vkSetDebugUtilsObjectNameEXT`. The Vulkan loader's implementation
    /// of that call walks its list of instances without a lock, so it can
    /// crash (a null dereference inside `libvulkan.so`) when another thread
    /// creates or drops a context at the same moment. Turn this on only in
    /// a process that keeps a single context, or that never creates or
    /// drops one while another thread is using one. With it off, Vulkan
    /// validation-layer messages are not logged either (wgpu's own
    /// validation, which is what the `Result`s of this module report, is
    /// unaffected).
    ///
    /// wgpu's environment override still applies: `WGPU_DEBUG=1` turns the
    /// flag on (and `WGPU_VALIDATION` controls the validation layer)
    /// whatever this field says.
    pub debug_labels: bool,
}

impl Default for WgpuContextOptions {
    fn default() -> Self {
        Self {
            backends: wgpu::Backends::all(),
            debug_labels: false,
        }
    }
}

impl WgpuContextOptions {
    /// The instance flags these options ask for: the validation layer in
    /// debug builds (wgpu's default), `DEBUG` only on request, then wgpu's
    /// environment variables.
    fn instance_flags(self) -> wgpu::InstanceFlags {
        let mut flags = if cfg!(debug_assertions) {
            wgpu::InstanceFlags::VALIDATION
        } else {
            wgpu::InstanceFlags::empty()
        };
        if self.debug_labels {
            flags |= wgpu::InstanceFlags::DEBUG;
        }
        flags.with_env()
    }
}

/// wgpu-based GPU context.
// Some fields (e.g. `instance`, `adapter`) are retained to keep the
// underlying wgpu handles alive for the lifetime of the context even though
// they are not read directly.
#[allow(dead_code)]
pub struct WgpuContext {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    info: GpuAdapterInfo,
    caps: GpuCaps,
}

impl WgpuContext {
    /// Create a new wgpu context.
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if no adapter is available for the
    /// requested backends or no device can be created on it.
    pub async fn new() -> GpuResult<Self> {
        Self::new_with_backends(wgpu::Backends::all()).await
    }

    /// Create a new wgpu context restricted to the given backend bits.
    ///
    /// This is the hook the native backend adapters use to route through
    /// wgpu for a specific API. Pass `wgpu::Backends::GL`, `Backends::VULKAN`,
    /// or `Backends::METAL` to force a single-backend instance. The adapter
    /// and device selection logic is otherwise identical to [`Self::new`].
    ///
    /// # Errors
    /// Returns an error if no adapter is available for the requested mask —
    /// callers should treat `DeviceCreation` as "this backend is not
    /// available in this environment" rather than a hard failure, and fall
    /// back to `Self::new` or report the absence to the user.
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if no adapter is available for the
    /// requested backends or no device can be created on it.
    ///
    /// Debug labels are off; see [`WgpuContextOptions::debug_labels`].
    pub async fn new_with_backends(backends: wgpu::Backends) -> GpuResult<Self> {
        Self::new_with_options(&WgpuContextOptions {
            backends,
            ..WgpuContextOptions::default()
        })
        .await
    }

    /// Create a new wgpu context from explicit [`WgpuContextOptions`].
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if no adapter is available for the
    /// requested backends or no device can be created on it.
    pub async fn new_with_options(options: &WgpuContextOptions) -> GpuResult<Self> {
        let backends = options.backends;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags: options.instance_flags(),
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| {
                GpuError::DeviceCreation(format!("No adapter found for backends {backends:?}"))
            })?;

        let adapter_info = adapter.get_info();

        // Full WebGPU limits first; then the downlevel sets, each clamped to
        // what the adapter can do. GL / GLES / WebGL2 adapters cannot satisfy
        // `Limits::default()` (no compute, fewer bindings), so asking only
        // for the defaults made every such adapter fail device creation.
        let adapter_limits = adapter.limits();
        let limit_candidates = [
            wgpu::Limits::default(),
            wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone()),
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter_limits),
        ];
        let mut created = None;
        let mut last_error = String::from("no device limits attempted");
        for required_limits in limit_candidates {
            match adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("skia-rs device"),
                        required_features: wgpu::Features::empty(),
                        required_limits,
                        memory_hints: wgpu::MemoryHints::default(),
                    },
                    None,
                )
                .await
            {
                Ok(pair) => {
                    created = Some(pair);
                    break;
                }
                Err(e) => last_error = e.to_string(),
            }
        }
        let (device, queue) = created.ok_or(GpuError::DeviceCreation(last_error))?;

        let info = GpuAdapterInfo {
            name: adapter_info.name.clone(),
            vendor: adapter_info.vendor.to_string(),
            backend: match adapter_info.backend {
                wgpu::Backend::Vulkan => GpuBackendType::Vulkan,
                wgpu::Backend::Metal => GpuBackendType::Metal,
                wgpu::Backend::Dx12 => GpuBackendType::Direct3D12,
                wgpu::Backend::Gl => GpuBackendType::OpenGL,
                wgpu::Backend::BrowserWebGpu | wgpu::Backend::Empty => GpuBackendType::WebGPU,
            },
            device_type: match adapter_info.device_type {
                wgpu::DeviceType::IntegratedGpu => GpuDeviceType::Integrated,
                wgpu::DeviceType::DiscreteGpu => GpuDeviceType::Discrete,
                wgpu::DeviceType::VirtualGpu => GpuDeviceType::Virtual,
                wgpu::DeviceType::Cpu => GpuDeviceType::Cpu,
                wgpu::DeviceType::Other => GpuDeviceType::Unknown,
            },
        };

        let limits = device.limits();
        let caps = GpuCaps {
            max_texture_size: limits.max_texture_dimension_2d,
            max_render_target_size: limits.max_texture_dimension_2d,
            msaa_support: true,
            max_msaa_samples: 4, // Common max
            compute_support: compute_supported(adapter.get_downlevel_capabilities().flags, &limits),
            instancing_support: true,
        };

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            info,
            caps,
        })
    }

    /// Create a blocking context (for non-async usage).
    ///
    /// Not available on wasm32: the browser resolves adapter/device requests
    /// on the event loop, which a blocking wait would never yield to. Use
    /// the async [`Self::new`] there.
    #[cfg(not(target_arch = "wasm32"))]
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if no adapter is available for the
    /// requested backends or no device can be created on it.
    pub fn new_blocking() -> GpuResult<Self> {
        pollster::block_on(Self::new())
    }

    /// Blocking counterpart to [`Self::new_with_backends`].
    ///
    /// Not available on wasm32 (see [`Self::new_blocking`]).
    #[cfg(not(target_arch = "wasm32"))]
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if no adapter is available for the
    /// requested backends or no device can be created on it.
    pub fn new_with_backends_blocking(backends: wgpu::Backends) -> GpuResult<Self> {
        pollster::block_on(Self::new_with_backends(backends))
    }

    /// Blocking counterpart to [`Self::new_with_options`].
    ///
    /// Not available on wasm32 (see [`Self::new_blocking`]).
    #[cfg(not(target_arch = "wasm32"))]
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if no adapter is available for the
    /// requested backends or no device can be created on it.
    pub fn new_with_options_blocking(options: &WgpuContextOptions) -> GpuResult<Self> {
        pollster::block_on(Self::new_with_options(options))
    }

    /// True if wgpu can enumerate at least one adapter for `backends`.
    /// Lets tests tell "no driver on this host" apart from "driver present
    /// but device creation failed".
    #[cfg(all(
        test,
        not(target_arch = "wasm32"),
        any(feature = "vulkan", feature = "opengl", feature = "metal")
    ))]
    pub(crate) fn adapter_available(backends: wgpu::Backends) -> bool {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags: WgpuContextOptions::default().instance_flags(),
            ..Default::default()
        });
        !instance.enumerate_adapters(backends).is_empty()
    }

    /// Get the device.
    #[must_use]
    pub const fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// Get the queue.
    #[must_use]
    pub const fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// Get capabilities.
    #[must_use]
    pub const fn capabilities(&self) -> &GpuCaps {
        &self.caps
    }

    /// Create an offscreen surface.
    ///
    /// # Errors
    /// Returns [`GpuError::SurfaceCreation`] for an unsupported format, a zero
    /// or oversized dimension, an unsupported sample count, or if wgpu rejects
    /// the texture.
    pub fn create_surface(&self, props: &GpuSurfaceProps) -> GpuResult<WgpuSurface> {
        WgpuSurface::new(self.device.clone(), self.queue.clone(), props)
    }
}

impl GpuContext for WgpuContext {
    fn backend_type(&self) -> GpuBackendType {
        self.info.backend
    }

    fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.info
    }

    fn flush(&self) {
        // wgpu commands are auto-submitted
    }

    fn submit_and_wait(&self) {
        self.device.poll(wgpu::Maintain::Wait);
    }

    fn is_valid(&self) -> bool {
        true
    }
}

/// wgpu-based GPU surface.
// `staging_buffer` is retained for readback reuse and is not always read.
#[allow(dead_code)]
pub struct WgpuSurface {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    format: TextureFormat,
    sample_count: u32,
    staging_buffer: Option<wgpu::Buffer>,
}

impl WgpuSurface {
    /// Resolve this multisampled surface into a one-shot single-sample
    /// texture (recorded on `encoder`) so it can be copied to a buffer.
    // Only the (non-wasm) synchronous read-back path needs this.
    #[cfg(not(target_arch = "wasm32"))]
    fn resolve_msaa(&self, encoder: &mut wgpu::CommandEncoder) -> wgpu::Texture {
        let resolve_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("skia-rs msaa resolve"),
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.texture.format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let resolve_view = resolve_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // A Load-op render pass with resolve_target copies the MSAA
        // contents down to the single-sample texture.
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("skia-rs msaa resolve pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.view,
                    resolve_target: Some(&resolve_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        resolve_texture
    }

    /// Create a new wgpu surface.
    ///
    /// # Errors
    /// Returns [`GpuError::SurfaceCreation`] for an unsupported format, a zero
    /// or oversized dimension, an unsupported sample count, or if wgpu rejects
    /// the texture.
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        props: &GpuSurfaceProps,
    ) -> GpuResult<Self> {
        let wgpu_format = match props.format {
            TextureFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
            TextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            TextureFormat::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
            TextureFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
            _ => return Err(GpuError::SurfaceCreation("Unsupported format".into())),
        };

        // Reject what wgpu would treat as a validation error (zero size --
        // which is what `GpuSurfaceProps::default()` describes --, oversized
        // targets, unsupported sample counts) and capture anything else in
        // an error scope, so creation fails with `Err` instead of a panic.
        validate_surface_props(props, device.limits().max_texture_dimension_2d)?;

        let texture = with_error_scope(&device, || {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("skia-rs surface texture"),
                size: wgpu::Extent3d {
                    width: props.width,
                    height: props.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: props.sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        })
        .map_err(GpuError::SurfaceCreation)?;

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        Ok(Self {
            device,
            queue,
            texture,
            view,
            width: props.width,
            height: props.height,
            format: props.format,
            sample_count: props.sample_count,
            staging_buffer: None,
        })
    }

    /// Get the texture view.
    pub const fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Read the surface into `dst`, reporting *why* a read-back failed
    /// ([`GpuSurface::read_pixels`] can only say `false`).
    ///
    /// `dst` receives `height` rows of `width * bytes_per_pixel` bytes,
    /// `dst_row_bytes` apart. Fails -- without touching `dst` -- if
    /// `dst_row_bytes` is smaller than a row or `dst` cannot hold every row;
    /// a partial copy is never reported as success.
    ///
    /// # Errors
    /// Returns [`GpuError::OperationFailed`] if `dst` / `dst_row_bytes` cannot hold
    /// the surface, if wgpu rejects the copy, or if the staging buffer cannot be
    /// mapped.
    pub fn try_read_pixels(&self, dst: &mut [u8], dst_row_bytes: usize) -> GpuResult<()> {
        self.read_pixels_impl(dst, dst_row_bytes)
    }

    #[cfg(target_arch = "wasm32")]
    fn read_pixels_impl(&self, _dst: &mut [u8], _dst_row_bytes: usize) -> GpuResult<()> {
        // Mapping a buffer only completes on the browser event loop; a
        // synchronous read-back would block it forever.
        Err(GpuError::OperationFailed(
            "synchronous read-back is not available on wasm32".into(),
        ))
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(
        clippy::too_many_lines,
        reason = "one linear validate / copy / map / unpack sequence sharing local state"
    )]
    fn read_pixels_impl(&self, dst: &mut [u8], dst_row_bytes: usize) -> GpuResult<()> {
        let fail = |msg: &str| GpuError::OperationFailed(format!("read_pixels: {msg}"));

        let bytes_per_pixel = self.format.bytes_per_pixel();
        let row_bytes_u32 = self
            .width
            .checked_mul(bytes_per_pixel)
            .ok_or_else(|| fail("row size overflows"))?;
        let row_bytes = row_bytes_u32 as usize;
        let height = self.height as usize;

        // Validate the destination *before* any GPU work. Previously rows
        // that did not fit were silently skipped (and a too-small stride made
        // rows overwrite each other) while the call still returned `true`.
        required_pixel_bytes(row_bytes, height, dst_row_bytes)
            .ok_or_else(|| fail("dst_row_bytes is smaller than one row of pixels"))?;
        readback_row_bytes(
            self.width as usize,
            height,
            bytes_per_pixel as usize,
            dst.len(),
            dst_row_bytes,
        )
        .ok_or_else(|| fail("dst buffer is too small for the surface"))?;

        let aligned_bytes_per_row =
            padded_row_bytes(row_bytes_u32).ok_or_else(|| fail("row size overflows"))?;
        let buffer_size = u64::from(aligned_bytes_per_row)
            .checked_mul(u64::from(self.height))
            .ok_or_else(|| fail("buffer size overflows"))?;

        let staging_buffer = with_error_scope(&self.device, || {
            let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback buffer"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback encoder"),
                });

            // For MSAA surfaces, copy_texture_to_buffer against a multisampled
            // texture is invalid. We must resolve to a single-sample texture
            // first, then copy. (Gap N-2.)
            //
            // The resolve texture is one-shot: we only need it for the
            // duration of this read.
            let resolve_texture_holder;
            let copy_texture_ref: &wgpu::Texture = if self.sample_count > 1 {
                resolve_texture_holder = self.resolve_msaa(&mut encoder);
                &resolve_texture_holder
            } else {
                &self.texture
            };

            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: copy_texture_ref,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &staging_buffer,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(aligned_bytes_per_row),
                        rows_per_image: Some(self.height),
                    },
                },
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );

            self.queue.submit(std::iter::once(encoder.finish()));
            staging_buffer
        })
        .map_err(|e| fail(&e))?;

        let slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);

        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(fail(&e.to_string())),
            Err(e) => return Err(fail(&e.to_string())),
        }

        {
            let data = slice.get_mapped_range();
            let aligned = aligned_bytes_per_row as usize;
            // Copy row by row (dropping the alignment padding).
            for y in 0..height {
                let src_offset = y * aligned;
                let dst_offset = y * dst_row_bytes;
                let src_row = data
                    .get(src_offset..src_offset + row_bytes)
                    .ok_or_else(|| fail("mapped buffer is shorter than expected"))?;
                dst[dst_offset..dst_offset + row_bytes].copy_from_slice(src_row);
            }
        }
        staging_buffer.unmap();
        Ok(())
    }

    /// Begin a render pass.
    pub fn begin_render_pass<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
        desc: &RenderPassDescriptor,
    ) -> wgpu::RenderPass<'a> {
        let color_attachment = wgpu::RenderPassColorAttachment {
            view: &self.view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: match desc.clear_color {
                    // Same convention as `clear()` and the command-buffer
                    // executor: the clear color is sRGB-encoded and is
                    // linearized for `*UnormSrgb` targets. Passing it
                    // through raw made this path clear sRGB surfaces to a
                    // different (too bright) color than the other two.
                    Some([r, g, b, a]) => wgpu::LoadOp::Clear(clear_color_for_format(
                        f64::from(r),
                        f64::from(g),
                        f64::from(b),
                        f64::from(a),
                        self.format,
                    )),
                    None => wgpu::LoadOp::Load,
                },
                store: wgpu::StoreOp::Store,
            },
        };

        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("skia-rs render pass"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        })
    }
}

impl GpuSurface for WgpuSurface {
    fn width(&self) -> u32 {
        self.width
    }

    fn height(&self) -> u32 {
        self.height
    }

    fn format(&self) -> TextureFormat {
        self.format
    }

    fn sample_count(&self) -> u32 {
        self.sample_count
    }

    fn clear(&mut self, color: Color) {
        let clear = clear_color_for_format(
            f64::from(color.red()) / 255.0,
            f64::from(color.green()) / 255.0,
            f64::from(color.blue()) / 255.0,
            f64::from(color.alpha()) / 255.0,
            self.format,
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("clear encoder"),
            });

        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }

    fn present(&mut self) {
        // For offscreen surfaces, nothing to present
    }

    fn read_pixels(&self, dst: &mut [u8], dst_row_bytes: usize) -> bool {
        self.read_pixels_impl(dst, dst_row_bytes).is_ok()
    }

    fn flush(&mut self) {
        // wgpu auto-flushes
    }
}

// ---------------------------------------------------------------------------
// CommandBuffer executor (gap C-1 for wgpu) + stencil integration (C-3).
// ---------------------------------------------------------------------------

/// Translate a crate vertex format to wgpu.
const fn convert_vertex_format(f: CrateVertexFormat) -> wgpu::VertexFormat {
    match f {
        CrateVertexFormat::Float32 => wgpu::VertexFormat::Float32,
        CrateVertexFormat::Float32x2 => wgpu::VertexFormat::Float32x2,
        CrateVertexFormat::Float32x3 => wgpu::VertexFormat::Float32x3,
        CrateVertexFormat::Float32x4 => wgpu::VertexFormat::Float32x4,
        CrateVertexFormat::Sint32 => wgpu::VertexFormat::Sint32,
        CrateVertexFormat::Sint32x2 => wgpu::VertexFormat::Sint32x2,
        CrateVertexFormat::Sint32x3 => wgpu::VertexFormat::Sint32x3,
        CrateVertexFormat::Sint32x4 => wgpu::VertexFormat::Sint32x4,
        CrateVertexFormat::Uint32 => wgpu::VertexFormat::Uint32,
        CrateVertexFormat::Uint32x2 => wgpu::VertexFormat::Uint32x2,
        CrateVertexFormat::Uint32x3 => wgpu::VertexFormat::Uint32x3,
        CrateVertexFormat::Uint32x4 => wgpu::VertexFormat::Uint32x4,
        CrateVertexFormat::Unorm8x4 => wgpu::VertexFormat::Unorm8x4,
    }
}

const fn convert_topology(t: CratePrimitiveTopology) -> wgpu::PrimitiveTopology {
    match t {
        CratePrimitiveTopology::PointList => wgpu::PrimitiveTopology::PointList,
        CratePrimitiveTopology::LineList => wgpu::PrimitiveTopology::LineList,
        CratePrimitiveTopology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
        CratePrimitiveTopology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
        CratePrimitiveTopology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
    }
}

const fn convert_blend_factor(f: CrateBlendFactor) -> wgpu::BlendFactor {
    match f {
        CrateBlendFactor::Zero => wgpu::BlendFactor::Zero,
        CrateBlendFactor::One => wgpu::BlendFactor::One,
        CrateBlendFactor::Src => wgpu::BlendFactor::Src,
        CrateBlendFactor::OneMinusSrc => wgpu::BlendFactor::OneMinusSrc,
        CrateBlendFactor::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
        CrateBlendFactor::OneMinusSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
        CrateBlendFactor::Dst => wgpu::BlendFactor::Dst,
        CrateBlendFactor::OneMinusDst => wgpu::BlendFactor::OneMinusDst,
        CrateBlendFactor::DstAlpha => wgpu::BlendFactor::DstAlpha,
        CrateBlendFactor::OneMinusDstAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
        CrateBlendFactor::SrcAlphaSaturated => wgpu::BlendFactor::SrcAlphaSaturated,
        CrateBlendFactor::Constant => wgpu::BlendFactor::Constant,
        CrateBlendFactor::OneMinusConstant => wgpu::BlendFactor::OneMinusConstant,
    }
}

const fn convert_blend_op(o: CrateBlendOperation) -> wgpu::BlendOperation {
    match o {
        CrateBlendOperation::Add => wgpu::BlendOperation::Add,
        CrateBlendOperation::Subtract => wgpu::BlendOperation::Subtract,
        CrateBlendOperation::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
        CrateBlendOperation::Min => wgpu::BlendOperation::Min,
        CrateBlendOperation::Max => wgpu::BlendOperation::Max,
    }
}

const fn convert_blend_state(state: CrateBlendState) -> wgpu::BlendState {
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: convert_blend_factor(state.color.src_factor),
            dst_factor: convert_blend_factor(state.color.dst_factor),
            operation: convert_blend_op(state.color.operation),
        },
        alpha: wgpu::BlendComponent {
            src_factor: convert_blend_factor(state.alpha.src_factor),
            dst_factor: convert_blend_factor(state.alpha.dst_factor),
            operation: convert_blend_op(state.alpha.operation),
        },
    }
}

fn convert_write_mask(mask: ColorWriteMask) -> wgpu::ColorWrites {
    let mut out = wgpu::ColorWrites::empty();
    if mask.contains(ColorWriteMask::RED) {
        out |= wgpu::ColorWrites::RED;
    }
    if mask.contains(ColorWriteMask::GREEN) {
        out |= wgpu::ColorWrites::GREEN;
    }
    if mask.contains(ColorWriteMask::BLUE) {
        out |= wgpu::ColorWrites::BLUE;
    }
    if mask.contains(ColorWriteMask::ALPHA) {
        out |= wgpu::ColorWrites::ALPHA;
    }
    out
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "fallible by design: callers reject unmapped formats, so adding a TextureFormat wgpu cannot represent only needs a `None` arm here"
)]
const fn convert_texture_format(format: TextureFormat) -> Option<wgpu::TextureFormat> {
    match format {
        TextureFormat::Rgba8Unorm => Some(wgpu::TextureFormat::Rgba8Unorm),
        TextureFormat::Rgba8UnormSrgb => Some(wgpu::TextureFormat::Rgba8UnormSrgb),
        TextureFormat::Bgra8Unorm => Some(wgpu::TextureFormat::Bgra8Unorm),
        TextureFormat::Bgra8UnormSrgb => Some(wgpu::TextureFormat::Bgra8UnormSrgb),
        TextureFormat::R8Unorm => Some(wgpu::TextureFormat::R8Unorm),
        TextureFormat::Rg8Unorm => Some(wgpu::TextureFormat::Rg8Unorm),
        TextureFormat::Rgba16Float => Some(wgpu::TextureFormat::Rgba16Float),
        TextureFormat::Rgba32Float => Some(wgpu::TextureFormat::Rgba32Float),
        TextureFormat::Depth24Stencil8 => Some(wgpu::TextureFormat::Depth24PlusStencil8),
        TextureFormat::Depth32Float => Some(wgpu::TextureFormat::Depth32Float),
    }
}

const fn convert_index_format(f: CrateIndexFormat) -> wgpu::IndexFormat {
    match f {
        CrateIndexFormat::Uint16 => wgpu::IndexFormat::Uint16,
        CrateIndexFormat::Uint32 => wgpu::IndexFormat::Uint32,
    }
}

/// Build a `wgpu::RenderPipeline` from a crate `RenderPipelineDescriptor`.
///
/// This is the heart of the C-1 fix: previously the crate-level descriptor
/// never became a real GPU pipeline. Here we compile both shader modules
/// via the device, translate the vertex layout, blend and multisample
/// state, and produce a pipeline the executor can bind.
///
/// Every failure is reported as `Err`: the WGSL is validated with naga
/// first (for a readable message), obviously invalid state is rejected, and
/// shader-module + pipeline creation run inside a wgpu error scope so a
/// wrong entry-point name, a layout mismatch or any other validation error
/// comes back as [`GpuError::OperationFailed`] rather than reaching wgpu's
/// panicking uncaptured-error handler.
#[allow(
    clippy::too_many_lines,
    reason = "a single field-by-field translation of RenderPipelineDescriptor into wgpu's descriptor; splitting it would scatter the 1:1 mapping"
)]
fn build_wgpu_pipeline(
    device: &wgpu::Device,
    desc: &RenderPipelineDescriptor,
) -> GpuResult<wgpu::RenderPipeline> {
    let compiler = crate::shader::ShaderCompiler::new();
    for (stage, source) in [
        ("vertex", &desc.vertex_shader),
        ("fragment", &desc.fragment_shader),
    ] {
        let report = compiler.validate_detailed(source);
        if !report.is_valid() {
            return Err(GpuError::OperationFailed(format!(
                "{stage} shader is not valid WGSL: {}",
                report.error().unwrap_or("unknown error")
            )));
        }
    }
    if let Some(ds) = &desc.depth_stencil
        && !ds.format.is_depth()
    {
        return Err(GpuError::OperationFailed(format!(
            "{:?} is not a depth/stencil format",
            ds.format
        )));
    }
    if !SUPPORTED_SAMPLE_COUNTS.contains(&desc.multisample.count) {
        return Err(GpuError::OperationFailed(format!(
            "unsupported pipeline sample count {} (supported: 1, 4)",
            desc.multisample.count
        )));
    }

    with_error_scope(device, || build_wgpu_pipeline_unscoped(device, desc))
        .map_err(|e| GpuError::OperationFailed(format!("pipeline creation failed: {e}")))?
}

/// Translate the descriptor and create the pipeline. Must be called inside
/// an error scope (see [`build_wgpu_pipeline`]).
#[allow(
    clippy::too_many_lines,
    reason = "field-by-field descriptor translation; splitting it would not make it clearer"
)]
fn build_wgpu_pipeline_unscoped(
    device: &wgpu::Device,
    desc: &RenderPipelineDescriptor,
) -> GpuResult<wgpu::RenderPipeline> {
    let vs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: desc.label.as_deref(),
        source: wgpu::ShaderSource::Wgsl(desc.vertex_shader.as_str().into()),
    });

    // If vertex and fragment sources are identical we can re-use one module;
    // otherwise compile a separate fragment module.
    let fs_module = if desc.vertex_shader == desc.fragment_shader {
        None
    } else {
        Some(device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: desc.label.as_deref(),
            source: wgpu::ShaderSource::Wgsl(desc.fragment_shader.as_str().into()),
        }))
    };

    // Translate vertex buffer layouts. We need to retain attribute arrays
    // because wgpu::VertexBufferLayout borrows a slice.
    let mut attr_storage: Vec<Vec<wgpu::VertexAttribute>> =
        Vec::with_capacity(desc.vertex_buffers.len());
    for vb in &desc.vertex_buffers {
        let attrs: Vec<wgpu::VertexAttribute> = vb
            .attributes
            .iter()
            .map(|a| wgpu::VertexAttribute {
                format: convert_vertex_format(a.format),
                offset: u64::from(a.offset),
                shader_location: a.location,
            })
            .collect();
        attr_storage.push(attrs);
    }
    let vb_layouts: Vec<wgpu::VertexBufferLayout> = desc
        .vertex_buffers
        .iter()
        .zip(attr_storage.iter())
        .map(|(vb, attrs)| wgpu::VertexBufferLayout {
            array_stride: u64::from(vb.stride),
            step_mode: match vb.step_mode {
                crate::pipeline::VertexStepMode::Vertex => wgpu::VertexStepMode::Vertex,
                crate::pipeline::VertexStepMode::Instance => wgpu::VertexStepMode::Instance,
            },
            attributes: attrs.as_slice(),
        })
        .collect();

    // Colour targets.
    let color_targets: Vec<Option<wgpu::ColorTargetState>> = desc
        .color_targets
        .iter()
        .map(|ct| {
            convert_texture_format(ct.format).map(|format| wgpu::ColorTargetState {
                format,
                blend: ct.blend.map(convert_blend_state),
                write_mask: convert_write_mask(ct.write_mask),
            })
        })
        .collect();

    // Validate that every requested target format is supported.
    if color_targets.iter().any(std::option::Option::is_none) {
        return Err(GpuError::OperationFailed(
            "unsupported colour target format for wgpu".into(),
        ));
    }

    // Depth/stencil translation.
    let depth_stencil = desc.depth_stencil.as_ref().map(|ds| {
        let format =
            convert_texture_format(ds.format).unwrap_or(wgpu::TextureFormat::Depth24PlusStencil8);
        wgpu::DepthStencilState {
            format,
            depth_write_enabled: ds.depth_write_enabled,
            depth_compare: convert_compare(ds.depth_compare),
            stencil: wgpu::StencilState {
                front: convert_stencil_face(ds.stencil_front),
                back: convert_stencil_face(ds.stencil_back),
                read_mask: ds.stencil_read_mask,
                write_mask: ds.stencil_write_mask,
            },
            bias: wgpu::DepthBiasState {
                constant: ds.depth_bias,
                slope_scale: ds.depth_bias_slope_scale,
                clamp: ds.depth_bias_clamp,
            },
        }
    });

    let multisample = wgpu::MultisampleState {
        count: desc.multisample.count,
        mask: desc.multisample.mask,
        alpha_to_coverage_enabled: desc.multisample.alpha_to_coverage_enabled,
    };

    // Use an auto-derived pipeline layout (`layout: None`). wgpu reflects the
    // shader's `@group(0)` declarations and builds bind group layouts that
    // exactly match them (uniform buffer for solid/gradient; texture +
    // sampler + uniforms for textured). The previous explicit *empty* layout
    // (`bind_group_layouts: &[]`) made pipeline creation FAIL for every shader
    // that declared any binding, since group 0 was then unsatisfied. Callers
    // retrieve the derived layouts via `pipeline.get_bind_group_layout(i)`.
    let fragment_module = fs_module.as_ref().unwrap_or(&vs_module);

    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: desc.label.as_deref(),
        layout: None,
        vertex: wgpu::VertexState {
            module: &vs_module,
            entry_point: Some(desc.vertex_entry.as_str()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &vb_layouts,
        },
        fragment: Some(wgpu::FragmentState {
            module: fragment_module,
            entry_point: Some(desc.fragment_entry.as_str()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: color_targets.as_slice(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: convert_topology(desc.primitive.topology),
            strip_index_format: desc.primitive.strip_index_format.map(convert_index_format),
            front_face: match desc.primitive.front_face {
                crate::pipeline::FrontFace::Ccw => wgpu::FrontFace::Ccw,
                crate::pipeline::FrontFace::Cw => wgpu::FrontFace::Cw,
            },
            cull_mode: match desc.primitive.cull_mode {
                crate::pipeline::CullMode::None => None,
                crate::pipeline::CullMode::Front => Some(wgpu::Face::Front),
                crate::pipeline::CullMode::Back => Some(wgpu::Face::Back),
            },
            unclipped_depth: false,
            polygon_mode: match desc.primitive.polygon_mode {
                crate::pipeline::PolygonMode::Fill => wgpu::PolygonMode::Fill,
                crate::pipeline::PolygonMode::Line => wgpu::PolygonMode::Line,
                crate::pipeline::PolygonMode::Point => wgpu::PolygonMode::Point,
            },
            conservative: false,
        },
        depth_stencil,
        multisample,
        multiview: None,
        cache: None,
    });

    Ok(pipeline)
}

/// True if a target format applies an sRGB transfer function on write.
const fn format_is_srgb(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
    )
}

/// Build a `wgpu::Color` clear value for a target of `format`.
///
/// wgpu treats clear-color components as **linear**; for a `*UnormSrgb`
/// target the hardware then re-encodes them to sRGB on write. So an sRGB
/// clear color (e.g. from an 8-bit `Color`) must be linearized first,
/// otherwise the visible result is too bright. Non-sRGB targets pass through.
#[allow(
    clippy::cast_possible_truncation,
    reason = "clear-colour components are normalized [0, 1] values; f32 precision is ample for the sRGB→linear conversion"
)]
fn clear_color_for_format(r: f64, g: f64, b: f64, a: f64, format: TextureFormat) -> wgpu::Color {
    if format_is_srgb(format) {
        wgpu::Color {
            r: f64::from(crate::gradient::srgb_to_linear(r as f32)),
            g: f64::from(crate::gradient::srgb_to_linear(g as f32)),
            b: f64::from(crate::gradient::srgb_to_linear(b as f32)),
            a, // alpha is always linear
        }
    } else {
        wgpu::Color { r, g, b, a }
    }
}

const fn convert_compare(c: crate::pipeline::CompareFunction) -> wgpu::CompareFunction {
    use crate::pipeline::CompareFunction as CF;
    match c {
        CF::Never => wgpu::CompareFunction::Never,
        CF::Less => wgpu::CompareFunction::Less,
        CF::Equal => wgpu::CompareFunction::Equal,
        CF::LessEqual => wgpu::CompareFunction::LessEqual,
        CF::Greater => wgpu::CompareFunction::Greater,
        CF::NotEqual => wgpu::CompareFunction::NotEqual,
        CF::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        CF::Always => wgpu::CompareFunction::Always,
    }
}

const fn convert_stencil_op(op: crate::pipeline::StencilOperation) -> wgpu::StencilOperation {
    use crate::pipeline::StencilOperation as SO;
    match op {
        SO::Keep => wgpu::StencilOperation::Keep,
        SO::Zero => wgpu::StencilOperation::Zero,
        SO::Replace => wgpu::StencilOperation::Replace,
        SO::IncrementClamp => wgpu::StencilOperation::IncrementClamp,
        SO::DecrementClamp => wgpu::StencilOperation::DecrementClamp,
        SO::Invert => wgpu::StencilOperation::Invert,
        SO::IncrementWrap => wgpu::StencilOperation::IncrementWrap,
        SO::DecrementWrap => wgpu::StencilOperation::DecrementWrap,
    }
}

const fn convert_stencil_face(f: crate::pipeline::StencilFaceState) -> wgpu::StencilFaceState {
    wgpu::StencilFaceState {
        compare: convert_compare(f.compare),
        fail_op: convert_stencil_op(f.fail_op),
        depth_fail_op: convert_stencil_op(f.depth_fail_op),
        pass_op: convert_stencil_op(f.pass_op),
    }
}

/// Build the `wgpu` sampler description for an image paint.
///
/// `state` comes from [`crate::paint_bridge::image_sampler_state`]. Tile
/// modes map to address modes (a `Decal` axis is already `ClampToEdge`
/// there; the image fragment shader makes it transparent outside the
/// image), the filter to the magnification and minification filters, and
/// the mipmap mode to the mipmap filter -- with the level of detail pinned
/// to the base level for [`crate::paint_bridge::SamplerMipmap::None`].
#[must_use]
pub fn image_sampler_descriptor(
    state: &crate::paint_bridge::ImageSamplerState,
) -> wgpu::SamplerDescriptor<'static> {
    use crate::paint_bridge::{SamplerAddressMode, SamplerFilter, SamplerMipmap};

    let address = |mode: SamplerAddressMode| match mode {
        SamplerAddressMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        SamplerAddressMode::Repeat => wgpu::AddressMode::Repeat,
        SamplerAddressMode::MirrorRepeat => wgpu::AddressMode::MirrorRepeat,
    };
    let filter = match state.filter {
        SamplerFilter::Nearest => wgpu::FilterMode::Nearest,
        SamplerFilter::Linear => wgpu::FilterMode::Linear,
    };
    let (mipmap_filter, lod_max_clamp) = match state.mipmap {
        SamplerMipmap::None => (wgpu::FilterMode::Nearest, 0.0),
        SamplerMipmap::Nearest => (wgpu::FilterMode::Nearest, 32.0),
        SamplerMipmap::Linear => (wgpu::FilterMode::Linear, 32.0),
    };
    wgpu::SamplerDescriptor {
        label: Some("skia-rs image shader sampler"),
        address_mode_u: address(state.address_mode_u),
        address_mode_v: address(state.address_mode_v),
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: filter,
        min_filter: filter,
        mipmap_filter,
        lod_min_clamp: 0.0,
        lod_max_clamp,
        ..Default::default()
    }
}

/// Cache of `wgpu::RenderPipeline` keyed by `PipelineKey`.
///
/// The command-buffer executor looks up pipelines here before creating a
/// new one; this keeps pipeline compilation (the slow step) out of the
/// per-frame hot path. The cache is indexed by a (hash-of-shader,
/// hash-of-blend, format, sample-count) tuple so semantically identical
/// paint plans share a compiled pipeline.
#[derive(Default)]
pub struct WgpuPipelineCache {
    pipelines: Mutex<HashMap<PipelineKey, Arc<wgpu::RenderPipeline>>>,
}

impl WgpuPipelineCache {
    /// Create an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Get or compile a pipeline for the descriptor.
    ///
    /// # Errors
    /// Returns [`GpuError::OperationFailed`] if the shaders are not valid WGSL or
    /// wgpu rejects the pipeline.
    pub fn get_or_create(
        &self,
        device: &wgpu::Device,
        desc: &RenderPipelineDescriptor,
    ) -> GpuResult<Arc<wgpu::RenderPipeline>> {
        let key = PipelineKey::from_descriptor(desc);

        {
            let guard = self.pipelines.lock();
            if let Some(pipe) = guard.get(&key) {
                return Ok(pipe.clone());
            }
        }

        let pipeline = Arc::new(build_wgpu_pipeline(device, desc)?);
        self.pipelines.lock().insert(key, pipeline.clone());
        Ok(pipeline)
    }

    /// Number of cached pipelines.
    pub fn len(&self) -> usize {
        self.pipelines.lock().len()
    }

    /// True if no pipelines are cached.
    pub fn is_empty(&self) -> bool {
        self.pipelines.lock().is_empty()
    }

    /// Clear all cached pipelines.
    pub fn clear(&self) {
        self.pipelines.lock().clear();
    }
}

impl std::fmt::Debug for WgpuPipelineCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuPipelineCache")
            .field("len", &self.len())
            .finish()
    }
}

/// Statistics returned from executing a command buffer.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExecuteStats {
    /// Number of clears performed.
    pub clears: u32,
    /// Number of draws issued.
    pub draws: u32,
    /// Number of indexed draws issued.
    pub indexed_draws: u32,
    /// Number of pipeline-set commands honoured.
    pub pipeline_switches: u32,
    /// Number of bytes copied buffer-to-buffer.
    pub bytes_copied: u64,
    /// Number of compute dispatches skipped because this render-pass executor
    /// does not support compute (they are never replayed as draws).
    pub unsupported_compute_dispatches: u32,
}

/// Executor that walks a `CommandBuffer` and issues wgpu commands against a
/// specific `WgpuSurface`.
///
/// This is the runtime half of the C-1 fix. Construct an executor, register
/// the vertex/index buffers your commands reference (by the same `buffer_id`
/// values recorded into the `CommandBuffer`), then call `execute` to replay
/// the recorded stream against the GPU.
///
/// # Concurrency
///
/// Errors are captured with wgpu error scopes, and wgpu keeps one scope
/// stack per device rather than per thread. Using executors, surfaces or
/// the image backend of the *same* [`WgpuContext`] from several threads at
/// once is memory-safe, but a validation error raised on one thread may be
/// returned to another thread's call (or be missed). Serialise access per
/// context if you rely on the returned errors; different contexts are
/// independent.
pub struct WgpuExecutor {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: Arc<WgpuPipelineCache>,
    /// Mapping from the recorded `pipeline_id` fields to real pipelines.
    pipeline_by_id: Mutex<HashMap<u64, Arc<wgpu::RenderPipeline>>>,
    /// Mapping from the recorded `buffer_id` fields to real vertex/index buffers.
    buffers: Mutex<HashMap<u64, Arc<wgpu::Buffer>>>,
    /// Optional depth24/stencil8 attachment. When set (via
    /// [`WgpuExecutor::enable_stencil`]), every render pass gains a stencil
    /// attachment that is cleared at pass start — making stencil-then-cover
    /// executable. Off by default: pipelines used with a stencil attachment
    /// must declare a matching depth/stencil state, so this is opt-in for
    /// stencil-cover workloads.
    stencil: Mutex<Option<wgpu::Texture>>,
    /// Mapping from the recorded `bind_group_id` fields to real bind groups.
    bind_groups: Mutex<HashMap<u64, Arc<wgpu::BindGroup>>>,
}

impl WgpuExecutor {
    /// Create a new executor.
    #[must_use]
    pub fn new(context: &WgpuContext) -> Self {
        Self {
            device: context.device.clone(),
            queue: context.queue.clone(),
            pipelines: Arc::new(WgpuPipelineCache::new()),
            pipeline_by_id: Mutex::new(HashMap::new()),
            buffers: Mutex::new(HashMap::new()),
            stencil: Mutex::new(None),
            bind_groups: Mutex::new(HashMap::new()),
        }
    }

    /// Create with an externally-managed pipeline cache.
    pub fn with_cache(context: &WgpuContext, cache: Arc<WgpuPipelineCache>) -> Self {
        Self {
            device: context.device.clone(),
            queue: context.queue.clone(),
            pipelines: cache,
            pipeline_by_id: Mutex::new(HashMap::new()),
            buffers: Mutex::new(HashMap::new()),
            stencil: Mutex::new(None),
            bind_groups: Mutex::new(HashMap::new()),
        }
    }

    /// Enable a depth24/stencil8 attachment of the given size (and MSAA sample
    /// count) so subsequent [`WgpuExecutor::execute`] passes can run
    /// stencil-then-cover. Each render pass clears the stencil buffer at the
    /// start, so stencil state does not leak between path draws. Only enable
    /// this for stencil-cover workloads: pipelines drawn under it must declare
    /// a matching depth/stencil state.
    ///
    /// If the attachment cannot be created (unsupported sample count, size
    /// above the device limit) the stencil attachment is left disabled; use
    /// [`Self::try_enable_stencil`] to observe the error.
    pub fn enable_stencil(&self, width: u32, height: u32, sample_count: u32) {
        let _ = self.try_enable_stencil(width, height, sample_count);
    }

    /// Fallible form of [`Self::enable_stencil`]. On error any previously
    /// enabled stencil attachment is disabled.
    ///
    /// # Errors
    /// Returns [`GpuError::SurfaceCreation`] for an unsupported sample count or
    /// an oversized attachment, and [`GpuError::ResourceCreation`] if wgpu
    /// rejects the texture.
    pub fn try_enable_stencil(&self, width: u32, height: u32, sample_count: u32) -> GpuResult<()> {
        *self.stencil.lock() = None;
        let props = GpuSurfaceProps::new(width.max(1), height.max(1))
            .with_sample_count(sample_count.max(1));
        validate_surface_props(&props, self.device.limits().max_texture_dimension_2d)?;
        let texture = with_error_scope(&self.device, || {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("skia-rs executor stencil"),
                size: wgpu::Extent3d {
                    width: props.width,
                    height: props.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: props.sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24PlusStencil8,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        })
        .map_err(GpuError::ResourceCreation)?;
        *self.stencil.lock() = Some(texture);
        Ok(())
    }

    /// Disable the stencil attachment (return to plain color rendering).
    pub fn disable_stencil(&self) {
        *self.stencil.lock() = None;
    }

    /// Access the underlying pipeline cache.
    pub const fn pipeline_cache(&self) -> &Arc<WgpuPipelineCache> {
        &self.pipelines
    }

    /// Register a render pipeline with a stable id.
    ///
    /// The id is the value you pass to `CommandBuffer::set_pipeline`.
    ///
    /// # Errors
    /// Returns [`GpuError::OperationFailed`] if the shaders are not valid WGSL or
    /// wgpu rejects the pipeline; nothing is registered in that case.
    pub fn register_pipeline(
        &self,
        pipeline_id: u64,
        descriptor: &RenderPipelineDescriptor,
    ) -> GpuResult<()> {
        let pipeline = self.pipelines.get_or_create(&self.device, descriptor)?;
        self.pipeline_by_id.lock().insert(pipeline_id, pipeline);
        Ok(())
    }

    /// Upload vertex or index bytes and register them under a stable id.
    ///
    /// As with `wgpu::util::DeviceExt::create_buffer_init`, the buffer is
    /// padded to a multiple of [`wgpu::COPY_BUFFER_ALIGNMENT`]; an empty
    /// `data` registers a zero-sized buffer (which no command can bind).
    ///
    /// # Errors
    /// Returns [`GpuError::ResourceCreation`] -- and registers nothing,
    /// leaving any buffer already registered under `buffer_id` in place -- if
    /// `usage` is empty, `data` is larger than the device's maximum buffer
    /// size, or wgpu rejects the buffer (for example an unsupported usage
    /// combination such as `MAP_READ | VERTEX`). These used to reach wgpu's
    /// panicking uncaptured-error handler.
    pub fn upload_buffer(
        &self,
        buffer_id: u64,
        data: &[u8],
        usage: wgpu::BufferUsages,
    ) -> GpuResult<()> {
        let size = validate_buffer_upload(data.len(), usage, self.device.limits().max_buffer_size)?;
        // Not `create_buffer_init`: it maps the buffer it has just created
        // without checking that creation succeeded, and mapping an invalid
        // buffer is a fatal (unscoped) wgpu error. Create inside a scope
        // first, and only touch the mapping once the buffer is known good.
        let buffer = with_error_scope(&self.device, || {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("skia-rs executor buffer"),
                size,
                usage,
                mapped_at_creation: size > 0,
            })
        })
        .map_err(GpuError::ResourceCreation)?;
        if size > 0 {
            buffer.slice(..).get_mapped_range_mut()[..data.len()].copy_from_slice(data);
            buffer.unmap();
        }
        self.buffers.lock().insert(buffer_id, Arc::new(buffer));
        Ok(())
    }

    /// Register a bind group under a stable id.
    ///
    /// The id is the value passed to `CommandBuffer::set_bind_group` /
    /// `RenderPassEncoder::set_bind_group`. Build the bind group against the
    /// pipeline's auto-derived layout: fetch the pipeline with
    /// [`Self::pipeline`] and call `get_bind_group_layout(index)` on it.
    ///
    /// The bind group, and every buffer, texture view and sampler in it,
    /// must have been created on this executor's device
    /// ([`WgpuContext::device`] of the context passed to [`Self::new`]).
    /// wgpu 23 exposes no way to check the origin of a `wgpu::BindGroup`,
    /// so this cannot be validated here: objects from a different
    /// `WgpuContext` belong to a different wgpu instance and make wgpu
    /// panic when the bind group is used.
    pub fn register_bind_group(&self, bind_group_id: u64, bind_group: wgpu::BindGroup) {
        self.bind_groups
            .lock()
            .insert(bind_group_id, Arc::new(bind_group));
    }

    /// Look up a registered pipeline (e.g. to derive bind group layouts).
    pub fn pipeline(&self, pipeline_id: u64) -> Option<Arc<wgpu::RenderPipeline>> {
        self.pipeline_by_id.lock().get(&pipeline_id).cloned()
    }

    /// Look up an uploaded buffer.
    pub fn buffer(&self, buffer_id: u64) -> Option<Arc<wgpu::Buffer>> {
        self.buffers.lock().get(&buffer_id).cloned()
    }

    /// Number of registered bind groups.
    pub fn registered_bind_group_count(&self) -> usize {
        self.bind_groups.lock().len()
    }

    /// Number of pipelines currently cached.
    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    /// Number of registered (`pipeline_id` → pipeline) mappings.
    pub fn registered_pipeline_count(&self) -> usize {
        self.pipeline_by_id.lock().len()
    }

    /// Execute a recorded command buffer against the given surface.
    ///
    /// Walks the `DrawCommand` stream, translates each entry to the wgpu
    /// equivalent, and submits the resulting command buffer to the queue.
    ///
    /// # Errors
    ///
    /// Nothing is submitted and [`GpuError::OperationFailed`] is returned if
    /// the stream cannot be executed faithfully:
    ///
    /// * a pipeline, buffer or bind group id that was never registered;
    /// * a buffer range or draw range that overflows or lies outside the
    ///   buffer, or a scissor rectangle whose far edge overflows `u32` (a
    ///   scissor that merely reaches past the surface is clipped to it);
    /// * a `surface` created by a different [`WgpuContext`] than this
    ///   executor (checked before anything is encoded);
    /// * a texture copy command (not supported by this executor);
    /// * anything wgpu itself rejects (drawing without a pipeline, a missing
    ///   bind group, mismatched attachments, ...): encoding and submission
    ///   run inside an error scope, so these come back as `Err` instead of
    ///   reaching wgpu's panicking uncaptured-error handler.
    ///
    /// Compute dispatches (and compute-pass pipeline/bind-group state) are
    /// skipped and counted in
    /// [`ExecuteStats::unsupported_compute_dispatches`].
    pub fn execute(
        &self,
        surface: &WgpuSurface,
        commands: &CommandBuffer,
    ) -> GpuResult<ExecuteStats> {
        // A surface from another context lives in a different wgpu instance:
        // its handles mean nothing to this device, and wgpu-core asserts
        // (panics) on them instead of reporting a validation error.
        if !Arc::ptr_eq(&self.device, &surface.device) {
            return Err(GpuError::OperationFailed(
                "surface was created by a different WgpuContext than this executor".into(),
            ));
        }
        with_error_scope(&self.device, || self.execute_unscoped(surface, commands)).map_err(
            |e| GpuError::OperationFailed(format!("command buffer rejected by wgpu: {e}")),
        )?
    }

    /// Body of [`Self::execute`]; must run inside an error scope.
    #[allow(
        clippy::significant_drop_tightening,
        reason = "the registry guards must outlive the encoder calls that borrow the objects they hold"
    )]
    fn execute_unscoped(
        &self,
        surface: &WgpuSurface,
        commands: &CommandBuffer,
    ) -> GpuResult<ExecuteStats> {
        let mut stats = ExecuteStats::default();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("skia-rs executor encoder"),
            });

        // We split the DrawCommand stream into render passes. A pass starts
        // on Clear (or on the first draw/state-setter encountered) and ends
        // when we see a copy command, another Clear, or the stream ends.
        //
        // For the first pass with no prior Clear the surface is loaded (not
        // cleared). This matches the default wgpu behaviour and lets
        // consumers record a Clear command explicitly when they want one.
        //
        // `open` is `None` outside a pass and `Some(clear)` inside one.
        let mut open: Option<Option<wgpu::Color>> = None;
        let mut pending_ops: Vec<&DrawCommand> = Vec::new();

        for cmd in commands.commands() {
            match cmd {
                DrawCommand::Clear { color } => {
                    // Close any existing pass first, then start a fresh one
                    // with the clear color recorded.
                    if let Some(clear) = open.take() {
                        self.encode_pass(&mut encoder, clear, &pending_ops, &mut stats, surface)?;
                        pending_ops.clear();
                    }
                    stats.clears += 1;
                    open = Some(Some(clear_color_for_format(
                        f64::from(color.red()) / 255.0,
                        f64::from(color.green()) / 255.0,
                        f64::from(color.blue()) / 255.0,
                        f64::from(color.alpha()) / 255.0,
                        surface.format,
                    )));
                }
                DrawCommand::CopyBufferToBuffer {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    // Flush any open render pass first — copies must run
                    // outside a render pass.
                    if let Some(clear) = open.take() {
                        self.encode_pass(&mut encoder, clear, &pending_ops, &mut stats, surface)?;
                        pending_ops.clear();
                    }
                    let buffers = self.buffers.lock();
                    let source = buffers.get(src).ok_or_else(|| unknown_id("buffer", *src))?;
                    let dest = buffers.get(dst).ok_or_else(|| unknown_id("buffer", *dst))?;
                    encoder.copy_buffer_to_buffer(source, *src_offset, dest, *dst_offset, *size);
                    stats.bytes_copied = stats.bytes_copied.saturating_add(*size);
                }
                DrawCommand::CopyBufferToTexture { .. }
                | DrawCommand::CopyTextureToBuffer { .. }
                | DrawCommand::CopyTextureToTexture { .. } => {
                    // The executor has no texture registry. Dropping the
                    // command would silently produce the wrong frame, so
                    // refuse the whole buffer instead.
                    return Err(GpuError::OperationFailed(
                        "texture copy commands are not supported by WgpuExecutor".into(),
                    ));
                }
                DrawCommand::DispatchCompute { .. } => {
                    // This render-pass executor does not support compute
                    // dispatches. Reject by skipping — crucially, do NOT push
                    // it into `pending_ops` where it would be replayed as a
                    // draw call.
                    stats.unsupported_compute_dispatches += 1;
                }
                // Compute-pass state belongs to the skipped dispatches; it
                // must not open or leak into a render pass.
                DrawCommand::SetComputePipeline { .. }
                | DrawCommand::SetComputeBindGroup { .. } => {}
                other => {
                    // Anything else is pass content.
                    if open.is_none() {
                        open = Some(None);
                    }
                    pending_ops.push(other);
                }
            }
        }

        // Flush any remaining pending pass.
        if let Some(clear) = open.take() {
            self.encode_pass(&mut encoder, clear, &pending_ops, &mut stats, surface)?;
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        Ok(stats)
    }

    /// Encode one render pass: optional clear plus `ops`.
    #[allow(
        clippy::significant_drop_tightening,
        reason = "the registry guards must outlive the encoder calls that borrow the objects they hold"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "one arm per DrawCommand; splitting the match would only hide the replay table"
    )]
    fn encode_pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        clear: Option<wgpu::Color>,
        ops: &[&DrawCommand],
        stats: &mut ExecuteStats,
        surface: &WgpuSurface,
    ) -> GpuResult<()> {
        if clear.is_none() && ops.is_empty() {
            return Ok(());
        }

        // Attach the stencil buffer (if enabled) and clear it at pass
        // start, so stencil-then-cover works and no stencil state
        // leaks between path draws.
        let stencil_guard = self.stencil.lock();
        let stencil_view = stencil_guard
            .as_ref()
            .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
        let depth_stencil_attachment =
            stencil_view
                .as_ref()
                .map(|v| wgpu::RenderPassDepthStencilAttachment {
                    view: v,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0),
                        store: wgpu::StoreOp::Store,
                    }),
                });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("skia-rs render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &surface.view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        // Hold the registries for the duration of the pass so the bound
        // objects stay alive.
        let pipelines = self.pipeline_by_id.lock();
        let buffers = self.buffers.lock();
        let bind_groups = self.bind_groups.lock();

        for cmd in ops {
            match *cmd {
                DrawCommand::SetPipeline { pipeline_id } => {
                    let pipeline = pipelines
                        .get(pipeline_id)
                        .ok_or_else(|| unknown_id("pipeline", *pipeline_id))?;
                    pass.set_pipeline(pipeline);
                    stats.pipeline_switches += 1;
                }
                DrawCommand::SetVertexBuffer {
                    slot,
                    buffer_id,
                    offset,
                    size,
                } => {
                    let buffer = buffers
                        .get(buffer_id)
                        .ok_or_else(|| unknown_id("buffer", *buffer_id))?;
                    pass.set_vertex_buffer(*slot, checked_slice(buffer, *offset, *size)?);
                }
                DrawCommand::SetIndexBuffer {
                    buffer_id,
                    format,
                    offset,
                    size,
                } => {
                    let buffer = buffers
                        .get(buffer_id)
                        .ok_or_else(|| unknown_id("buffer", *buffer_id))?;
                    pass.set_index_buffer(
                        checked_slice(buffer, *offset, *size)?,
                        convert_index_format(*format),
                    );
                }
                DrawCommand::SetBindGroup {
                    index,
                    bind_group_id,
                    dynamic_offsets,
                } => {
                    let bind_group = bind_groups
                        .get(bind_group_id)
                        .ok_or_else(|| unknown_id("bind group", *bind_group_id))?;
                    pass.set_bind_group(*index, &**bind_group, dynamic_offsets);
                }
                DrawCommand::SetScissor { rect } => {
                    // An overflowing box is corrupt input; one that merely
                    // reaches past the target is intersected with it, as
                    // Skia does with the render target's bounds.
                    if rect.x.checked_add(rect.width).is_none()
                        || rect.y.checked_add(rect.height).is_none()
                    {
                        return Err(GpuError::OperationFailed(format!(
                            "scissor rect {rect:?} overflows"
                        )));
                    }
                    let clamped = rect.clamp_to_framebuffer(surface.width, surface.height);
                    pass.set_scissor_rect(clamped.x, clamped.y, clamped.width, clamped.height);
                }
                DrawCommand::SetViewport { viewport } => {
                    pass.set_viewport(
                        viewport.x,
                        viewport.y,
                        viewport.width,
                        viewport.height,
                        viewport.min_depth,
                        viewport.max_depth,
                    );
                }
                DrawCommand::SetBlendConstant { color } => {
                    pass.set_blend_constant(wgpu::Color {
                        r: f64::from(color[0]),
                        g: f64::from(color[1]),
                        b: f64::from(color[2]),
                        a: f64::from(color[3]),
                    });
                }
                DrawCommand::SetStencilReference { reference } => {
                    pass.set_stencil_reference(*reference);
                }
                DrawCommand::Draw {
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                } => {
                    pass.draw(
                        checked_range("vertex", *first_vertex, *vertex_count)?,
                        checked_range("instance", *first_instance, *instance_count)?,
                    );
                    stats.draws += 1;
                }
                DrawCommand::DrawIndexed {
                    index_count,
                    instance_count,
                    first_index,
                    base_vertex,
                    first_instance,
                } => {
                    pass.draw_indexed(
                        checked_range("index", *first_index, *index_count)?,
                        *base_vertex,
                        checked_range("instance", *first_instance, *instance_count)?,
                    );
                    stats.indexed_draws += 1;
                }
                DrawCommand::PushDebugGroup { label } => {
                    pass.push_debug_group(label);
                }
                DrawCommand::PopDebugGroup => {
                    pass.pop_debug_group();
                }
                DrawCommand::InsertDebugMarker { label } => {
                    pass.insert_debug_marker(label);
                }
                // These are all split out by `execute_unscoped` before a
                // pass is encoded; seeing one here is a bug in that split.
                DrawCommand::CopyBufferToBuffer { .. }
                | DrawCommand::CopyBufferToTexture { .. }
                | DrawCommand::CopyTextureToBuffer { .. }
                | DrawCommand::CopyTextureToTexture { .. }
                | DrawCommand::Clear { .. }
                | DrawCommand::DispatchCompute { .. }
                | DrawCommand::SetComputePipeline { .. }
                | DrawCommand::SetComputeBindGroup { .. } => {
                    return Err(GpuError::OperationFailed(
                        "non-pass command reached render pass encoding".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Error for a command that names an object the executor does not know.
fn unknown_id(kind: &str, id: u64) -> GpuError {
    GpuError::OperationFailed(format!("command buffer references unknown {kind} id {id}"))
}

/// `first..first + count`, or an error if the end overflows `u32`.
fn checked_range(kind: &str, first: u32, count: u32) -> GpuResult<std::ops::Range<u32>> {
    first
        .checked_add(count)
        .map(|end| first..end)
        .ok_or_else(|| {
            GpuError::OperationFailed(format!(
                "{kind} range starting at {first} with count {count} overflows u32"
            ))
        })
}

/// Validate a `(buffer_size, offset, size)` binding range. `wgpu::Buffer::slice`
/// panics on an empty or out-of-range slice, so this must be checked first.
fn validate_buffer_range(buffer_size: u64, offset: u64, size: Option<u64>) -> GpuResult<()> {
    let in_range = size.map_or(offset < buffer_size, |len| {
        len > 0
            && offset
                .checked_add(len)
                .is_some_and(|end| end <= buffer_size)
    });
    if in_range {
        Ok(())
    } else {
        Err(GpuError::OperationFailed(format!(
            "buffer range (offset {offset}, size {size:?}) is empty or outside a buffer of {buffer_size} bytes"
        )))
    }
}

/// Check an upload of `len` bytes with `usage` against what wgpu would
/// reject outright, and return the buffer size to allocate: `len` rounded up
/// to [`wgpu::COPY_BUFFER_ALIGNMENT`] (a buffer mapped at creation must have
/// an aligned size), or 0 for an empty upload.
fn validate_buffer_upload(
    len: usize,
    usage: wgpu::BufferUsages,
    max_buffer_size: u64,
) -> GpuResult<u64> {
    if usage.is_empty() {
        return Err(GpuError::ResourceCreation(
            "buffer usage must not be empty".into(),
        ));
    }
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    let size = u64::try_from(len)
        .ok()
        .and_then(|len| len.div_ceil(align).checked_mul(align))
        .filter(|size| *size <= max_buffer_size)
        .ok_or_else(|| {
            GpuError::ResourceCreation(format!(
                "buffer of {len} bytes exceeds the device limit of {max_buffer_size} bytes"
            ))
        })?;
    Ok(size)
}

/// Slice `buffer` after validating the range.
fn checked_slice(
    buffer: &wgpu::Buffer,
    offset: u64,
    size: Option<u64>,
) -> GpuResult<wgpu::BufferSlice<'_>> {
    validate_buffer_range(buffer.size(), offset, size)?;
    Ok(size.map_or_else(
        || buffer.slice(offset..),
        |len| buffer.slice(offset..offset + len),
    ))
}

// ---------------------------------------------------------------------------
// Stencil-then-cover integration (gap C-3).
//
// Provide a dedicated helper that provisions a stencil buffer on the surface
// and plays back a `StencilCoverResult` against it. This is the minimum
// viable integration: it closes the loop so `prepare_stencil_cover` output
// is actually consumed by the GPU.
// ---------------------------------------------------------------------------

/// The tightly packed row size of a `width x height` readback with
/// `bytes_per_pixel`, if a `dst_len`-byte destination with `dst_row_bytes`
/// stride can hold every row; `None` if any row would not fit.
// Only the (non-wasm) synchronous read-back path needs this.
#[cfg(any(not(target_arch = "wasm32"), test))]
fn readback_row_bytes(
    width: usize,
    height: usize,
    bytes_per_pixel: usize,
    dst_len: usize,
    dst_row_bytes: usize,
) -> Option<usize> {
    let row_bytes = width.checked_mul(bytes_per_pixel)?;
    let needed = required_pixel_bytes(row_bytes, height, dst_row_bytes)?;
    (needed <= dst_len).then_some(row_bytes)
}

/// Surface-side stencil buffer attached to a `WgpuSurface` for stencil-cover
/// rendering.
pub struct WgpuStencilSurface {
    depth_stencil_texture: wgpu::Texture,
    depth_stencil_view: wgpu::TextureView,
}

impl WgpuStencilSurface {
    /// Allocate a depth-24/stencil-8 attachment matching `surface` dimensions.
    pub fn new(device: &wgpu::Device, surface: &WgpuSurface) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("skia-rs stencil buffer"),
            size: wgpu::Extent3d {
                width: surface.width,
                height: surface.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: surface.sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24PlusStencil8,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            depth_stencil_texture: texture,
            depth_stencil_view: view,
        }
    }

    /// Access the stencil view (for passing into a render pass).
    #[must_use]
    pub const fn view(&self) -> &wgpu::TextureView {
        &self.depth_stencil_view
    }

    /// Access the stencil texture.
    #[must_use]
    pub const fn texture(&self) -> &wgpu::Texture {
        &self.depth_stencil_texture
    }
}

// =============================================================================
// GpuImageBackend implementation
//
// Uploads raster pixels into a real `wgpu::Texture` and reads them back via
// a staging buffer + async map. The backend owns the textures behind an
// `Arc<RwLock<HashMap<u64, wgpu::Texture>>>` so `upload`/`read_back`/`release`
// can look up textures by the `GpuTextureHandle.id` assigned at upload time.
// =============================================================================

use skia_rs_codec::{
    GpuBackend as CodecGpuBackend, GpuImageBackend, GpuImageError,
    GpuTextureFormat as CodecGpuTextureFormat, GpuTextureHandle as CodecGpuTextureHandle,
    ImageInfo as CodecImageInfo,
};

/// A [`GpuImageBackend`] implementation backed by a shared wgpu device/queue.
///
/// Install the backend on a `GpuImage` via `GpuImage::set_backend`. Uploads
/// create a standalone `wgpu::Texture` (2D, `COPY_DST | COPY_SRC | TEXTURE_BINDING`)
/// and are tracked in an internal map keyed by an opaque handle id. `read_back`
/// copies the texture into a temporary staging buffer, maps it, and fills the
/// destination buffer. `release` drops the cached texture, freeing device
/// memory.
#[derive(Clone)]
pub struct WgpuGpuImageBackend {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    textures: Arc<Mutex<HashMap<u64, wgpu::Texture>>>,
    next_id: Arc<std::sync::atomic::AtomicU64>,
}

impl std::fmt::Debug for WgpuGpuImageBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuGpuImageBackend")
            .field("live_textures", &self.textures.lock().len())
            .finish_non_exhaustive()
    }
}

impl WgpuGpuImageBackend {
    /// Build a backend from an existing `WgpuContext`.
    #[must_use]
    pub fn new(context: &WgpuContext) -> Self {
        Self {
            device: context.device.clone(),
            queue: context.queue.clone(),
            textures: Arc::new(Mutex::new(HashMap::new())),
            next_id: Arc::new(std::sync::atomic::AtomicU64::new(1)),
        }
    }

    /// Number of live GPU textures held by this backend.
    #[must_use]
    pub fn live_texture_count(&self) -> usize {
        self.textures.lock().len()
    }
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "fallible by design: GpuImageError::UnsupportedFormat is the slot for codec formats wgpu cannot represent"
)]
const fn codec_format_to_wgpu(
    format: CodecGpuTextureFormat,
) -> Result<wgpu::TextureFormat, GpuImageError> {
    Ok(match format {
        CodecGpuTextureFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        CodecGpuTextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        CodecGpuTextureFormat::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
        CodecGpuTextureFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
        CodecGpuTextureFormat::Rgb10a2Unorm => wgpu::TextureFormat::Rgb10a2Unorm,
        CodecGpuTextureFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
    })
}

/// Validated dimensions of an image transfer.
struct ImageLayout {
    width: u32,
    height: u32,
    /// Bytes in one row of pixels (no padding).
    row_len: u32,
}

/// Validate image dimensions for a transfer of `bytes_per_pixel`-sized
/// texels against the device's texture size limit.
fn image_layout(
    info: &CodecImageInfo,
    bytes_per_pixel: usize,
    max_dimension: u32,
) -> Result<ImageLayout, String> {
    let width = u32::try_from(info.width()).ok().filter(|w| *w > 0);
    let height = u32::try_from(info.height()).ok().filter(|h| *h > 0);
    let (Some(width), Some(height)) = (width, height) else {
        return Err("empty image".into());
    };
    if width > max_dimension || height > max_dimension {
        return Err(format!(
            "image size {width}x{height} exceeds the device limit of {max_dimension}"
        ));
    }
    let row_len = u32::try_from(bytes_per_pixel)
        .ok()
        .and_then(|bpp| width.checked_mul(bpp))
        .ok_or_else(|| String::from("row size overflows"))?;
    Ok(ImageLayout {
        width,
        height,
        row_len,
    })
}

/// Check that a pixel buffer of `len` bytes with rows `stride` apart holds
/// the whole image described by `layout`.
fn check_pixel_buffer(layout: &ImageLayout, len: usize, stride: usize) -> Result<(), String> {
    let needed = required_pixel_bytes(layout.row_len as usize, layout.height as usize, stride)
        .ok_or_else(|| {
            format!(
                "row stride {stride} is smaller than one row of pixels ({} bytes)",
                layout.row_len
            )
        })?;
    if len < needed {
        return Err(format!(
            "pixel buffer holds {len} bytes but the image needs {needed}"
        ));
    }
    Ok(())
}

impl GpuImageBackend for WgpuGpuImageBackend {
    fn upload(
        &self,
        info: &CodecImageInfo,
        format: CodecGpuTextureFormat,
        pixels: &[u8],
        row_bytes: usize,
    ) -> Result<CodecGpuTextureHandle, GpuImageError> {
        if info.is_empty() {
            return Err(GpuImageError::UploadFailed("empty image".into()));
        }
        let wgpu_format = codec_format_to_wgpu(format)?;

        // Validate everything wgpu would otherwise reject with a validation
        // error (a panic by default): dimensions, stride, buffer length.
        let layout = image_layout(
            info,
            format.bytes_per_pixel(),
            self.device.limits().max_texture_dimension_2d,
        )
        .map_err(GpuImageError::UploadFailed)?;
        check_pixel_buffer(&layout, pixels.len(), row_bytes)
            .map_err(GpuImageError::UploadFailed)?;
        let bytes_per_row = u32::try_from(row_bytes)
            .map_err(|_| GpuImageError::UploadFailed("row stride does not fit in u32".into()))?;
        let (width, height) = (layout.width, layout.height);

        let texture = with_error_scope(&self.device, || {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("skia-rs gpu image"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu_format,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });

            self.queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            // Ensure the write is visible to subsequent read-backs immediately.
            self.queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
            texture
        })
        .map_err(GpuImageError::UploadFailed)?;

        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.textures.lock().insert(id, texture);

        Ok(CodecGpuTextureHandle {
            id,
            backend: CodecGpuBackend::WebGpu,
        })
    }

    #[cfg(target_arch = "wasm32")]
    fn read_back(
        &self,
        _handle: &CodecGpuTextureHandle,
        _info: &CodecImageInfo,
        _format: CodecGpuTextureFormat,
        _dst: &mut [u8],
        _dst_row_bytes: usize,
    ) -> Result<(), GpuImageError> {
        // Buffer mapping only completes on the browser event loop; blocking
        // on it here would hang.
        Err(GpuImageError::ReadBackFailed(
            "synchronous read-back is not available on wasm32".into(),
        ))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn read_back(
        &self,
        handle: &CodecGpuTextureHandle,
        info: &CodecImageInfo,
        format: CodecGpuTextureFormat,
        dst: &mut [u8],
        dst_row_bytes: usize,
    ) -> Result<(), GpuImageError> {
        let fail = GpuImageError::ReadBackFailed;

        // Validate the request before any GPU work: dimensions, that `dst`
        // can hold every row at the given stride (a too-small stride used to
        // make rows overwrite each other and still return `Ok`), and that
        // the request matches the texture being read.
        let layout = image_layout(
            info,
            format.bytes_per_pixel(),
            self.device.limits().max_texture_dimension_2d,
        )
        .map_err(fail)?;
        check_pixel_buffer(&layout, dst.len(), dst_row_bytes).map_err(fail)?;
        let (width, height) = (layout.width, layout.height);
        let unpadded_bpr = layout.row_len;
        // wgpu requires buffer rows to be aligned to COPY_BYTES_PER_ROW_ALIGNMENT (256).
        let padded_bpr =
            padded_row_bytes(unpadded_bpr).ok_or_else(|| fail("row size overflows".into()))?;
        let buffer_size = u64::from(padded_bpr)
            .checked_mul(u64::from(height))
            .ok_or_else(|| fail("buffer size overflows".into()))?;

        let textures = self.textures.lock();
        let texture = textures
            .get(&handle.id)
            .ok_or_else(|| fail(format!("unknown handle {}", handle.id)))?;
        if texture.width() != width || texture.height() != height {
            return Err(fail(format!(
                "requested {width}x{height} but the texture is {}x{}",
                texture.width(),
                texture.height()
            )));
        }
        if codec_format_to_wgpu(format)? != texture.format() {
            return Err(fail(format!(
                "requested format {format:?} does not match the texture format {:?}",
                texture.format()
            )));
        }

        let staging = with_error_scope(&self.device, || {
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("skia-rs gpu image staging"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("skia-rs gpu image readback"),
                });
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &staging,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit(Some(encoder.finish()));
            staging
        })
        .map_err(fail)?;

        // Release the textures lock before blocking on map_async.
        drop(textures);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| fail(e.to_string()))?
            .map_err(|e| fail(e.to_string()))?;

        {
            let data = slice.get_mapped_range();
            let len = unpadded_bpr as usize;
            for y in 0..height as usize {
                let src_off = y * padded_bpr as usize;
                let dst_off = y * dst_row_bytes;
                let src_row = data
                    .get(src_off..src_off + len)
                    .ok_or_else(|| fail("mapped buffer is shorter than expected".into()))?;
                dst[dst_off..dst_off + len].copy_from_slice(src_row);
            }
        }
        staging.unmap();

        Ok(())
    }

    fn release(&self, handle: &CodecGpuTextureHandle) {
        // Dropping the texture releases GPU memory.
        self.textures.lock().remove(&handle.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real device, or `None` (with a note on stderr) when the host has
    /// no adapter. Device-dependent tests skip in that case -- unless
    /// `SKIA_RS_REQUIRE_GPU` is set (non-empty and not `0`), when a missing
    /// adapter panics instead.
    fn test_context() -> Option<WgpuContext> {
        match WgpuContext::new_blocking() {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                crate::device_test::skip(&format!("no wgpu adapter is available ({e})"));
                None
            }
        }
    }

    #[test]
    fn test_debug_labels_are_opt_in() {
        // `InstanceFlags::DEBUG` makes wgpu name Vulkan objects, which
        // crashes inside the Vulkan loader when contexts on several threads
        // overlap; it must never be on unless asked for (or forced through
        // wgpu's environment variable).
        if std::env::var_os("WGPU_DEBUG").is_some() {
            return;
        }
        let default_flags = WgpuContextOptions::default().instance_flags();
        assert!(!default_flags.contains(wgpu::InstanceFlags::DEBUG));
        let opted_in = WgpuContextOptions {
            debug_labels: true,
            ..WgpuContextOptions::default()
        };
        assert!(
            opted_in
                .instance_flags()
                .contains(wgpu::InstanceFlags::DEBUG)
        );
    }

    fn surface(ctx: &WgpuContext, width: u32, height: u32, format: TextureFormat) -> WgpuSurface {
        ctx.create_surface(&GpuSurfaceProps::new(width, height).with_format(format))
            .expect("valid surface props")
    }

    fn read_rgba(surface: &WgpuSurface) -> Vec<u8> {
        let mut pixels = vec![0u8; (surface.width() * surface.height() * 4) as usize];
        surface
            .try_read_pixels(&mut pixels, surface.width() as usize * 4)
            .expect("read back");
        pixels
    }

    #[test]
    fn test_execute_rejects_surface_from_another_context() {
        let _device_lock = crate::device_test::lock();
        // Regression: a surface from a second context reached wgpu-core,
        // which asserts ("TextureView ... is no longer alive") instead of
        // reporting an error.
        let Some(ctx) = test_context() else { return };
        let Some(other) = test_context() else { return };
        let executor = WgpuExecutor::new(&ctx);
        let foreign = surface(&other, 4, 4, TextureFormat::Rgba8Unorm);
        let mut commands = CommandBuffer::new();
        commands.clear(Color::from_argb(255, 0, 255, 0));
        let err = executor
            .execute(&foreign, &commands)
            .expect_err("foreign surface must be rejected");
        assert!(
            matches!(&err, GpuError::OperationFailed(msg) if msg.contains("different WgpuContext")),
            "{err:?}"
        );
        // Both contexts stay usable.
        let own = surface(&ctx, 4, 4, TextureFormat::Rgba8Unorm);
        executor.execute(&own, &commands).expect("own surface");
        assert_eq!(&read_rgba(&own)[0..4], &[0, 255, 0, 255]);
        WgpuExecutor::new(&other)
            .execute(&foreign, &commands)
            .expect("matching executor");
        assert_eq!(&read_rgba(&foreign)[0..4], &[0, 255, 0, 255]);
    }

    #[test]
    fn test_srgb_target_draws_match_clear_and_unorm_targets() {
        // Regression: the built-in shaders wrote sRGB-encoded colours to
        // `*UnormSrgb` targets unconverted, so the target encoded them a
        // second time: (128, 64, 32) read back as (188, 137, 99) while a
        // clear with the same colour read back as (128, 64, 32).
        use skia_rs_core::{Color4f, Point};
        use skia_rs_paint::shader::{LinearGradient, TileMode};
        let _device_lock = crate::device_test::lock();

        let Some(ctx) = test_context() else { return };
        let close = |a: &[u8], b: &[u8]| a.iter().zip(b).all(|(x, y)| x.abs_diff(*y) <= 2);

        let mut solid = skia_rs_paint::Paint::new();
        solid.set_color32(Color::from_argb(255, 128, 64, 32));
        for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Rgba8Unorm] {
            let drawn = render_paint_plan_to(&ctx, &solid, 4, format);
            assert!(
                close(&drawn[0..4], &[128, 64, 32, 255]),
                "{format:?}: {:?}",
                &drawn[0..4]
            );

            let cleared = surface(&ctx, 4, 4, format);
            let mut commands = CommandBuffer::new();
            commands.clear(Color::from_argb(255, 128, 64, 32));
            WgpuExecutor::new(&ctx)
                .execute(&cleared, &commands)
                .expect("clear");
            assert!(
                close(&read_rgba(&cleared)[0..4], &drawn[0..4]),
                "{format:?}"
            );
        }

        // Translucent solid and a gradient: same bytes on both target kinds.
        let mut translucent = skia_rs_paint::Paint::new();
        translucent.set_color32(Color::from_argb(128, 200, 100, 50));
        let mut gradient = skia_rs_paint::Paint::new();
        gradient.set_shader(Some(std::sync::Arc::new(LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(8.0, 0.0),
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 0.5),
            ],
            None,
            TileMode::Clamp,
        ))));
        for paint in [&translucent, &gradient] {
            let linear = render_paint_plan_to(&ctx, paint, 8, TextureFormat::Rgba8Unorm);
            let srgb = render_paint_plan_to(&ctx, paint, 8, TextureFormat::Rgba8UnormSrgb);
            for (i, (a, b)) in linear
                .as_chunks::<4>()
                .0
                .iter()
                .zip(srgb.as_chunks::<4>().0)
                .enumerate()
            {
                assert!(close(a, b), "pixel {i}: unorm {a:?} vs srgb {b:?}");
            }
        }
    }

    #[test]
    fn test_validate_surface_props() {
        // Regression: `GpuSurfaceProps::default()` is 0x0 and used to reach
        // wgpu, whose validation error panics by default.
        let max = 8192;
        assert!(matches!(
            validate_surface_props(&GpuSurfaceProps::default(), max),
            Err(GpuError::SurfaceCreation(_))
        ));
        assert!(validate_surface_props(&GpuSurfaceProps::new(0, 16), max).is_err());
        assert!(validate_surface_props(&GpuSurfaceProps::new(16, 0), max).is_err());
        assert!(validate_surface_props(&GpuSurfaceProps::new(max + 1, 16), max).is_err());
        assert!(validate_surface_props(&GpuSurfaceProps::new(16, max + 1), max).is_err());
        for bad in [0, 2, 3, 8, 16] {
            let props = GpuSurfaceProps::new(16, 16).with_sample_count(bad);
            assert!(
                validate_surface_props(&props, max).is_err(),
                "sample count {bad}"
            );
        }
        assert!(validate_surface_props(&GpuSurfaceProps::new(max, 1), max).is_ok());
        let msaa = GpuSurfaceProps::new(16, 16).with_sample_count(4);
        assert!(validate_surface_props(&msaa, max).is_ok());
    }

    #[test]
    fn test_required_pixel_bytes() {
        // 3 rows of 8 bytes, 10 apart: last row needs only its 8 bytes.
        assert_eq!(required_pixel_bytes(8, 3, 10), Some(28));
        assert_eq!(required_pixel_bytes(8, 3, 8), Some(24));
        assert_eq!(required_pixel_bytes(8, 1, 8), Some(8));
        // Stride smaller than a row would make rows overlap.
        assert_eq!(required_pixel_bytes(8, 3, 7), None);
        assert_eq!(required_pixel_bytes(8, 3, 0), None);
        assert_eq!(required_pixel_bytes(8, 0, 8), Some(0));
        assert_eq!(required_pixel_bytes(8, usize::MAX, usize::MAX), None);
        assert_eq!(padded_row_bytes(1), Some(256));
        assert_eq!(padded_row_bytes(256), Some(256));
        assert_eq!(padded_row_bytes(257), Some(512));
        assert_eq!(padded_row_bytes(u32::MAX), None);
    }

    #[test]
    fn test_buffer_and_draw_range_validation() {
        // Regression: `offset + size` / `first + count` overflowed, and
        // `wgpu::Buffer::slice` panics on empty or out-of-range slices.
        assert!(validate_buffer_range(64, 0, None).is_ok());
        assert!(validate_buffer_range(64, 16, Some(48)).is_ok());
        assert!(validate_buffer_range(64, 64, None).is_err(), "empty tail");
        assert!(validate_buffer_range(64, 16, Some(49)).is_err());
        assert!(validate_buffer_range(64, 0, Some(0)).is_err());
        assert!(validate_buffer_range(64, u64::MAX, Some(2)).is_err());
        assert!(validate_buffer_range(0, 0, None).is_err());

        assert_eq!(checked_range("vertex", 2, 6).unwrap(), 2..8);
        assert!(matches!(
            checked_range("vertex", u32::MAX, 1),
            Err(GpuError::OperationFailed(_))
        ));
    }

    #[test]
    fn test_compute_support_follows_downlevel_flags_and_limits() {
        // Regression: `compute_support` was hard-coded to `true`.
        let all = wgpu::DownlevelFlags::all();
        let no_compute = all - wgpu::DownlevelFlags::COMPUTE_SHADERS;
        assert!(compute_supported(all, &wgpu::Limits::default()));
        assert!(compute_supported(all, &wgpu::Limits::downlevel_defaults()));
        assert!(!compute_supported(no_compute, &wgpu::Limits::default()));
        // WebGL2 limits zero every compute limit, whatever the adapter.
        assert!(!compute_supported(
            all,
            &wgpu::Limits::downlevel_webgl2_defaults()
        ));
    }

    #[test]
    fn test_validate_buffer_upload() {
        let max = 1 << 20;
        let usage = wgpu::BufferUsages::VERTEX;
        assert_eq!(validate_buffer_upload(0, usage, max).unwrap(), 0);
        assert_eq!(validate_buffer_upload(1, usage, max).unwrap(), 4);
        assert_eq!(validate_buffer_upload(16, usage, max).unwrap(), 16);
        assert_eq!(
            validate_buffer_upload(1 << 20, usage, max).unwrap(),
            1 << 20
        );
        for (len, usage) in [
            (16, wgpu::BufferUsages::empty()),
            ((1 << 20) + 1, usage),
            (usize::MAX, usage),
        ] {
            assert!(matches!(
                validate_buffer_upload(len, usage, max),
                Err(GpuError::ResourceCreation(_))
            ));
        }
    }

    #[test]
    fn test_upload_buffer_reports_errors_instead_of_panicking() {
        let _device_lock = crate::device_test::lock();
        // Regression: `upload_buffer` had no error scope, so an empty or
        // invalid usage reached wgpu's panicking uncaptured-error handler.
        let Some(ctx) = test_context() else { return };
        let executor = WgpuExecutor::new(&ctx);
        let data = [1u8, 2, 3, 4, 5, 6];

        assert!(matches!(
            executor.upload_buffer(1, &data, wgpu::BufferUsages::empty()),
            Err(GpuError::ResourceCreation(_))
        ));
        // Rejected by wgpu itself (MAP_READ may only be combined with
        // COPY_DST), not by our own checks.
        assert!(matches!(
            executor.upload_buffer(
                1,
                &data,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::VERTEX
            ),
            Err(GpuError::ResourceCreation(_))
        ));
        assert!(executor.buffer(1).is_none(), "nothing registered on error");

        executor
            .upload_buffer(
                1,
                &data,
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
            )
            .unwrap();
        let buffer = executor.buffer(1).expect("registered");
        assert_eq!(buffer.size(), 8, "padded to the copy alignment");
        // A failed re-upload keeps the registered buffer.
        assert!(
            executor
                .upload_buffer(1, &data, wgpu::BufferUsages::empty())
                .is_err()
        );
        assert_eq!(executor.buffer(1).expect("still registered").size(), 8);
        executor
            .upload_buffer(2, &[], wgpu::BufferUsages::VERTEX)
            .unwrap();
        assert_eq!(executor.buffer(2).expect("registered").size(), 0);

        // The uploaded bytes are really in the buffer: copy them into a
        // mappable buffer through the executor and read them back.
        let readback = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 8,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&buffer, 0, &readback, 0, 8);
        ctx.queue().submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
        ctx.device().poll(wgpu::Maintain::Wait);
        assert_eq!(&slice.get_mapped_range()[..6], &data);
    }

    #[test]
    fn test_image_layout_validation() {
        use skia_rs_core::{AlphaType, ColorType};
        let info = |w, h| CodecImageInfo::new(w, h, ColorType::Rgba8888, AlphaType::Premul);
        let layout = image_layout(&info(3, 2), 4, 8192).unwrap();
        assert_eq!((layout.width, layout.height, layout.row_len), (3, 2, 12));
        assert!(image_layout(&info(0, 2), 4, 8192).is_err());
        assert!(image_layout(&info(9000, 2), 4, 8192).is_err());

        // 2 rows of 12 bytes, 16 apart -> 28 bytes.
        assert!(check_pixel_buffer(&layout, 28, 16).is_ok());
        assert!(check_pixel_buffer(&layout, 27, 16).is_err(), "short buffer");
        assert!(check_pixel_buffer(&layout, 64, 11).is_err(), "stride < row");
    }

    #[test]
    fn test_surface_creation_rejects_invalid_props() {
        let _device_lock = crate::device_test::lock();
        let Some(ctx) = test_context() else { return };
        // Each of these used to panic inside wgpu.
        assert!(matches!(
            ctx.create_surface(&GpuSurfaceProps::default()),
            Err(GpuError::SurfaceCreation(_))
        ));
        assert!(
            ctx.create_surface(&GpuSurfaceProps::new(16, 16).with_sample_count(3))
                .is_err()
        );
        let too_big = ctx.capabilities().max_texture_size + 1;
        assert!(
            ctx.create_surface(&GpuSurfaceProps::new(too_big, 4))
                .is_err()
        );
        assert!(
            ctx.create_surface(
                &GpuSurfaceProps::new(4, 4).with_format(TextureFormat::Depth32Float)
            )
            .is_err()
        );

        let ok = ctx.create_surface(&GpuSurfaceProps::new(8, 4)).unwrap();
        assert_eq!((ok.width(), ok.height(), ok.sample_count()), (8, 4, 1));

        let executor = WgpuExecutor::new(&ctx);
        assert!(executor.try_enable_stencil(8, 4, 3).is_err());
        assert!(executor.try_enable_stencil(8, 4, 1).is_ok());
    }

    #[test]
    fn test_execute_clear_and_read_back() {
        let _device_lock = crate::device_test::lock();
        let Some(ctx) = test_context() else { return };
        let surface = surface(&ctx, 5, 3, TextureFormat::Rgba8Unorm);
        let executor = WgpuExecutor::new(&ctx);

        let mut commands = CommandBuffer::new();
        commands.clear(Color::from_argb(255, 255, 0, 0));
        let stats = executor.execute(&surface, &commands).unwrap();
        assert_eq!(stats.clears, 1);
        assert_eq!(stats.draws + stats.indexed_draws, 0);

        let pixels = read_rgba(&surface);
        assert_eq!(pixels.len(), 5 * 3 * 4);
        assert!(pixels.chunks(4).all(|px| px == [255, 0, 0, 255]));

        // Stride larger than a row: rows land at the stride, padding untouched.
        let mut padded = vec![7u8; 2 * 24 + 20];
        surface.try_read_pixels(&mut padded, 24).unwrap();
        assert_eq!(&padded[0..4], &[255, 0, 0, 255]);
        assert_eq!(&padded[20..24], &[7, 7, 7, 7], "padding must be untouched");
        assert_eq!(&padded[24..28], &[255, 0, 0, 255]);

        // Regression: a destination that cannot hold the surface used to
        // get a partial copy and `true`.
        let mut small = vec![9u8; 5 * 3 * 4 - 1];
        assert!(!surface.read_pixels(&mut small, 20));
        assert!(small.iter().all(|b| *b == 9), "failed read must not write");
        let mut big = vec![9u8; 4096];
        assert!(!surface.read_pixels(&mut big, 19), "stride < row bytes");
        assert!(surface.read_pixels(&mut big, 20));
    }

    #[test]
    fn test_begin_render_pass_linearizes_srgb_clear() {
        let _device_lock = crate::device_test::lock();
        // Regression: `begin_render_pass` passed the clear color through
        // unlinearized, unlike `clear()` and the executor, so an sRGB 0.5
        // clear read back as ~188 instead of ~128.
        let Some(ctx) = test_context() else { return };
        let surface = surface(&ctx, 2, 2, TextureFormat::Rgba8UnormSrgb);
        let mut encoder = ctx
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let _pass = surface.begin_render_pass(
                &mut encoder,
                &RenderPassDescriptor::color_clear(0.5, 0.5, 0.5, 1.0),
            );
        }
        ctx.queue().submit(Some(encoder.finish()));
        let via_pass = read_rgba(&surface);

        let mut surface2 = surface_for_clear(&ctx);
        surface2.clear(Color::from_argb(255, 128, 128, 128));
        let via_clear = read_rgba(&surface2);

        for (a, b) in via_pass.chunks(4).zip(via_clear.chunks(4)) {
            assert!((i32::from(a[0]) - 128).abs() <= 1, "got {}", a[0]);
            assert!((i32::from(a[0]) - i32::from(b[0])).abs() <= 1);
            assert_eq!(a[3], 255);
        }
    }

    fn surface_for_clear(ctx: &WgpuContext) -> WgpuSurface {
        surface(ctx, 2, 2, TextureFormat::Rgba8UnormSrgb)
    }

    /// Register the solid-color pipeline, a full-target quad and its bind
    /// group under id 1 / buffers 10, 11 / bind group 20.
    fn setup_solid_quad(ctx: &WgpuContext, executor: &WgpuExecutor, rgba: [f32; 4]) {
        use crate::pipeline::{
            ColorTargetState, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
        };
        use crate::shader::builtin;
        use wgpu::util::DeviceExt;

        let desc = RenderPipelineDescriptor::new(builtin::SOLID_COLOR_VS, builtin::SOLID_COLOR_FS)
            .with_vertex_buffer(VertexBufferLayout {
                stride: 16,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32x2,
                }],
            })
            .with_color_target(ColorTargetState::new(TextureFormat::Rgba8Unorm));
        executor.register_pipeline(1, &desc).unwrap();

        // Clip-space quad covering the whole target (identity transform).
        let mesh =
            crate::tessellation::tessellate_rect(skia_rs_core::Rect::new(-1.0, -1.0, 1.0, 1.0));
        let mut vertex_bytes = Vec::new();
        for v in &mesh.vertices {
            for f in v.position.iter().chain(v.uv.iter()) {
                vertex_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let index_bytes: Vec<u8> = mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        executor
            .upload_buffer(10, &vertex_bytes, wgpu::BufferUsages::VERTEX)
            .unwrap();
        executor
            .upload_buffer(11, &index_bytes, wgpu::BufferUsages::INDEX)
            .unwrap();

        let identity: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let to_bytes =
            |fs: &[f32]| -> Vec<u8> { fs.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let make_uniform = |contents: Vec<u8>| {
            ctx.device()
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: &contents,
                    usage: wgpu::BufferUsages::UNIFORM,
                })
        };
        let transform = make_uniform(to_bytes(&identity));
        let color = make_uniform(to_bytes(&rgba));
        let pipeline = executor.pipeline(1).expect("registered pipeline");
        let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: transform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: color.as_entire_binding(),
                },
            ],
        });
        executor.register_bind_group(20, bind_group);
    }

    fn solid_quad_commands() -> CommandBuffer {
        let mut commands = CommandBuffer::new();
        commands.clear(Color::from_argb(255, 0, 0, 0));
        commands.set_pipeline(1);
        commands.set_bind_group(0, 20, &[]);
        commands.set_vertex_buffer(0, 10, 0, None);
        commands.set_index_buffer(11, CrateIndexFormat::Uint32, 0, None);
        commands.draw_indexed(6, 1);
        commands
    }

    #[test]
    fn test_execute_draws_with_registered_bind_group() {
        let _device_lock = crate::device_test::lock();
        // The executor used to ignore `SetBindGroup`, so no built-in shader
        // (they all declare @group(0) uniforms) could ever be drawn through
        // it. With the registry, a solid-color quad reaches the target.
        let Some(ctx) = test_context() else { return };
        let surface = surface(&ctx, 4, 4, TextureFormat::Rgba8Unorm);
        let executor = WgpuExecutor::new(&ctx);
        setup_solid_quad(&ctx, &executor, [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(executor.registered_bind_group_count(), 1);
        assert!(executor.buffer(10).is_some() && executor.buffer(99).is_none());

        let stats = executor.execute(&surface, &solid_quad_commands()).unwrap();
        assert_eq!((stats.clears, stats.indexed_draws), (1, 1));
        assert_eq!(stats.pipeline_switches, 1);

        let pixels = read_rgba(&surface);
        assert!(
            pixels.chunks(4).all(|px| px == [0, 255, 0, 255]),
            "quad must cover the target in green, got {:?}",
            &pixels[..16]
        );

        // A scissor restricts the draw to the top-left 2x2 texels.
        let mut scissored = CommandBuffer::new();
        scissored.clear(Color::from_argb(255, 0, 0, 255));
        scissored.set_pipeline(1);
        scissored.set_bind_group(0, 20, &[]);
        scissored.set_vertex_buffer(0, 10, 0, None);
        scissored.set_index_buffer(11, CrateIndexFormat::Uint32, 0, None);
        scissored.set_scissor(crate::command::ScissorRect::new(0, 0, 2, 2));
        scissored.draw_indexed(6, 1);
        executor.execute(&surface, &scissored).unwrap();
        let pixels = read_rgba(&surface);
        for y in 0..4usize {
            for x in 0..4usize {
                let px = &pixels[(y * 4 + x) * 4..][..4];
                let expected: [u8; 4] = if x < 2 && y < 2 {
                    [0, 255, 0, 255]
                } else {
                    [0, 0, 255, 255]
                };
                assert_eq!(px, expected, "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn test_execute_clamps_scissor_to_surface() {
        let _device_lock = crate::device_test::lock();
        // Regression: a scissor reaching past the surface (a rounded-out
        // fractional clip such as (0.5, 0)-(4.5, 4) on a 4x4 target, or one
        // just over the edge from float error) made `execute` fail and draw
        // nothing. Like Skia, the scissor is intersected with the target.
        let Some(ctx) = test_context() else { return };
        let surface = surface(&ctx, 4, 4, TextureFormat::Rgba8Unorm);
        let executor = WgpuExecutor::new(&ctx);
        setup_solid_quad(&ctx, &executor, [0.0, 1.0, 0.0, 1.0]);
        let draw_with = |scissor: crate::command::ScissorRect| {
            let mut commands = CommandBuffer::new();
            commands.clear(Color::from_argb(255, 0, 0, 255));
            commands.set_pipeline(1);
            commands.set_bind_group(0, 20, &[]);
            commands.set_vertex_buffer(0, 10, 0, None);
            commands.set_index_buffer(11, CrateIndexFormat::Uint32, 0, None);
            commands.set_scissor(scissor);
            commands.draw_indexed(6, 1);
            executor.execute(&surface, &commands).unwrap();
            read_rgba(&surface)
        };
        let check = |pixels: &[u8], inside: &dyn Fn(usize, usize) -> bool, name: &str| {
            for y in 0..4usize {
                for x in 0..4usize {
                    let px = &pixels[(y * 4 + x) * 4..][..4];
                    let expected: [u8; 4] = if inside(x, y) {
                        [0, 255, 0, 255]
                    } else {
                        [0, 0, 255, 255]
                    };
                    assert_eq!(px, expected, "{name}: pixel ({x},{y})");
                }
            }
        };

        let fractional =
            crate::command::ScissorRect::from_rect(&skia_rs_core::Rect::new(0.5, 0.0, 4.5, 4.0));
        assert_eq!(fractional.width, 5);
        check(&draw_with(fractional), &|_, _| true, "fractional");
        let past_edge = crate::command::ScissorRect::new(2, 2, 10, 10);
        check(&draw_with(past_edge), &|x, y| x >= 2 && y >= 2, "past edge");
        let off_surface = crate::command::ScissorRect::new(8, 0, 2, 2);
        check(&draw_with(off_surface), &|_, _| false, "off surface");
    }

    #[test]
    fn test_execute_reports_errors_instead_of_panicking() {
        let _device_lock = crate::device_test::lock();
        let Some(ctx) = test_context() else { return };
        let surface = surface(&ctx, 4, 4, TextureFormat::Rgba8Unorm);
        let executor = WgpuExecutor::new(&ctx);
        setup_solid_quad(&ctx, &executor, [1.0, 1.0, 1.0, 1.0]);

        // Paint a known background first; a rejected buffer must leave it.
        let mut background = CommandBuffer::new();
        background.clear(Color::from_argb(255, 10, 20, 30));
        executor.execute(&surface, &background).unwrap();

        let expect_err = |name: &str, build: &dyn Fn(&mut CommandBuffer)| {
            let mut commands = CommandBuffer::new();
            commands.clear(Color::from_argb(255, 255, 255, 255));
            build(&mut commands);
            match executor.execute(&surface, &commands) {
                Err(GpuError::OperationFailed(_)) => {}
                other => panic!("{name}: expected OperationFailed, got {other:?}"),
            }
            let pixels = read_rgba(&surface);
            assert!(
                pixels.chunks(4).all(|px| px == [10, 20, 30, 255]),
                "{name}: a rejected command buffer must not be submitted"
            );
        };

        expect_err("unknown pipeline", &|c| c.set_pipeline(999));
        expect_err("unknown vertex buffer", &|c| {
            c.set_vertex_buffer(0, 999, 0, None);
        });
        expect_err("unknown index buffer", &|c| {
            c.set_index_buffer(999, CrateIndexFormat::Uint32, 0, None);
        });
        expect_err("unknown bind group", &|c| c.set_bind_group(0, 999, &[]));
        expect_err("vertex slice past the buffer", &|c| {
            c.set_vertex_buffer(0, 10, 0, Some(1 << 20));
        });
        expect_err("vertex slice offset overflow", &|c| {
            c.set_vertex_buffer(0, 10, u64::MAX, Some(16));
        });
        expect_err("draw range overflow", &|c| {
            c.set_pipeline(1);
            c.draw_with_offsets(3, 1, u32::MAX, 0);
        });
        expect_err("scissor overflow", &|c| {
            c.set_scissor(crate::command::ScissorRect::new(u32::MAX, 0, 2, 2));
        });
        expect_err("texture copy", &|c| {
            c.record(DrawCommand::CopyTextureToTexture {
                src_texture: 1,
                src_origin: [0; 3],
                dst_texture: 2,
                dst_origin: [0; 3],
                size: [1, 1, 1],
            });
        });
        expect_err("unknown copy buffer", &|c| {
            c.copy_buffer_to_buffer(10, 0, 999, 0, 4);
        });
        // Caught by wgpu validation inside the error scope, not by us.
        expect_err("draw without a pipeline", &|c| c.draw(3, 1));
        expect_err("draw without bind group", &|c| {
            c.set_pipeline(1);
            c.set_vertex_buffer(0, 10, 0, None);
            c.draw(3, 1);
        });

        // Compute-pass state is skipped, not replayed and not an error.
        let mut compute = CommandBuffer::new();
        compute.record(DrawCommand::SetComputePipeline { pipeline_id: 999 });
        compute.dispatch_compute(1, 1, 1);
        let stats = executor.execute(&surface, &compute).unwrap();
        assert_eq!(stats.unsupported_compute_dispatches, 1);
        assert_eq!(stats.pipeline_switches, 0);

        // The executor is still usable after all those failures.
        executor.execute(&surface, &solid_quad_commands()).unwrap();
        assert!(read_rgba(&surface).chunks(4).all(|px| px == [255; 4]));
    }

    #[test]
    fn test_register_pipeline_reports_shader_errors() {
        use crate::pipeline::ColorTargetState;
        use crate::shader::builtin;
        let _device_lock = crate::device_test::lock();
        let Some(ctx) = test_context() else { return };
        let executor = WgpuExecutor::new(&ctx);
        let target = || ColorTargetState::new(TextureFormat::Rgba8Unorm);

        let broken = RenderPipelineDescriptor::new("this is not wgsl", builtin::SOLID_COLOR_FS)
            .with_color_target(target());
        match executor.register_pipeline(1, &broken) {
            Err(GpuError::OperationFailed(msg)) => assert!(msg.contains("vertex shader")),
            other => panic!("expected OperationFailed, got {other:?}"),
        }

        // Valid WGSL, wrong entry point: only wgpu can tell.
        let mut wrong_entry = RenderPipelineDescriptor::new(builtin::BLIT_VS, builtin::BLIT_FS)
            .with_color_target(target());
        wrong_entry.vertex_entry = "does_not_exist".into();
        assert!(matches!(
            executor.register_pipeline(2, &wrong_entry),
            Err(GpuError::OperationFailed(_))
        ));

        let bad_depth = RenderPipelineDescriptor::new(builtin::BLIT_VS, builtin::BLIT_FS)
            .with_color_target(target())
            .with_depth_stencil(crate::pipeline::DepthStencilState {
                format: TextureFormat::Rgba8Unorm,
                ..Default::default()
            });
        assert!(executor.register_pipeline(3, &bad_depth).is_err());

        assert_eq!(executor.registered_pipeline_count(), 0);
        let good = RenderPipelineDescriptor::new(builtin::BLIT_VS, builtin::BLIT_FS)
            .with_color_target(target());
        executor.register_pipeline(4, &good).unwrap();
        assert_eq!(executor.registered_pipeline_count(), 1);
        assert!(executor.pipeline(4).is_some() && executor.pipeline(1).is_none());
    }

    #[test]
    fn test_image_backend_round_trip_and_validation() {
        use skia_rs_core::{AlphaType, ColorType};
        let _device_lock = crate::device_test::lock();
        let Some(ctx) = test_context() else { return };
        let backend = WgpuGpuImageBackend::new(&ctx);
        let info = CodecImageInfo::new(2, 2, ColorType::Rgba8888, AlphaType::Premul);
        let format = CodecGpuTextureFormat::Rgba8Unorm;

        // Rows 12 bytes apart: 8 bytes of pixels + 4 of padding.
        let pixels: Vec<u8> = (0u8..20).collect();
        let handle = backend.upload(&info, format, &pixels, 12).unwrap();
        assert_eq!(backend.live_texture_count(), 1);

        let mut out = vec![0xEEu8; 16];
        backend
            .read_back(&handle, &info, format, &mut out, 8)
            .unwrap();
        assert_eq!(&out[0..8], &pixels[0..8]);
        assert_eq!(&out[8..16], &pixels[12..20]);

        // Each of these used to panic in wgpu or silently corrupt `dst`.
        assert!(matches!(
            backend.upload(&info, format, &pixels[..19], 12),
            Err(GpuImageError::UploadFailed(_))
        ));
        assert!(
            backend.upload(&info, format, &pixels, 7).is_err(),
            "stride < row"
        );
        let mut short = vec![0u8; 15];
        assert!(matches!(
            backend.read_back(&handle, &info, format, &mut short, 8),
            Err(GpuImageError::ReadBackFailed(_))
        ));
        let mut out = vec![0u8; 64];
        assert!(
            backend
                .read_back(&handle, &info, format, &mut out, 4)
                .is_err()
        );
        let wrong = CodecImageInfo::new(4, 4, ColorType::Rgba8888, AlphaType::Premul);
        assert!(
            backend
                .read_back(&handle, &wrong, format, &mut out, 16)
                .is_err()
        );
        assert!(
            backend
                .read_back(
                    &handle,
                    &info,
                    CodecGpuTextureFormat::Bgra8Unorm,
                    &mut out,
                    8
                )
                .is_err()
        );
        assert_eq!(
            backend.live_texture_count(),
            1,
            "failed uploads leave no texture"
        );

        backend.release(&handle);
        assert_eq!(backend.live_texture_count(), 0);
        assert!(
            backend
                .read_back(&handle, &info, format, &mut out, 8)
                .is_err()
        );
    }

    #[test]
    fn readback_row_bytes_rejects_destinations_that_cannot_hold_every_row() {
        // 4x3 RGBA: rows of 16 bytes.
        assert_eq!(readback_row_bytes(4, 3, 4, 48, 16), Some(16));
        // Padded stride: the last row only needs 16 bytes past 2 * 20.
        assert_eq!(readback_row_bytes(4, 3, 4, 56, 20), Some(16));
        // One row short / one byte short.
        assert_eq!(readback_row_bytes(4, 3, 4, 32, 16), None);
        assert_eq!(readback_row_bytes(4, 3, 4, 47, 16), None);
        // Stride smaller than a row would overlap rows.
        assert_eq!(readback_row_bytes(4, 3, 4, 1000, 8), None);
        // Overflow is rejected, not wrapped.
        assert_eq!(readback_row_bytes(usize::MAX, 2, 4, usize::MAX, 4), None);
        // Empty images need no space.
        assert_eq!(readback_row_bytes(4, 0, 4, 0, 16), Some(16));
    }

    #[test]
    fn test_format_conversion() {
        use crate::TextureFormat;
        assert_eq!(TextureFormat::Rgba8Unorm.bytes_per_pixel(), 4);
    }

    #[test]
    fn test_convert_vertex_format() {
        assert!(matches!(
            convert_vertex_format(CrateVertexFormat::Float32x2),
            wgpu::VertexFormat::Float32x2
        ));
        assert!(matches!(
            convert_vertex_format(CrateVertexFormat::Unorm8x4),
            wgpu::VertexFormat::Unorm8x4
        ));
    }

    #[test]
    fn test_convert_topology() {
        assert!(matches!(
            convert_topology(CratePrimitiveTopology::TriangleList),
            wgpu::PrimitiveTopology::TriangleList
        ));
        assert!(matches!(
            convert_topology(CratePrimitiveTopology::LineStrip),
            wgpu::PrimitiveTopology::LineStrip
        ));
    }

    #[test]
    fn test_convert_blend_factor_roundtrip() {
        // Every factor converts to *some* wgpu factor. We assert a known
        // mapping for the ones we care about most.
        assert!(matches!(
            convert_blend_factor(CrateBlendFactor::SrcAlpha),
            wgpu::BlendFactor::SrcAlpha
        ));
        assert!(matches!(
            convert_blend_factor(CrateBlendFactor::OneMinusSrcAlpha),
            wgpu::BlendFactor::OneMinusSrcAlpha
        ));
    }

    #[test]
    fn test_pipeline_cache_empty() {
        let cache = WgpuPipelineCache::new();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_convert_texture_format_covers_all() {
        // Every crate texture format should translate to wgpu; this guards
        // against silent breakage when formats are added.
        use crate::TextureFormat as TF;
        for f in [
            TF::Rgba8Unorm,
            TF::Rgba8UnormSrgb,
            TF::Bgra8Unorm,
            TF::Bgra8UnormSrgb,
            TF::R8Unorm,
            TF::Rg8Unorm,
            TF::Rgba16Float,
            TF::Rgba32Float,
            TF::Depth24Stencil8,
            TF::Depth32Float,
        ] {
            assert!(convert_texture_format(f).is_some(), "format {f:?} unmapped");
        }
    }

    #[test]
    fn test_convert_write_mask_all() {
        let mask = convert_write_mask(ColorWriteMask::ALL);
        assert_eq!(mask, wgpu::ColorWrites::ALL);

        let red_only = convert_write_mask(ColorWriteMask::RED);
        assert_eq!(red_only, wgpu::ColorWrites::RED);
    }

    #[test]
    fn test_command_buffer_drive_pipeline_cache() {
        // Unit-level regression test for the C-1 fix: the same
        // `PipelineKey` derived from a descriptor round-trips through the
        // cache lookup, so two distinct descriptors with identical content
        // hit the same slot.
        //
        // We can't compile real wgpu pipelines without a device, but we
        // can drive `PipelineKey::from_descriptor`, which is the key type
        // used by `WgpuPipelineCache::get_or_create`. A regression in the
        // descriptor → key function (e.g. new field not hashed) would
        // silently cause pipeline cache thrash; this test catches that.
        use crate::pipeline::{ColorTargetState, RenderPipelineDescriptor};

        let desc_a = RenderPipelineDescriptor::new(
            "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); }",
            "@fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0); }",
        )
        .with_color_target(ColorTargetState::new(TextureFormat::Rgba8Unorm));

        let desc_b = RenderPipelineDescriptor::new(
            "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); }",
            "@fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0); }",
        )
        .with_color_target(ColorTargetState::new(TextureFormat::Rgba8Unorm));

        let key_a = PipelineKey::from_descriptor(&desc_a);
        let key_b = PipelineKey::from_descriptor(&desc_b);
        assert_eq!(
            key_a, key_b,
            "identical descriptors must produce identical keys"
        );

        // Differing sample counts produce distinct keys (cache miss).
        let desc_c = RenderPipelineDescriptor::new(
            "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4(0.0); }",
            "@fragment fn fs() -> @location(0) vec4<f32> { return vec4(1.0); }",
        )
        .with_color_target(ColorTargetState::new(TextureFormat::Rgba8Unorm))
        .with_multisample(crate::pipeline::MultisampleState {
            count: 4,
            mask: !0,
            alpha_to_coverage_enabled: false,
        });
        let key_c = PipelineKey::from_descriptor(&desc_c);
        assert_ne!(key_a, key_c);
    }

    #[test]
    fn test_build_all_builtin_pipelines_headless() {
        // Regression for the bind-group-layout fix: with the previous empty
        // pipeline layout, every builtin whose shader declared a @group(0)
        // binding failed pipeline creation. Auto-layout must let all of them
        // compile. Requires a GPU adapter; skips gracefully without one.
        use crate::pipeline::{
            BlendState, ColorTargetState, RenderPipelineDescriptor, VertexAttribute,
            VertexBufferLayout, VertexFormat, VertexStepMode,
        };
        use crate::shader::builtin;
        let _device_lock = crate::device_test::lock();

        let Some(ctx) = test_context() else { return };

        let layout = VertexBufferLayout {
            stride: 16,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32x2,
                },
                VertexAttribute {
                    location: 1,
                    offset: 8,
                    format: VertexFormat::Float32x2,
                },
            ],
        };

        let builtins: &[(&str, &str, &str)] = &[
            ("solid", builtin::SOLID_COLOR_VS, builtin::SOLID_COLOR_FS),
            (
                "linear_gradient",
                builtin::GRADIENT_VS,
                builtin::LINEAR_GRADIENT_FS,
            ),
            (
                "radial_gradient",
                builtin::GRADIENT_VS,
                builtin::RADIAL_GRADIENT_FS,
            ),
            (
                "sweep_gradient",
                builtin::GRADIENT_VS,
                builtin::SWEEP_GRADIENT_FS,
            ),
            ("textured", builtin::TEXTURED_VS, builtin::TEXTURED_FS),
            ("path_cover", builtin::PATH_FILL_VS, builtin::PATH_COVER_FS),
        ];

        for (name, vs, fs) in builtins {
            let desc = RenderPipelineDescriptor::new(vs, fs)
                .with_vertex_buffer(layout.clone())
                .with_color_target(
                    ColorTargetState::new(TextureFormat::Rgba8Unorm)
                        .with_blend(BlendState::PREMULTIPLIED_ALPHA),
                );
            let result = build_wgpu_pipeline(&ctx.device, &desc);
            assert!(
                result.is_ok(),
                "builtin pipeline {name} failed to build: {:?}",
                result.err()
            );
        }
    }

    #[test]
    fn test_clear_color_srgb_linearized() {
        // Regression: sRGB targets need the clear color linearized; non-sRGB
        // targets pass through unchanged.
        let c = clear_color_for_format(0.5, 0.5, 0.5, 1.0, TextureFormat::Rgba8Unorm);
        assert!((c.r - 0.5).abs() < 1e-9, "non-sRGB passes through");

        let cs = clear_color_for_format(0.5, 0.5, 0.5, 1.0, TextureFormat::Rgba8UnormSrgb);
        let expected = f64::from(crate::gradient::srgb_to_linear(0.5));
        assert!(
            (cs.r - expected).abs() < 1e-6,
            "sRGB target linearizes clear"
        );
        assert!(cs.r < 0.5, "linearized mid-gray is darker than sRGB 0.5");
        assert_eq!(cs.a, 1.0, "alpha stays linear");
    }

    #[test]
    fn test_new_with_backends_accepts_individual_backends() {
        let _device_lock = crate::device_test::lock();
        // Compile-time assertion that the backend-specific adapters can be
        // constructed from the right Backends mask. We don't actually
        // request an adapter (that requires a GPU), but we exercise the
        // type signature and the InstanceDescriptor translation.
        //
        // A regression where `new_with_backends` silently drops the mask
        // or uses `Backends::all()` internally would not be caught by
        // type-check alone but would show up here once we try to run on
        // a GPU-less host — `new_with_backends(Backends::empty())` must
        // fail with DeviceCreation, not succeed by falling back to all
        // backends.
        let result = WgpuContext::new_with_backends_blocking(wgpu::Backends::empty());
        assert!(
            result.is_err(),
            "empty backend mask must not fall back to Backends::all()"
        );
    }

    /// The image shader behind any `LocalMatrixShader` wrappers.
    fn find_image_shader(
        shader: &dyn skia_rs_paint::shader::Shader,
    ) -> Option<&skia_rs_paint::shader::ImageShader> {
        let any = shader.as_any()?;
        if let Some(wrapper) = any.downcast_ref::<skia_rs_paint::shader::LocalMatrixShader>() {
            return find_image_shader(wrapper.inner().as_ref());
        }
        any.downcast_ref()
    }

    /// Draw `paint` over a transparent `size` x `size` target through its
    /// `paint_bridge` plan (a quad in pixel coordinates) and read it back.
    fn render_paint_plan(ctx: &WgpuContext, paint: &skia_rs_paint::Paint, size: u32) -> Vec<u8> {
        render_paint_plan_to(ctx, paint, size, TextureFormat::Rgba8Unorm)
    }

    /// [`render_paint_plan`] for a chosen target format.
    #[allow(
        clippy::too_many_lines,
        reason = "one linear pipeline / buffers / bind group / draw / read-back sequence"
    )]
    fn render_paint_plan_to(
        ctx: &WgpuContext,
        paint: &skia_rs_paint::Paint,
        size: u32,
        format: TextureFormat,
    ) -> Vec<u8> {
        use crate::paint_bridge::{build_pipeline_descriptor_with_target, paint_to_pipeline};
        use wgpu::util::DeviceExt;

        let plan = paint_to_pipeline(paint);
        let target = surface(ctx, size, size, format);
        let executor = WgpuExecutor::new(ctx);
        executor
            .register_pipeline(
                1,
                &build_pipeline_descriptor_with_target(&plan.selection, format),
            )
            .expect("plan pipeline");

        #[allow(clippy::cast_precision_loss, reason = "tiny test surface size")]
        let extent = size as f32;
        let mesh =
            crate::tessellation::tessellate_rect(skia_rs_core::Rect::new(0.0, 0.0, extent, extent));
        let vertex_bytes: Vec<u8> = mesh
            .vertices
            .iter()
            .flat_map(|v| v.position.iter().chain(v.uv.iter()))
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let index_bytes: Vec<u8> = mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        executor
            .upload_buffer(10, &vertex_bytes, wgpu::BufferUsages::VERTEX)
            .unwrap();
        executor
            .upload_buffer(11, &index_bytes, wgpu::BufferUsages::INDEX)
            .unwrap();

        // Pixel coordinates (y down) to clip space, column-major.
        let transform: [f32; 16] = [
            2.0 / extent,
            0.0,
            0.0,
            0.0,
            0.0,
            -2.0 / extent,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            -1.0,
            1.0,
            0.0,
            1.0,
        ];
        let transform_bytes: Vec<u8> = transform.iter().flat_map(|f| f.to_le_bytes()).collect();
        let make_uniform = |contents: &[u8]| {
            ctx.device()
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::UNIFORM,
                })
        };
        let transform_buffer = make_uniform(&transform_bytes);
        let paint_buffer = make_uniform(&plan.uniforms.bytes);
        let pipeline = executor.pipeline(1).expect("registered pipeline");
        let layout = pipeline.get_bind_group_layout(0);
        let transform_entry = wgpu::BindGroupEntry {
            binding: 0,
            resource: transform_buffer.as_entire_binding(),
        };
        let bind_group = if plan.selection.shader == crate::paint_bridge::BuiltinShader::Image {
            // An image paint: the image as a texture at binding 1, the
            // sampler the bridge asks for at 2, the uniform block at 3.
            let image = paint
                .shader()
                .and_then(|shader| find_image_shader(shader.as_ref()))
                .expect("an image plan has an image shader");
            let info = image.image_info().expect("test images carry pixels");
            let texture = ctx.device().create_texture_with_data(
                ctx.queue(),
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: u32::try_from(info.width()).unwrap(),
                        height: u32::try_from(info.height()).unwrap(),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                image.pixels().expect("test images carry pixels"),
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let state = crate::paint_bridge::image_sampler_state(paint)
                .expect("an image plan has a sampler state");
            let sampler = ctx
                .device()
                .create_sampler(&image_sampler_descriptor(&state));
            ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    transform_entry,
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: paint_buffer.as_entire_binding(),
                    },
                ],
            })
        } else {
            ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    transform_entry,
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: paint_buffer.as_entire_binding(),
                    },
                ],
            })
        };
        executor.register_bind_group(20, bind_group);

        let mut commands = CommandBuffer::new();
        commands.clear(Color::from_argb(0, 0, 0, 0));
        commands.set_pipeline(1);
        commands.set_bind_group(0, 20, &[]);
        commands.set_vertex_buffer(0, 10, 0, None);
        commands.set_index_buffer(11, CrateIndexFormat::Uint32, 0, None);
        commands.draw_indexed(6, 1);
        executor.execute(&target, &commands).expect("draw the plan");
        read_rgba(&target)
    }

    /// Draw `shader` (with paint alpha `alpha`) through its paint-bridge
    /// plan on the device and compare every pixel that is not on a
    /// discontinuity with the CPU shader in `skia_rs_paint`.
    fn assert_renders_like_cpu_shader(
        ctx: &WgpuContext,
        name: &str,
        shader: &Arc<dyn skia_rs_paint::shader::Shader>,
        alpha: f32,
    ) {
        let size = 32u32;
        let mut paint = skia_rs_paint::Paint::new();
        paint.set_shader(Some(shader.clone()));
        paint.set_alpha(alpha);
        assert_ne!(
            crate::paint_bridge::paint_to_pipeline(&paint)
                .selection
                .shader,
            crate::paint_bridge::BuiltinShader::Unsupported,
            "{name}"
        );
        let pixels = render_paint_plan(ctx, &paint, size);

        // CPU reference (premultiplied) at a pixel centre, with the
        // paint alpha applied.
        let reference = |x: f32, y: f32| {
            let c = skia_rs_paint::shader::sample_with_local_matrix(shader.as_ref(), x, y);
            [c.r * alpha, c.g * alpha, c.b * alpha, c.a * alpha]
        };
        let (mut compared, mut worst) = (0u32, 0.0f32);
        for py in 0..size {
            for px in 0..size {
                #[allow(clippy::cast_precision_loss, reason = "pixel index below 32")]
                let (x, y) = (px as f32 + 0.5, py as f32 + 0.5);
                let expected = reference(x, y);
                // Skip pixels on a discontinuity (a tile seam, a decal
                // edge, a hard stop, the sweep centre), where a
                // rounding difference legitimately picks either side.
                let smooth = [(-0.2, 0.0), (0.2, 0.0), (0.0, -0.2), (0.0, 0.2)]
                    .iter()
                    .all(|(dx, dy)| {
                        let near = reference(x + dx, y + dy);
                        near.iter().zip(expected).all(|(a, b)| (a - b).abs() < 0.08)
                    });
                if !smooth {
                    continue;
                }
                compared += 1;
                let at = ((py * size + px) * 4) as usize;
                for (channel, want) in expected.iter().enumerate() {
                    let got = f32::from(pixels[at + channel]) / 255.0;
                    let error = (got - want.clamp(0.0, 1.0)).abs();
                    worst = worst.max(error);
                    assert!(
                        error <= 0.02,
                        "{name}: pixel ({px}, {py}) channel {channel}: got {got}, CPU shader {want}"
                    );
                }
            }
        }
        assert!(
            compared > size * size / 3,
            "{name}: only {compared} comparable pixels (worst error {worst})"
        );
    }

    #[test]
    fn test_degenerate_radial_gradients_render_like_the_cpu_shader() {
        // A radius at or below Skia's degenerate threshold is one colour
        // everywhere: the last stop (Clamp), the gradient's average
        // (Repeat / Mirror) or nothing (Decal). The device used to draw the
        // last stop for every tile mode, Decal included.
        use skia_rs_core::{Color4f, Point};
        use skia_rs_paint::shader::{RadialGradient, Shader, TileMode};
        let _device_lock = crate::device_test::lock();

        let Some(ctx) = test_context() else { return };
        let colors = || {
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 1.0, 0.0, 0.5),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ]
        };
        for radius in [0.0f32, 1e-5, 3e-5, -1.0] {
            for tile in [
                TileMode::Clamp,
                TileMode::Repeat,
                TileMode::Mirror,
                TileMode::Decal,
            ] {
                for positions in [None, Some(vec![0.0, 0.25, 1.0])] {
                    let name = format!("radius {radius} {tile:?} positions {positions:?}");
                    let shader: Arc<dyn Shader> = Arc::new(RadialGradient::new(
                        Point::new(16.0, 16.0),
                        radius,
                        colors(),
                        positions,
                        tile,
                    ));
                    assert_renders_like_cpu_shader(&ctx, &name, &shader, 0.75);
                }
            }
        }
        // Decal really is empty (the comparison above would also pass if
        // both sides agreed on something else).
        let decal: Arc<dyn Shader> = Arc::new(RadialGradient::new(
            Point::new(16.0, 16.0),
            0.0,
            colors(),
            None,
            TileMode::Decal,
        ));
        let mut paint = skia_rs_paint::Paint::new();
        paint.set_shader(Some(decal));
        let pixels = render_paint_plan(&ctx, &paint, 8);
        assert!(pixels.iter().all(|&b| b == 0), "{pixels:?}");
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table of gradient cases checked by one comparison loop"
    )]
    fn test_gradient_plans_render_like_the_cpu_shaders() {
        // Render-and-read-back of the paint bridge's gradient plans against
        // the CPU shaders in `skia_rs_paint`, pixel by pixel. Covers what
        // the bridge used to drop: local matrices, tile modes, more than two
        // stops, explicit positions, premultiplied interpolation, and sweep
        // gradients (which were drawn with the linear shader).
        use skia_rs_core::{Color4f, Matrix, Point};
        use skia_rs_paint::shader::{
            GradientFlags, LinearGradient, RadialGradient, Shader, SweepGradient, TileMode,
        };
        let _device_lock = crate::device_test::lock();

        let Some(ctx) = test_context() else { return };
        let rgb = || {
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 1.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ]
        };
        let translucent = || {
            vec![
                Color4f::new(1.0, 0.0, 0.0, 0.2),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ]
        };
        let rotate_scale = || {
            Matrix::translate(14.0, 9.0)
                .concat(&Matrix::rotate(0.6).concat(&Matrix::scale(1.5, 0.5)))
        };
        let tiles = [
            TileMode::Clamp,
            TileMode::Repeat,
            TileMode::Mirror,
            TileMode::Decal,
        ];

        let mut cases: Vec<(String, Arc<dyn Shader>, f32)> = Vec::new();
        for tile in tiles {
            let linear = |positions: Option<Vec<f32>>| {
                LinearGradient::new(
                    Point::new(6.0, 4.0),
                    Point::new(20.0, 12.0),
                    rgb(),
                    positions,
                    tile,
                )
            };
            cases.push((format!("linear {tile:?}"), Arc::new(linear(None)), 1.0));
            cases.push((
                format!("linear {tile:?} positions"),
                Arc::new(linear(Some(vec![0.1, 0.3, 0.8]))),
                1.0,
            ));
            cases.push((
                format!("linear {tile:?} local scale"),
                Arc::new(linear(None).with_local_matrix(Matrix::scale(0.5, 2.0))),
                1.0,
            ));
            cases.push((
                format!("linear {tile:?} local rotate+scale, alpha 0.5"),
                Arc::new(linear(None).with_local_matrix(rotate_scale())),
                0.5,
            ));
            let radial = || RadialGradient::new(Point::new(12.0, 14.0), 9.0, rgb(), None, tile);
            cases.push((format!("radial {tile:?}"), Arc::new(radial()), 1.0));
            cases.push((
                format!("radial {tile:?} local rotate+scale"),
                Arc::new(radial().with_local_matrix(rotate_scale())),
                1.0,
            ));
            let sweep = || {
                SweepGradient::new(
                    Point::new(15.0, 17.0),
                    40.0,
                    250.0,
                    rgb(),
                    Some(vec![0.0, 0.25, 1.0]),
                    tile,
                )
            };
            cases.push((format!("sweep {tile:?}"), Arc::new(sweep()), 1.0));
            cases.push((
                format!("sweep {tile:?} local rotate+scale"),
                Arc::new(sweep().with_local_matrix(rotate_scale())),
                1.0,
            ));
        }
        cases.push((
            "sweep full circle".into(),
            Arc::new(SweepGradient::new_full(Point::new(16.0, 16.0), rgb(), None)),
            1.0,
        ));
        for premul in [false, true] {
            let flags = if premul {
                GradientFlags::INTERPOLATE_PREMUL
            } else {
                GradientFlags::empty()
            };
            cases.push((
                format!("linear translucent premul={premul}"),
                Arc::new(
                    LinearGradient::new(
                        Point::new(2.0, 0.0),
                        Point::new(30.0, 0.0),
                        translucent(),
                        None,
                        TileMode::Clamp,
                    )
                    .with_flags(flags),
                ),
                1.0,
            ));
            cases.push((
                format!("radial translucent premul={premul}"),
                Arc::new(
                    RadialGradient::new(
                        Point::new(16.0, 16.0),
                        20.0,
                        translucent(),
                        None,
                        TileMode::Clamp,
                    )
                    .with_flags(flags),
                ),
                0.75,
            ));
        }
        // Eight stops: the most the shader evaluates.
        let eight: Vec<Color4f> = (0..8u8)
            .map(|i| {
                Color4f::new(
                    f32::from(i % 2),
                    f32::from(i / 2 % 2),
                    f32::from(i / 4 % 2),
                    1.0,
                )
            })
            .collect();
        cases.push((
            "linear eight stops".into(),
            Arc::new(LinearGradient::new(
                Point::new(0.0, 0.0),
                Point::new(32.0, 0.0),
                eight,
                None,
                TileMode::Clamp,
            )),
            1.0,
        ));

        for (name, shader, alpha) in cases {
            assert_renders_like_cpu_shader(&ctx, &name, &shader, alpha);
        }
    }

    #[test]
    fn test_singular_local_matrix_gradient_draws_nothing() {
        use skia_rs_core::{Color4f, Matrix, Point};
        use skia_rs_paint::shader::{LinearGradient, TileMode};
        let _device_lock = crate::device_test::lock();

        let Some(ctx) = test_context() else { return };
        let gradient = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(8.0, 0.0),
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ],
            None,
            TileMode::Repeat,
        )
        .with_local_matrix(Matrix::scale(0.0, 1.0));
        let mut paint = skia_rs_paint::Paint::new();
        paint.set_shader(Some(Arc::new(gradient)));
        let pixels = render_paint_plan(&ctx, &paint, 8);
        assert!(pixels.iter().all(|&byte| byte == 0), "{:?}", &pixels[..16]);
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table of gradient cases checked by one comparison loop"
    )]
    fn test_hard_stop_and_degenerate_gradient_plans_render_like_the_cpu_shaders() {
        // The CPU shaders follow `SkGradientShader` at hard stops (the
        // later color at the stop), for one color (a solid color, no
        // tiling) and for degenerate geometry (`MakeDegenerateGradient`,
        // `MakeSweep`'s angle rules, conical with the same circle twice).
        // The GPU plans must draw the same.
        use skia_rs_core::{Color4f, Point};
        use skia_rs_paint::shader::{
            LinearGradient, RadialGradient, Shader, SweepGradient, TileMode,
            TwoPointConicalGradient,
        };
        let _device_lock = crate::device_test::lock();

        let Some(ctx) = test_context() else { return };
        let rgb = || {
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 1.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ]
        };
        let tiles = [
            TileMode::Clamp,
            TileMode::Repeat,
            TileMode::Mirror,
            TileMode::Decal,
        ];
        let mut cases: Vec<(String, Arc<dyn Shader>, f32)> = Vec::new();
        let linear = |start: (f32, f32), end: (f32, f32), colors, positions, tile| {
            LinearGradient::new(
                Point::new(start.0, start.1),
                Point::new(end.0, end.1),
                colors,
                positions,
                tile,
            )
        };

        // Hard stops: at 0 (left of the start is the second color), at 1
        // (past the end is the last color) and in the middle.
        for (name, positions) in [
            ("hard stop at 0", vec![0.0, 0.0, 1.0]),
            ("hard stop at 1", vec![0.0, 1.0, 1.0]),
            ("hard stop in the middle", vec![0.0, 0.5, 0.5]),
        ] {
            for tile in [TileMode::Clamp, TileMode::Decal] {
                cases.push((
                    format!("linear {name} {tile:?}"),
                    Arc::new(linear(
                        (8.0, 0.0),
                        (24.0, 0.0),
                        rgb(),
                        Some(positions.clone()),
                        tile,
                    )),
                    1.0,
                ));
            }
        }
        cases.push((
            "radial hard stop at 0".into(),
            Arc::new(RadialGradient::new(
                Point::new(16.0, 16.0),
                10.0,
                rgb(),
                Some(vec![0.0, 0.0, 1.0]),
                TileMode::Clamp,
            )),
            1.0,
        ));

        // Degenerate linear: the same point, within 1/32768, NaN.
        for tile in tiles {
            cases.push((
                format!("linear degenerate {tile:?}"),
                Arc::new(linear((16.0, 16.0), (16.0, 16.0), rgb(), None, tile)),
                1.0,
            ));
        }
        cases.push((
            "linear nearly degenerate".into(),
            Arc::new(linear(
                (16.0, 16.0),
                (16.0 + 1.0 / 65536.0, 16.0),
                rgb(),
                None,
                TileMode::Clamp,
            )),
            1.0,
        ));
        cases.push((
            "linear NaN end".into(),
            Arc::new(linear(
                (16.0, 16.0),
                (f32::NAN, 16.0),
                rgb(),
                None,
                TileMode::Repeat,
            )),
            1.0,
        ));

        // One color: a solid color whatever the tiling or geometry.
        let half_red = || vec![Color4f::new(1.0, 0.0, 0.0, 0.5)];
        cases.push((
            "linear one color Decal".into(),
            Arc::new(linear(
                (8.0, 8.0),
                (12.0, 8.0),
                half_red(),
                None,
                TileMode::Decal,
            )),
            1.0,
        ));
        cases.push((
            "radial one color Decal".into(),
            Arc::new(RadialGradient::new(
                Point::new(4.0, 4.0),
                3.0,
                half_red(),
                None,
                TileMode::Decal,
            )),
            0.5,
        ));
        cases.push((
            "sweep one color reversed".into(),
            Arc::new(SweepGradient::new(
                Point::new(16.0, 16.0),
                200.0,
                100.0,
                half_red(),
                None,
                TileMode::Clamp,
            )),
            1.0,
        ));
        cases.push((
            "conical one color".into(),
            Arc::new(TwoPointConicalGradient::new(
                Point::new(4.0, 4.0),
                1.0,
                Point::new(6.0, 4.0),
                2.0,
                half_red(),
                None,
                TileMode::Decal,
            )),
            1.0,
        ));

        // Sweep: equal angles (Clamp with a positive angle: the first color
        // up to it, the last past it; otherwise one color), within
        // 1/32768, reversed and non-finite angles (nothing).
        let sweep = |start: f32, end: f32, tile| {
            SweepGradient::new(Point::new(16.0, 16.0), start, end, rgb(), None, tile)
        };
        for tile in tiles {
            cases.push((
                format!("sweep equal angles {tile:?}"),
                Arc::new(sweep(90.0, 90.0, tile)),
                1.0,
            ));
        }
        cases.push((
            "sweep zero angles".into(),
            Arc::new(sweep(0.0, 0.0, TileMode::Clamp)),
            1.0,
        ));
        cases.push((
            "sweep nearly equal angles".into(),
            Arc::new(sweep(135.0, 135.0 + 1.0 / 65536.0, TileMode::Clamp)),
            1.0,
        ));
        cases.push((
            "sweep reversed".into(),
            Arc::new(sweep(200.0, 100.0, TileMode::Repeat)),
            1.0,
        ));
        cases.push((
            "sweep NaN".into(),
            Arc::new(sweep(f32::NAN, 100.0, TileMode::Clamp)),
            1.0,
        ));
        cases.push((
            "sweep infinite".into(),
            Arc::new(sweep(0.0, f32::INFINITY, TileMode::Clamp)),
            1.0,
        ));

        // Conical with the same circle twice.
        for tile in tiles {
            for r in [9.0, 0.0] {
                cases.push((
                    format!("conical equal circles r={r} {tile:?}"),
                    Arc::new(TwoPointConicalGradient::new(
                        Point::new(16.0, 16.0),
                        r,
                        Point::new(16.0, 16.0),
                        r,
                        rgb(),
                        None,
                        tile,
                    )),
                    1.0,
                ));
            }
        }

        for (name, shader, alpha) in cases {
            assert_renders_like_cpu_shader(&ctx, &name, &shader, alpha);
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table of gradient cases checked by one comparison helper"
    )]
    fn test_conical_and_wrapped_gradient_plans_render_like_the_cpu_shaders() {
        // Two-point conical gradients (well-behaved, focal, one circle
        // outside the other, shrinking, equal radii, and the linear case of
        // the quadratic) and gradients inside `LocalMatrixShader` wrappers,
        // rendered on the device and compared with the CPU shaders.
        use skia_rs_core::{Color4f, Matrix, Point};
        use skia_rs_paint::shader::{
            GradientFlags, LinearGradient, LocalMatrixShader, RadialGradient, Shader, TileMode,
            TwoPointConicalGradient,
        };
        let _device_lock = crate::device_test::lock();

        let Some(ctx) = test_context() else { return };
        let rgb = || {
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 1.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ]
        };
        let tiles = [
            TileMode::Clamp,
            TileMode::Repeat,
            TileMode::Mirror,
            TileMode::Decal,
        ];
        let mut cases: Vec<(String, Arc<dyn Shader>, f32)> = Vec::new();

        // (name, start centre, start radius, end centre, end radius)
        let cones = [
            (
                "growing, offset centres",
                (12.0, 14.0),
                3.0,
                (18.0, 17.0),
                14.0,
            ),
            (
                "focal (zero start radius)",
                (13.0, 16.0),
                0.0,
                (17.0, 16.0),
                12.0,
            ),
            (
                "focal point on the end circle",
                (6.0, 16.0),
                0.0,
                (16.0, 16.0),
                10.0,
            ),
            ("circles apart (a cone)", (7.0, 9.0), 3.0, (24.0, 22.0), 6.0),
            ("shrinking", (16.0, 16.0), 13.0, (19.0, 14.0), 2.0),
            ("equal radii", (8.0, 16.0), 5.0, (24.0, 16.0), 5.0),
            ("linear case", (10.0, 16.0), 2.0, (20.0, 16.0), 12.0),
            ("concentric", (16.0, 16.0), 4.0, (16.0, 16.0), 15.0),
        ];
        for (name, (x0, y0), r0, (x1, y1), r1) in cones {
            for tile in tiles {
                let conical = || {
                    TwoPointConicalGradient::new(
                        Point::new(x0, y0),
                        r0,
                        Point::new(x1, y1),
                        r1,
                        rgb(),
                        None,
                        tile,
                    )
                };
                cases.push((format!("conical {name} {tile:?}"), Arc::new(conical()), 1.0));
            }
            let positioned = TwoPointConicalGradient::new(
                Point::new(x0, y0),
                r0,
                Point::new(x1, y1),
                r1,
                vec![
                    Color4f::new(1.0, 0.0, 0.0, 0.3),
                    Color4f::new(0.0, 0.0, 1.0, 1.0),
                    Color4f::new(1.0, 1.0, 0.0, 1.0),
                ],
                Some(vec![0.0, 0.6, 1.0]),
                TileMode::Mirror,
            )
            .with_flags(GradientFlags::INTERPOLATE_PREMUL)
            .with_local_matrix(
                Matrix::translate(3.0, -2.0)
                    .concat(&Matrix::rotate(0.3).concat(&Matrix::scale(1.2, 0.8))),
            );
            cases.push((
                format!("conical {name} premul, positions, local matrix, alpha"),
                Arc::new(positioned),
                0.6,
            ));
        }

        // Local-matrix wrappers: one, nested, and around a gradient that
        // has a local matrix of its own.
        let w1 = || Matrix::translate(9.0, 5.0).concat(&Matrix::rotate(0.5));
        let w2 = || Matrix::scale(1.6, 0.6);
        for tile in tiles {
            let linear = || {
                LinearGradient::new(
                    Point::new(0.0, 0.0),
                    Point::new(9.0, 3.0),
                    rgb(),
                    None,
                    tile,
                )
            };
            let radial = || RadialGradient::new(Point::new(4.0, 3.0), 7.0, rgb(), None, tile);
            cases.push((
                format!("wrapped linear {tile:?}"),
                Arc::new(LocalMatrixShader::new(Arc::new(linear()), w1())),
                1.0,
            ));
            cases.push((
                format!("nested wrappers, linear with own matrix {tile:?}"),
                Arc::new(LocalMatrixShader::new(
                    Arc::new(LocalMatrixShader::new(
                        Arc::new(linear().with_local_matrix(Matrix::translate(-2.0, 4.0))),
                        w2(),
                    )),
                    w1(),
                )),
                1.0,
            ));
            cases.push((
                format!("nested wrappers, radial {tile:?}"),
                Arc::new(LocalMatrixShader::new(
                    Arc::new(LocalMatrixShader::new(Arc::new(radial()), w2())),
                    w1(),
                )),
                0.5,
            ));
        }

        for (name, shader, alpha) in cases {
            assert_renders_like_cpu_shader(&ctx, &name, &shader, alpha);
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table of image-shader cases checked by one comparison helper"
    )]
    fn test_image_shader_plans_render_like_the_cpu_shader() {
        // Image shaders through the paint bridge on the device: every tile
        // mode on each axis (repeat / mirror / clamp through the sampler,
        // decal in the fragment shader), nearest and linear filtering, a
        // local matrix, and a `LocalMatrixShader` wrapper -- against
        // `ImageShader::sample`.
        use skia_rs_core::Matrix;
        use skia_rs_core::pixel::ImageInfo;
        use skia_rs_paint::shader::{
            FilterMode, ImageShader, LocalMatrixShader, MipmapMode, SamplingOptions, Shader,
            TileMode,
        };
        let _device_lock = crate::device_test::lock();

        let Some(ctx) = test_context() else { return };

        // A 4x3 premultiplied RGBA image, every texel different, some
        // translucent.
        let (width, height) = (4u8, 3u8);
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let alpha = if (x + y) % 3 == 0 { 128u8 } else { 255 };
                let scale =
                    |value: u8| u8::try_from(u16::from(value) * u16::from(alpha) / 255).unwrap();
                pixels.extend_from_slice(&[
                    scale(40 + x * 70),
                    scale(30 + y * 100),
                    scale(250 - x * 60),
                    alpha,
                ]);
            }
        }
        let pixels = Arc::new(pixels);
        let info = ImageInfo::new_rgba8888(
            i32::from(width),
            i32::from(height),
            skia_rs_core::AlphaType::Premul,
        )
        .expect("image info");
        let image = |tile_x: TileMode, tile_y: TileMode, filter: FilterMode| {
            ImageShader::with_pixels(
                pixels.clone(),
                info.clone(),
                tile_x,
                tile_y,
                SamplingOptions {
                    filter,
                    mipmap: MipmapMode::None,
                },
            )
        };
        // Four device pixels per texel, the image somewhere in the middle
        // so every tile mode has room to show on all sides.
        let placed = || Matrix::translate(9.0, 11.0).concat(&Matrix::scale(4.0, 4.0));
        let rotated = || {
            Matrix::translate(13.0, 6.0)
                .concat(&Matrix::rotate(0.4).concat(&Matrix::scale(4.0, 5.0)))
        };

        let tiles = [
            TileMode::Clamp,
            TileMode::Repeat,
            TileMode::Mirror,
            TileMode::Decal,
        ];
        let mut cases: Vec<(String, Arc<dyn Shader>, f32)> = Vec::new();
        for filter in [FilterMode::Nearest, FilterMode::Linear] {
            for tile in tiles {
                cases.push((
                    format!("image {tile:?} {filter:?}"),
                    Arc::new(image(tile, tile, filter).with_local_matrix(placed())),
                    1.0,
                ));
                cases.push((
                    format!("image {tile:?} {filter:?} rotated, alpha 0.5"),
                    Arc::new(image(tile, tile, filter).with_local_matrix(rotated())),
                    0.5,
                ));
            }
            // Different modes per axis.
            for (tile_x, tile_y) in [
                (TileMode::Repeat, TileMode::Decal),
                (TileMode::Decal, TileMode::Mirror),
                (TileMode::Mirror, TileMode::Clamp),
                (TileMode::Clamp, TileMode::Repeat),
            ] {
                cases.push((
                    format!("image {tile_x:?} x {tile_y:?} {filter:?}"),
                    Arc::new(image(tile_x, tile_y, filter).with_local_matrix(placed())),
                    1.0,
                ));
            }
            // Through a wrapper, around an image with its own matrix.
            cases.push((
                format!("wrapped image {filter:?}"),
                Arc::new(LocalMatrixShader::new(
                    Arc::new(
                        image(TileMode::Mirror, TileMode::Decal, filter)
                            .with_local_matrix(Matrix::scale(4.0, 4.0)),
                    ),
                    Matrix::translate(7.0, 12.0).concat(&Matrix::rotate(-0.25)),
                )),
                1.0,
            ));
        }
        // No local matrix at all: the image sits at the origin, one device
        // pixel per texel.
        cases.push((
            "image decal, no local matrix".into(),
            Arc::new(image(TileMode::Decal, TileMode::Decal, FilterMode::Nearest)),
            1.0,
        ));
        cases.push((
            "image repeat, no local matrix".into(),
            Arc::new(image(
                TileMode::Repeat,
                TileMode::Repeat,
                FilterMode::Nearest,
            )),
            1.0,
        ));

        for (name, shader, alpha) in cases {
            assert_eq!(
                {
                    let mut paint = skia_rs_paint::Paint::new();
                    paint.set_shader(Some(shader.clone()));
                    crate::paint_bridge::paint_to_pipeline(&paint)
                        .selection
                        .shader
                },
                crate::paint_bridge::BuiltinShader::Image,
                "{name}"
            );
            assert_renders_like_cpu_shader(&ctx, &name, &shader, alpha);
        }
    }

    #[test]
    fn test_image_sampler_descriptor_mapping() {
        use crate::paint_bridge::{
            ImageSamplerState, SamplerAddressMode, SamplerFilter, SamplerMipmap,
        };
        let descriptor = image_sampler_descriptor(&ImageSamplerState {
            address_mode_u: SamplerAddressMode::Repeat,
            address_mode_v: SamplerAddressMode::MirrorRepeat,
            filter: SamplerFilter::Linear,
            mipmap: SamplerMipmap::Linear,
        });
        assert_eq!(descriptor.address_mode_u, wgpu::AddressMode::Repeat);
        assert_eq!(descriptor.address_mode_v, wgpu::AddressMode::MirrorRepeat);
        assert_eq!(descriptor.mag_filter, wgpu::FilterMode::Linear);
        assert_eq!(descriptor.min_filter, wgpu::FilterMode::Linear);
        assert_eq!(descriptor.mipmap_filter, wgpu::FilterMode::Linear);
        assert!(descriptor.lod_max_clamp > 0.0);

        let descriptor = image_sampler_descriptor(&ImageSamplerState {
            address_mode_u: SamplerAddressMode::ClampToEdge,
            address_mode_v: SamplerAddressMode::ClampToEdge,
            filter: SamplerFilter::Nearest,
            mipmap: SamplerMipmap::None,
        });
        assert_eq!(descriptor.address_mode_u, wgpu::AddressMode::ClampToEdge);
        assert_eq!(descriptor.mag_filter, wgpu::FilterMode::Nearest);
        // No mipmapping: only the base level is ever sampled.
        assert_eq!(descriptor.mipmap_filter, wgpu::FilterMode::Nearest);
        assert!(descriptor.lod_max_clamp.abs() < f32::EPSILON);
    }
}
