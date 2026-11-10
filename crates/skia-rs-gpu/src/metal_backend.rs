//! Direct Metal backend implementation for macOS/iOS.
//!
//! This module provides a direct Metal API backend for Apple platforms,
//! offering low-level access beyond what wgpu provides.
//!
//! # Executor
//!
//! The Metal executor ([`MetalContext::new_wgpu_executor`], enabled when the
//! `wgpu-backend` feature is also on) delegates to wgpu configured with
//! [`wgpu::Backends::METAL`]. Metal's `MTLCommandBuffer`, `MTLRenderCommandEncoder`,
//! and argument buffer machinery are driven inside wgpu; our `CommandBuffer`
//! and `RenderPipelineDescriptor` flow through wgpu's naga pipeline to MSL
//! and then to native Metal.
//!
//! A native metal-rs executor that hand-records `MTLCommandBuffer` sequences
//! is not provided. Duplicating wgpu's Metal translator would require
//! re-implementing resource tracking, argument encoding, and sync
//! primitives — a separate crate-sized effort. For callers who need Metal
//! bypass, [`MetalContext::device`] still exposes the raw `metal::Device`
//! and [`MetalContext::command_queue`] the `metal::CommandQueue`.

use crate::{
    GpuAdapterInfo, GpuBackendType, GpuCaps, GpuContext, GpuDeviceType, GpuError, GpuResult,
    TextureFormat,
};

#[cfg(feature = "metal")]
use metal::foreign_types::ForeignType;
#[cfg(feature = "metal")]
use metal::objc::runtime::{BOOL, NO, Sel};
// `msg_send!` expands to `sel!`, which expands to `sel_impl!`; objc 0.2.7
// names both unqualified, so all three must be in scope here.
#[cfg(feature = "metal")]
use metal::objc::{msg_send, sel, sel_impl};
#[cfg(feature = "metal")]
use metal::{Device, DeviceRef, MTLPixelFormat};

/// Buffer length assumed when a device predates `-[MTLDevice maxBufferLength]`
/// (macOS 10.14 / iOS 12): 256 MiB, the documented limit of those systems.
#[cfg(feature = "metal")]
const LEGACY_MAX_BUFFER_LENGTH: u64 = 256 * 1024 * 1024;

/// True if `device` implements `selector`.
///
/// Several `MTLDevice` queries are newer than Metal itself; sending one to a
/// device object that lacks it raises an Objective-C "unrecognized selector"
/// exception, which aborts the process when it unwinds into Rust.
// `sel!` (objc 0.2.7) expands to a `cfg_attr(feature = "cargo-clippy", ..)`
// that the `unexpected_cfgs` lint attributes to this crate.
#[cfg(feature = "metal")]
#[allow(unexpected_cfgs)]
fn responds_to(device: &DeviceRef, selector: Sel) -> bool {
    // SAFETY: `device` is a live `id<MTLDevice>`; `respondsToSelector:` is an
    // `NSObject` protocol method taking a `SEL` and returning `BOOL`.
    let responds: BOOL = unsafe { msg_send![device, respondsToSelector: selector] };
    responds != NO
}

/// `-[MTLDevice maxBufferLength]`, or [`LEGACY_MAX_BUFFER_LENGTH`] on systems
/// that predate the property.
#[cfg(feature = "metal")]
#[allow(unexpected_cfgs)]
fn device_max_buffer_length(device: &DeviceRef) -> u64 {
    if responds_to(device, sel!(maxBufferLength)) {
        device.max_buffer_length()
    } else {
        LEGACY_MAX_BUFFER_LENGTH
    }
}

/// `-[MTLDevice supportsFamily:]` (macOS 10.15 / iOS 13), or `false` on
/// systems that predate it.
#[cfg(feature = "metal")]
#[allow(unexpected_cfgs)]
fn device_supports_family(device: &DeviceRef, family: metal::MTLGPUFamily) -> bool {
    responds_to(device, sel!(supportsFamily:)) && device.supports_family(family)
}

/// Metal feature set levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MetalFeatureSet {
    /// iOS GPU Family 1 v1 (A7).
    IosGpuFamily1V1,
    /// iOS GPU Family 1 v2 (A7-A8).
    IosGpuFamily1V2,
    /// iOS GPU Family 2 v1 (A8).
    IosGpuFamily2V1,
    /// iOS GPU Family 2 v2 (A8-A9).
    IosGpuFamily2V2,
    /// iOS GPU Family 3 v1 (A9-A10).
    IosGpuFamily3V1,
    /// iOS GPU Family 3 v2 (A9-A11).
    IosGpuFamily3V2,
    /// iOS GPU Family 4 v1 (A11).
    IosGpuFamily4V1,
    /// iOS GPU Family 5 v1 (A12).
    IosGpuFamily5V1,
    /// macOS GPU Family 1 v1.
    MacosGpuFamily1V1,
    /// macOS GPU Family 1 v2.
    MacosGpuFamily1V2,
    /// macOS GPU Family 1 v3.
    MacosGpuFamily1V3,
    /// macOS GPU Family 1 v4.
    MacosGpuFamily1V4,
    /// macOS GPU Family 2 v1.
    MacosGpuFamily2V1,
    /// Common family (Apple Silicon).
    CommonFamily1,
    /// Common family 2.
    CommonFamily2,
    /// Common family 3.
    CommonFamily3,
    /// Apple family 1 (A7-A10).
    AppleFamily1,
    /// Apple family 2 (A8-A10).
    AppleFamily2,
    /// Apple family 3 (A9-A10).
    AppleFamily3,
    /// Apple family 4 (A11).
    AppleFamily4,
    /// Apple family 5 (A12).
    AppleFamily5,
    /// Apple family 6 (A13).
    AppleFamily6,
    /// Apple family 7 (M1, A14).
    AppleFamily7,
    /// Apple family 8 (M2, A15).
    AppleFamily8,
    /// Apple family 9 (M3, A17).
    AppleFamily9,
}

impl std::fmt::Display for MetalFeatureSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IosGpuFamily1V1 => write!(f, "iOS GPU Family 1 v1"),
            Self::IosGpuFamily1V2 => write!(f, "iOS GPU Family 1 v2"),
            Self::IosGpuFamily2V1 => write!(f, "iOS GPU Family 2 v1"),
            Self::IosGpuFamily2V2 => write!(f, "iOS GPU Family 2 v2"),
            Self::IosGpuFamily3V1 => write!(f, "iOS GPU Family 3 v1"),
            Self::IosGpuFamily3V2 => write!(f, "iOS GPU Family 3 v2"),
            Self::IosGpuFamily4V1 => write!(f, "iOS GPU Family 4 v1"),
            Self::IosGpuFamily5V1 => write!(f, "iOS GPU Family 5 v1"),
            Self::MacosGpuFamily1V1 => write!(f, "macOS GPU Family 1 v1"),
            Self::MacosGpuFamily1V2 => write!(f, "macOS GPU Family 1 v2"),
            Self::MacosGpuFamily1V3 => write!(f, "macOS GPU Family 1 v3"),
            Self::MacosGpuFamily1V4 => write!(f, "macOS GPU Family 1 v4"),
            Self::MacosGpuFamily2V1 => write!(f, "macOS GPU Family 2 v1"),
            Self::CommonFamily1 => write!(f, "Common Family 1"),
            Self::CommonFamily2 => write!(f, "Common Family 2"),
            Self::CommonFamily3 => write!(f, "Common Family 3"),
            Self::AppleFamily1 => write!(f, "Apple Family 1"),
            Self::AppleFamily2 => write!(f, "Apple Family 2"),
            Self::AppleFamily3 => write!(f, "Apple Family 3"),
            Self::AppleFamily4 => write!(f, "Apple Family 4"),
            Self::AppleFamily5 => write!(f, "Apple Family 5"),
            Self::AppleFamily6 => write!(f, "Apple Family 6"),
            Self::AppleFamily7 => write!(f, "Apple Family 7"),
            Self::AppleFamily8 => write!(f, "Apple Family 8"),
            Self::AppleFamily9 => write!(f, "Apple Family 9"),
        }
    }
}

/// Metal context configuration.
#[derive(Debug, Clone, Default)]
pub struct MetalContextConfig {
    /// Prefer low-power device (integrated GPU on dual-GPU systems).
    pub prefer_low_power: bool,
    /// Prefer headless device (for compute-only workloads).
    pub prefer_headless: bool,
}

/// Metal capabilities and limits.
#[derive(Debug, Clone, Default)]
pub struct MetalCaps {
    /// Base GPU capabilities.
    pub base: GpuCaps,
    /// Highest supported feature set.
    pub feature_set: Option<MetalFeatureSet>,
    /// Is low-power device.
    pub is_low_power: bool,
    /// Is headless device.
    pub is_headless: bool,
    /// Supports Apple Silicon features.
    pub is_apple_silicon: bool,
    /// Maximum buffer length.
    pub max_buffer_length: u64,
    /// Maximum threads per threadgroup.
    pub max_threads_per_threadgroup: u64,
    /// Maximum total threadgroup memory.
    pub max_threadgroup_memory_length: u64,
    /// Maximum texture dimensions (1D and 2D).
    pub max_texture_size: u32,
    /// Maximum 3D texture dimensions.
    pub max_texture_3d_size: u32,
    /// Maximum cube texture dimensions.
    pub max_texture_cube_size: u32,
    /// Maximum texture array layers.
    pub max_texture_array_layers: u32,
    /// Maximum samplers per shader.
    pub max_samplers_per_stage: u32,
    /// Maximum textures per shader.
    pub max_textures_per_stage: u32,
    /// Maximum buffers per shader.
    pub max_buffers_per_stage: u32,
    /// Supports argument buffers.
    pub argument_buffers: bool,
    /// Supports raster order groups.
    pub raster_order_groups: bool,
    /// Supports 32-bit float filtering.
    pub float32_filtering: bool,
    /// Supports MSAA depth resolve.
    pub msaa_depth_resolve: bool,
    /// Supports sparse textures (residency).
    pub sparse_textures: bool,
    /// Supports function pointers.
    pub function_pointers: bool,
    /// Supports ray tracing.
    pub ray_tracing: bool,
    /// Supports mesh shaders.
    pub mesh_shaders: bool,
    /// Maximum argument buffer tier.
    pub argument_buffer_tier: u32,
    /// Read-write texture tier.
    pub read_write_texture_tier: u32,
}

/// Metal pixel format information.
#[derive(Debug, Clone, Copy)]
pub struct MetalPixelFormatInfo {
    /// Metal pixel format.
    pub format: u32,
    /// Bytes per pixel (0 for compressed).
    pub bytes_per_pixel: u32,
    /// Whether this is a depth format.
    pub is_depth: bool,
    /// Whether this is a stencil format.
    pub is_stencil: bool,
    /// Whether this format is renderable.
    pub renderable: bool,
}

/// Convert TextureFormat to Metal pixel format (nominal mapping).
///
/// Note: `Depth24Stencil8` maps to `Depth24Unorm_Stencil8`, which is **not**
/// supported on all Metal devices (Apple-silicon GPUs do not support it).
#[cfg(feature = "metal")]
pub fn texture_format_to_metal(format: TextureFormat) -> MTLPixelFormat {
    match format {
        TextureFormat::Rgba8Unorm => MTLPixelFormat::RGBA8Unorm,
        TextureFormat::Rgba8UnormSrgb => MTLPixelFormat::RGBA8Unorm_sRGB,
        TextureFormat::Bgra8Unorm => MTLPixelFormat::BGRA8Unorm,
        TextureFormat::Bgra8UnormSrgb => MTLPixelFormat::BGRA8Unorm_sRGB,
        TextureFormat::R8Unorm => MTLPixelFormat::R8Unorm,
        TextureFormat::Rg8Unorm => MTLPixelFormat::RG8Unorm,
        TextureFormat::Rgba16Float => MTLPixelFormat::RGBA16Float,
        TextureFormat::Rgba32Float => MTLPixelFormat::RGBA32Float,
        TextureFormat::Depth24Stencil8 => MTLPixelFormat::Depth24Unorm_Stencil8,
        TextureFormat::Depth32Float => MTLPixelFormat::Depth32Float,
    }
}

/// Convert Metal pixel format to TextureFormat.
#[cfg(feature = "metal")]
pub fn metal_to_texture_format(format: MTLPixelFormat) -> Option<TextureFormat> {
    match format {
        MTLPixelFormat::RGBA8Unorm => Some(TextureFormat::Rgba8Unorm),
        MTLPixelFormat::RGBA8Unorm_sRGB => Some(TextureFormat::Rgba8UnormSrgb),
        MTLPixelFormat::BGRA8Unorm => Some(TextureFormat::Bgra8Unorm),
        MTLPixelFormat::BGRA8Unorm_sRGB => Some(TextureFormat::Bgra8UnormSrgb),
        MTLPixelFormat::R8Unorm => Some(TextureFormat::R8Unorm),
        MTLPixelFormat::RG8Unorm => Some(TextureFormat::Rg8Unorm),
        MTLPixelFormat::RGBA16Float => Some(TextureFormat::Rgba16Float),
        MTLPixelFormat::RGBA32Float => Some(TextureFormat::Rgba32Float),
        MTLPixelFormat::Depth24Unorm_Stencil8 => Some(TextureFormat::Depth24Stencil8),
        MTLPixelFormat::Depth32Float => Some(TextureFormat::Depth32Float),
        _ => None,
    }
}

/// Metal blend factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalBlendFactor {
    /// 0.
    Zero,
    /// 1.
    #[default]
    One,
    /// Source color.
    SourceColor,
    /// 1 - source color.
    OneMinusSourceColor,
    /// Source alpha.
    SourceAlpha,
    /// 1 - source alpha.
    OneMinusSourceAlpha,
    /// Destination color.
    DestinationColor,
    /// 1 - destination color.
    OneMinusDestinationColor,
    /// Destination alpha.
    DestinationAlpha,
    /// 1 - destination alpha.
    OneMinusDestinationAlpha,
    /// Source alpha saturated.
    SourceAlphaSaturated,
    /// Blend color.
    BlendColor,
    /// 1 - blend color.
    OneMinusBlendColor,
    /// Blend alpha.
    BlendAlpha,
    /// 1 - blend alpha.
    OneMinusBlendAlpha,
}

/// Metal blend operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalBlendOperation {
    /// Add.
    #[default]
    Add,
    /// Subtract.
    Subtract,
    /// Reverse subtract.
    ReverseSubtract,
    /// Min.
    Min,
    /// Max.
    Max,
}

/// Metal compare function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalCompareFunction {
    /// Never pass.
    Never,
    /// Pass if less.
    Less,
    /// Pass if equal.
    Equal,
    /// Pass if less or equal.
    LessEqual,
    /// Pass if greater.
    Greater,
    /// Pass if not equal.
    NotEqual,
    /// Pass if greater or equal.
    GreaterEqual,
    /// Always pass.
    #[default]
    Always,
}

/// Metal stencil operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalStencilOperation {
    /// Keep.
    #[default]
    Keep,
    /// Zero.
    Zero,
    /// Replace.
    Replace,
    /// Increment and clamp.
    IncrementClamp,
    /// Decrement and clamp.
    DecrementClamp,
    /// Invert.
    Invert,
    /// Increment and wrap.
    IncrementWrap,
    /// Decrement and wrap.
    DecrementWrap,
}

/// Metal cull mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalCullMode {
    /// No culling.
    #[default]
    None,
    /// Front face culling.
    Front,
    /// Back face culling.
    Back,
}

/// Metal winding order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalWinding {
    /// Clockwise.
    Clockwise,
    /// Counter-clockwise.
    #[default]
    CounterClockwise,
}

/// Metal triangle fill mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalTriangleFillMode {
    /// Fill.
    #[default]
    Fill,
    /// Lines.
    Lines,
}

/// Metal primitive type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalPrimitiveType {
    /// Point.
    Point,
    /// Line.
    Line,
    /// Line strip.
    LineStrip,
    /// Triangle.
    #[default]
    Triangle,
    /// Triangle strip.
    TriangleStrip,
}

/// Metal index type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalIndexType {
    /// 16-bit unsigned integer.
    #[default]
    UInt16,
    /// 32-bit unsigned integer.
    UInt32,
}

/// Metal sampler address mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalSamplerAddressMode {
    /// Clamp to edge.
    #[default]
    ClampToEdge,
    /// Clamp to border color.
    ClampToBorderColor,
    /// Clamp to zero.
    ClampToZero,
    /// Repeat.
    Repeat,
    /// Mirror clamp to edge.
    MirrorClampToEdge,
    /// Mirror repeat.
    MirrorRepeat,
}

/// Metal sampler min/mag filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalSamplerMinMagFilter {
    /// Nearest.
    Nearest,
    /// Linear.
    #[default]
    Linear,
}

/// Metal sampler mip filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalSamplerMipFilter {
    /// Not mipmapped.
    #[default]
    NotMipmapped,
    /// Nearest.
    Nearest,
    /// Linear.
    Linear,
}

/// Metal load action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalLoadAction {
    /// Don't care.
    #[default]
    DontCare,
    /// Load.
    Load,
    /// Clear.
    Clear,
}

/// Metal store action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetalStoreAction {
    /// Don't care.
    DontCare,
    /// Store.
    #[default]
    Store,
    /// Multisample resolve.
    MultisampleResolve,
    /// Store and multisample resolve.
    StoreAndMultisampleResolve,
}

/// Metal-based GPU context.
#[cfg(feature = "metal")]
pub struct MetalContext {
    /// Metal device.
    device: Device,
    /// Default command queue.
    command_queue: metal::CommandQueue,
    /// Adapter info.
    adapter_info: GpuAdapterInfo,
    /// Metal capabilities.
    caps: MetalCaps,
}

#[cfg(feature = "metal")]
impl MetalContext {
    /// Create a new Metal context using the system default device.
    pub fn new() -> GpuResult<Self> {
        Self::with_config(MetalContextConfig::default())
    }

    /// Create a new Metal context with configuration.
    pub fn with_config(config: MetalContextConfig) -> GpuResult<Self> {
        let device = if config.prefer_low_power {
            Device::all()
                .into_iter()
                .find(|d| d.is_low_power())
                .or_else(Device::system_default)
        } else if config.prefer_headless {
            Device::all()
                .into_iter()
                .find(|d| d.is_headless())
                .or_else(Device::system_default)
        } else {
            Device::system_default()
        };

        let device =
            device.ok_or_else(|| GpuError::DeviceCreation("No Metal device found".into()))?;

        Self::from_device(device)
    }

    /// Create a new Metal context from an existing device.
    pub fn from_device(device: Device) -> GpuResult<Self> {
        let command_queue = device.new_command_queue();

        let caps = Self::query_caps(&device);
        let adapter_info = Self::build_adapter_info(&device, &caps);

        Ok(Self {
            device,
            command_queue,
            adapter_info,
            caps,
        })
    }

    /// Query device capabilities.
    #[allow(unexpected_cfgs)] // see `responds_to`
    fn query_caps(device: &DeviceRef) -> MetalCaps {
        let is_apple_silicon = device.name().contains("Apple");

        // Query limits
        let max_buffer_length = device_max_buffer_length(device);
        let max_threads = device.max_threads_per_threadgroup();
        let max_threadgroup_memory = device.max_threadgroup_memory_length();

        // Detect highest feature set
        let feature_set = Self::detect_feature_set(device);

        // Query texture limits based on feature set
        let (max_texture_size, max_3d_size, max_cube_size, max_array_layers) =
            Self::get_texture_limits(&feature_set);

        MetalCaps {
            base: GpuCaps {
                max_texture_size,
                max_render_target_size: max_texture_size,
                msaa_support: true,
                max_msaa_samples: 8,
                compute_support: true,
                instancing_support: true,
            },
            feature_set: Some(feature_set),
            is_low_power: device.is_low_power(),
            is_headless: device.is_headless(),
            is_apple_silicon,
            max_buffer_length,
            max_threads_per_threadgroup: max_threads.width * max_threads.height * max_threads.depth,
            max_threadgroup_memory_length: max_threadgroup_memory,
            max_texture_size,
            max_texture_3d_size: max_3d_size,
            max_texture_cube_size: max_cube_size,
            max_texture_array_layers: max_array_layers,
            max_samplers_per_stage: 16,
            max_textures_per_stage: 128,
            max_buffers_per_stage: 31,
            // Both Tier1 and Tier2 support argument buffers; only the tier
            // differs. The previous `!= Tier1` reported Tier1 devices as
            // lacking argument buffers entirely, which is wrong.
            argument_buffers: matches!(
                device.argument_buffers_support(),
                metal::MTLArgumentBuffersTier::Tier1 | metal::MTLArgumentBuffersTier::Tier2
            ),
            // metal-rs 0.29 names this `raster_order_groups_supported`
            // (`-[MTLDevice rasterOrderGroupsSupported]`).
            raster_order_groups: device.raster_order_groups_supported(),
            float32_filtering: true, // Most Metal devices support this
            msaa_depth_resolve: true,
            // metal-rs 0.29 exposes no sparse-texture capability query on
            // `DeviceRef`, so report the conservative answer.
            sparse_textures: false,
            // Both queries arrived with macOS 11 / iOS 14; an older system
            // has neither the selector nor the feature.
            function_pointers: responds_to(device, sel!(supportsFunctionPointers))
                && device.supports_function_pointers(),
            ray_tracing: responds_to(device, sel!(supportsRaytracing))
                && device.supports_raytracing(),
            mesh_shaders: false, // Requires checking specific feature set
            argument_buffer_tier: match device.argument_buffers_support() {
                metal::MTLArgumentBuffersTier::Tier1 => 1,
                metal::MTLArgumentBuffersTier::Tier2 => 2,
            },
            read_write_texture_tier: match device.read_write_texture_support() {
                metal::MTLReadWriteTextureTier::TierNone => 0,
                metal::MTLReadWriteTextureTier::Tier1 => 1,
                metal::MTLReadWriteTextureTier::Tier2 => 2,
            },
        }
    }

    /// Detect the highest supported feature set.
    fn detect_feature_set(device: &DeviceRef) -> MetalFeatureSet {
        // Check from highest to lowest
        // Apple Silicon families (newest first)
        if device_supports_family(device, metal::MTLGPUFamily::Apple9) {
            return MetalFeatureSet::AppleFamily9;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Apple8) {
            return MetalFeatureSet::AppleFamily8;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Apple7) {
            return MetalFeatureSet::AppleFamily7;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Apple6) {
            return MetalFeatureSet::AppleFamily6;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Apple5) {
            return MetalFeatureSet::AppleFamily5;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Apple4) {
            return MetalFeatureSet::AppleFamily4;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Apple3) {
            return MetalFeatureSet::AppleFamily3;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Apple2) {
            return MetalFeatureSet::AppleFamily2;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Apple1) {
            return MetalFeatureSet::AppleFamily1;
        }

        // Common families
        if device_supports_family(device, metal::MTLGPUFamily::Common3) {
            return MetalFeatureSet::CommonFamily3;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Common2) {
            return MetalFeatureSet::CommonFamily2;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Common1) {
            return MetalFeatureSet::CommonFamily1;
        }

        // macOS families (legacy)
        if device_supports_family(device, metal::MTLGPUFamily::Mac2) {
            return MetalFeatureSet::MacosGpuFamily2V1;
        }
        if device_supports_family(device, metal::MTLGPUFamily::Mac1) {
            return MetalFeatureSet::MacosGpuFamily1V4;
        }

        // Default to lowest common
        MetalFeatureSet::CommonFamily1
    }

    /// Get texture limits for a feature set.
    fn get_texture_limits(feature_set: &MetalFeatureSet) -> (u32, u32, u32, u32) {
        match feature_set {
            MetalFeatureSet::AppleFamily7
            | MetalFeatureSet::AppleFamily8
            | MetalFeatureSet::AppleFamily9
            | MetalFeatureSet::MacosGpuFamily2V1 => (16384, 2048, 16384, 2048),
            MetalFeatureSet::AppleFamily5
            | MetalFeatureSet::AppleFamily6
            | MetalFeatureSet::MacosGpuFamily1V4 => (16384, 2048, 16384, 2048),
            MetalFeatureSet::AppleFamily3 | MetalFeatureSet::AppleFamily4 => {
                (16384, 2048, 16384, 2048)
            }
            _ => (8192, 2048, 8192, 2048),
        }
    }

    /// Build adapter info from device.
    fn build_adapter_info(device: &DeviceRef, caps: &MetalCaps) -> GpuAdapterInfo {
        let device_type = if device.is_low_power() {
            GpuDeviceType::Integrated
        } else if caps.is_apple_silicon {
            GpuDeviceType::Integrated // Apple Silicon is technically integrated
        } else {
            GpuDeviceType::Discrete
        };

        GpuAdapterInfo {
            name: device.name().to_string(),
            vendor: "Apple".to_string(),
            backend: GpuBackendType::Metal,
            device_type,
        }
    }

    /// Get the Metal device.
    pub fn device(&self) -> &DeviceRef {
        &self.device
    }

    /// Get the command queue.
    pub fn command_queue(&self) -> &metal::CommandQueueRef {
        &self.command_queue
    }

    /// Get Metal capabilities.
    pub fn metal_caps(&self) -> &MetalCaps {
        &self.caps
    }

    /// Create a new command buffer.
    pub fn new_command_buffer(&self) -> metal::CommandBuffer {
        self.command_queue.new_command_buffer().to_owned()
    }

    /// Create a new render pass descriptor.
    pub fn new_render_pass_descriptor() -> metal::RenderPassDescriptor {
        metal::RenderPassDescriptor::new().to_owned()
    }

    /// Create a new texture descriptor.
    pub fn new_texture_descriptor() -> metal::TextureDescriptor {
        metal::TextureDescriptor::new()
    }

    /// Create a new buffer with data.
    ///
    /// Metal cannot create a zero-length buffer (`newBufferWithBytes:` with
    /// length 0 returns `nil`). An empty `data` therefore yields a 1-byte
    /// zeroed buffer rather than an invalid handle. Use
    /// [`Self::try_new_buffer_with_data`] to have that case reported
    /// instead.
    ///
    /// # Panics
    /// Panics if `data` is longer than the device's maximum buffer length or
    /// if Metal fails to allocate the buffer (out of memory).
    pub fn new_buffer_with_data(&self, data: &[u8]) -> metal::Buffer {
        if data.is_empty() {
            return self.new_buffer(1);
        }
        let limit = device_max_buffer_length(&self.device);
        assert!(
            data.len() as u64 <= limit,
            "buffer of {} bytes exceeds the Metal device limit of {limit} bytes",
            data.len()
        );
        self.raw_new_buffer_with_data(data)
            .unwrap_or_else(|| panic!("Metal failed to allocate a {}-byte buffer", data.len()))
    }

    /// Create a new buffer with size.
    ///
    /// A `size` of 0 is rounded up to 1 byte: Metal returns `nil` for a
    /// zero-length buffer. Use [`Self::try_new_buffer`] to have that case
    /// reported instead.
    ///
    /// # Panics
    /// Panics if `size` exceeds the device's maximum buffer length or if
    /// Metal fails to allocate the buffer (out of memory).
    pub fn new_buffer(&self, size: u64) -> metal::Buffer {
        let size = size.max(1);
        let limit = device_max_buffer_length(&self.device);
        assert!(
            size <= limit,
            "buffer of {size} bytes exceeds the Metal device limit of {limit} bytes"
        );
        self.raw_new_buffer(size)
            .unwrap_or_else(|| panic!("Metal failed to allocate a {size}-byte buffer"))
    }

    /// Fallible buffer creation: returns `None` for an empty `data`, for a
    /// length above the device limit, or if Metal fails to allocate.
    pub fn try_new_buffer_with_data(&self, data: &[u8]) -> Option<metal::Buffer> {
        if data.is_empty() || data.len() as u64 > device_max_buffer_length(&self.device) {
            return None;
        }
        self.raw_new_buffer_with_data(data)
    }

    /// Fallible buffer creation: returns `None` for `size == 0`, for a size
    /// above the device limit, or if Metal fails to allocate.
    pub fn try_new_buffer(&self, size: u64) -> Option<metal::Buffer> {
        if size == 0 || size > device_max_buffer_length(&self.device) {
            return None;
        }
        self.raw_new_buffer(size)
    }

    // The three `raw_*` constructors below send the creation message
    // themselves instead of calling `DeviceRef::new_buffer` /
    // `new_buffer_with_data` / `new_texture`. metal-rs 0.29 returns the
    // owned wrapper straight from `msg_send!`, and the wrapper is a
    // `NonNull`: a `nil` result (allocation failure, invalid descriptor) is
    // then an invalid value from the moment it exists, and a later
    // `as_ptr().is_null()` check on it may legitimately be optimised to
    // `false`. Receiving the raw pointer and testing it *before*
    // `from_ptr` is the only sound order. Selectors and argument types are
    // exactly those of the metal-rs 0.29 methods they replace.

    /// `-[MTLDevice newBufferWithLength:options:]`, `None` on `nil`.
    #[allow(unexpected_cfgs)] // see `responds_to`
    fn raw_new_buffer(&self, size: u64) -> Option<metal::Buffer> {
        let device: &DeviceRef = &self.device;
        let options = metal::MTLResourceOptions::StorageModeShared;
        // SAFETY: `device` is a live `id<MTLDevice>`; the message returns a
        // +1 retained `id<MTLBuffer>` or `nil`, and ownership of a non-nil
        // result passes to the `Buffer` (released on drop).
        unsafe {
            let ptr: *mut metal::MTLBuffer = msg_send![device, newBufferWithLength:size
                                                               options:options];
            if ptr.is_null() {
                None
            } else {
                Some(metal::Buffer::from_ptr(ptr))
            }
        }
    }

    /// `-[MTLDevice newBufferWithBytes:length:options:]`, `None` on `nil`.
    /// `data` must not be empty.
    #[allow(unexpected_cfgs)] // see `responds_to`
    fn raw_new_buffer_with_data(&self, data: &[u8]) -> Option<metal::Buffer> {
        let device: &DeviceRef = &self.device;
        let bytes: *const std::ffi::c_void = data.as_ptr().cast();
        let length = data.len() as u64;
        let options = metal::MTLResourceOptions::StorageModeShared;
        // SAFETY: as in `raw_new_buffer`; Metal copies `length` bytes from
        // `bytes`, which is exactly the extent of `data`.
        unsafe {
            let ptr: *mut metal::MTLBuffer = msg_send![device, newBufferWithBytes:bytes
                                                               length:length
                                                               options:options];
            if ptr.is_null() {
                None
            } else {
                Some(metal::Buffer::from_ptr(ptr))
            }
        }
    }

    /// Create a new texture.
    ///
    /// Use [`Self::try_new_texture`] to have a rejected descriptor reported
    /// instead.
    ///
    /// # Panics
    /// Panics if Metal returns `nil`: the descriptor is not valid for this
    /// device (zero or oversized dimensions, an unsupported pixel format)
    /// or the allocation failed.
    pub fn new_texture(&self, descriptor: &metal::TextureDescriptorRef) -> metal::Texture {
        self.try_new_texture(descriptor)
            .unwrap_or_else(|| panic!("Metal failed to create a texture for {descriptor:?}"))
    }

    /// Fallible texture creation: returns `None` if Metal returns `nil` for
    /// the descriptor (invalid for this device, or out of memory).
    #[allow(unexpected_cfgs)] // see `responds_to`
    pub fn try_new_texture(
        &self,
        descriptor: &metal::TextureDescriptorRef,
    ) -> Option<metal::Texture> {
        let device: &DeviceRef = &self.device;
        // SAFETY: `device` is a live `id<MTLDevice>` and `descriptor` a live
        // `MTLTextureDescriptor`; the message returns a +1 retained
        // `id<MTLTexture>` or `nil`.
        unsafe {
            let ptr: *mut metal::MTLTexture =
                msg_send![device, newTextureWithDescriptor: descriptor];
            if ptr.is_null() {
                None
            } else {
                Some(metal::Texture::from_ptr(ptr))
            }
        }
    }

    /// Create a new sampler state.
    pub fn new_sampler_state(
        &self,
        descriptor: &metal::SamplerDescriptorRef,
    ) -> metal::SamplerState {
        // metal-rs 0.29: `DeviceRef::new_sampler`
        // (`-[MTLDevice newSamplerStateWithDescriptor:]`).
        self.device.new_sampler(descriptor)
    }

    /// Create a new depth stencil state.
    pub fn new_depth_stencil_state(
        &self,
        descriptor: &metal::DepthStencilDescriptorRef,
    ) -> metal::DepthStencilState {
        self.device.new_depth_stencil_state(descriptor)
    }

    /// Compile a shader library from source.
    pub fn new_library_with_source(&self, source: &str) -> Result<metal::Library, String> {
        let options = metal::CompileOptions::new();
        self.device
            .new_library_with_source(source, &options)
            .map_err(|e| e.to_string())
    }

    /// Create a render pipeline state.
    pub fn new_render_pipeline_state(
        &self,
        descriptor: &metal::RenderPipelineDescriptorRef,
    ) -> Result<metal::RenderPipelineState, String> {
        self.device
            .new_render_pipeline_state(descriptor)
            .map_err(|e| e.to_string())
    }

    /// Create a compute pipeline state.
    pub fn new_compute_pipeline_state(
        &self,
        function: &metal::FunctionRef,
    ) -> Result<metal::ComputePipelineState, String> {
        self.device
            .new_compute_pipeline_state_with_function(function)
            .map_err(|e| e.to_string())
    }
}

#[cfg(feature = "metal")]
impl GpuContext for MetalContext {
    fn backend_type(&self) -> GpuBackendType {
        GpuBackendType::Metal
    }

    fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.adapter_info
    }

    fn flush(&self) {
        // Metal doesn't have an explicit flush
    }

    fn submit_and_wait(&self) {
        // Create a command buffer and wait for it
        let cmd = self.new_command_buffer();
        cmd.commit();
        cmd.wait_until_completed();
    }

    fn is_valid(&self) -> bool {
        true
    }
}

/// Build a Metal-backed [`crate::wgpu_backend::WgpuContext`].
///
/// Constructs a standalone `wgpu::Instance` restricted to `Backends::METAL`
/// and requests an adapter + device through it. wgpu creates its own
/// `MTLDevice` / `MTLCommandQueue` internally — this does *not* share state
/// with the `metal::Device` inside [`MetalContext`]. Both can coexist; use
/// the native device for bypass work, use the returned context for the
/// command-buffer replay path.
///
/// Returns `Err(GpuError::DeviceCreation)` on non-Apple platforms or any
/// environment where wgpu cannot enumerate a Metal device.
#[cfg(all(feature = "metal", feature = "wgpu-backend"))]
pub fn new_metal_wgpu_context() -> GpuResult<crate::wgpu_backend::WgpuContext> {
    crate::wgpu_backend::WgpuContext::new_with_backends_blocking(wgpu::Backends::METAL)
}

#[cfg(all(feature = "metal", feature = "wgpu-backend"))]
impl MetalContext {
    /// Create a [`crate::wgpu_backend::WgpuExecutor`] routed through wgpu's
    /// Metal backend.
    ///
    /// The returned `(WgpuContext, WgpuExecutor)` is independent of this
    /// `MetalContext`. The existing `metal::Device` / `metal::CommandQueue`
    /// on `self` remain valid for any caller-driven native work.
    pub fn new_wgpu_executor(
        &self,
    ) -> GpuResult<(
        crate::wgpu_backend::WgpuContext,
        crate::wgpu_backend::WgpuExecutor,
    )> {
        let ctx = new_metal_wgpu_context()?;
        let executor = crate::wgpu_backend::WgpuExecutor::new(&ctx);
        Ok((ctx, executor))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_feature_set_display() {
        assert_eq!(
            format!("{}", MetalFeatureSet::AppleFamily7),
            "Apple Family 7"
        );
        assert_eq!(
            format!("{}", MetalFeatureSet::CommonFamily1),
            "Common Family 1"
        );
    }

    #[test]
    fn test_metal_config() {
        let config = MetalContextConfig::default();
        assert!(!config.prefer_low_power);
        assert!(!config.prefer_headless);
    }

    #[test]
    fn test_metal_caps_default() {
        let caps = MetalCaps::default();
        assert!(caps.feature_set.is_none());
        assert!(!caps.is_apple_silicon);
    }

    #[test]
    fn test_blend_factor() {
        let factor = MetalBlendFactor::SourceAlpha;
        assert_eq!(factor, MetalBlendFactor::SourceAlpha);
    }

    #[test]
    fn test_compare_function() {
        let func = MetalCompareFunction::Less;
        assert_eq!(func, MetalCompareFunction::Less);
    }

    #[test]
    fn test_primitive_type() {
        let prim = MetalPrimitiveType::Triangle;
        assert_eq!(prim, MetalPrimitiveType::Triangle);
    }

    #[test]
    fn test_sampler_filter() {
        let filter = MetalSamplerMinMagFilter::Linear;
        assert_eq!(filter, MetalSamplerMinMagFilter::Linear);
    }

    /// The wgpu-routed Metal executor, end to end.
    ///
    /// If wgpu cannot enumerate a Metal adapter on this host the test skips
    /// (constructor must then fail cleanly with `DeviceCreation`). If an
    /// adapter *is* present, device creation must succeed -- it used to fail
    /// on adapters that cannot satisfy the full WebGPU default limits, and
    /// the old test accepted that failure -- report the right backend, and
    /// actually render: clear a surface through the executor and read the
    /// pixels back.
    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn test_metal_wgpu_executor_renders_when_adapter_present() {
        use crate::wgpu_backend::{WgpuContext, WgpuExecutor};
        use crate::{CommandBuffer, GpuSurface, GpuSurfaceProps};

        if !WgpuContext::adapter_available(wgpu::Backends::METAL) {
            eprintln!("no Metal adapter for wgpu on this host; skipping");
            assert!(matches!(
                new_metal_wgpu_context(),
                Err(GpuError::DeviceCreation(_))
            ));
            return;
        }
        let ctx =
            new_metal_wgpu_context().expect("Metal adapter present, device creation must succeed");
        assert_eq!(ctx.backend_type(), GpuBackendType::Metal);

        let surface = ctx
            .create_surface(&GpuSurfaceProps::new(4, 4))
            .expect("offscreen surface");
        let executor = WgpuExecutor::new(&ctx);
        let mut commands = CommandBuffer::new();
        commands.clear(skia_rs_core::Color::from_argb(255, 0, 0, 255));
        let stats = executor.execute(&surface, &commands).expect("execute");
        assert_eq!(stats.clears, 1);

        let mut pixels = vec![0u8; 4 * 4 * 4];
        assert!(surface.read_pixels(&mut pixels, 16));
        assert!(pixels.chunks(4).all(|px| px == [0, 0, 255, 255]));
    }
}
