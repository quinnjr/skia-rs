//! Direct Vulkan backend implementation using ash.
//!
//! This module provides a direct Vulkan API backend for cases where
//! low-level Vulkan access is needed beyond what wgpu provides.
//!
//! # Executor
//!
//! The Vulkan executor ([`VulkanContext::new_wgpu_executor`], enabled when
//! the `wgpu-backend` feature is also on) delegates to wgpu configured with
//! [`wgpu::Backends::VULKAN`]. Vulkan's upfront render-pass / framebuffer
//! binding, descriptor pools, and pipeline barriers are handled inside wgpu;
//! our `CommandBuffer` / `RenderPipelineDescriptor` abstractions translate
//! through wgpu's naga pipeline to SPIR-V and then to native Vulkan.
//!
//! A native-ash executor that hand-records `vkCmdDraw` /
//! `vkCmdPipelineBarrier` / `vkCmdBeginRenderPass` is not provided. That
//! would duplicate wgpu's internal command translator (~thousands of lines
//! for barriers, descriptor sync, swapchain transitions) and is out of scope
//! for skia-rs-gpu's rendering needs. Callers who need direct ash control
//! can still use [`VulkanContext::device`] and the other raw accessors to
//! drive ash themselves — the wgpu routing is the default executor path,
//! not the only one.

#[cfg(feature = "vulkan")]
use ash::vk;

use crate::{
    GpuAdapterInfo, GpuBackendType, GpuCaps, GpuContext, GpuDeviceType, GpuError, GpuResult,
    TextureFormat,
};
use std::ffi::CString;

/// Parse a Vulkan fixed-size, NUL-terminated device-name array into an owned
/// `String` **without** taking ownership of the borrowed array memory.
///
/// This replaces a previous `CString::from_raw` over the props' stack array,
/// which would free memory it did not own on drop (undefined behavior). We
/// reinterpret the `c_char` array as bytes and stop at the first NUL via
/// `CStr::from_bytes_until_nul`, then copy out an owned `String`.
fn parse_device_name(name: &[std::os::raw::c_char]) -> String {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(name.as_ptr().cast::<u8>(), name.len()) };
    std::ffi::CStr::from_bytes_until_nul(bytes)
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Convert a caller-supplied name into a `CString`, reporting an interior NUL
/// as a [`GpuError::DeviceCreation`] instead of panicking.
fn to_cstring(what: &str, value: &str) -> GpuResult<CString> {
    CString::new(value).map_err(|_| {
        GpuError::DeviceCreation(format!("{what} {value:?} contains an interior NUL byte"))
    })
}

/// Decide which of a set of names to enable.
///
/// `optional` names are enabled only when present in `available`; `required`
/// names must all be present, otherwise the first missing one is reported as
/// an error. The result preserves order and contains no duplicates.
fn select_available<S: AsRef<str>>(
    kind: &str,
    optional: &[&str],
    required: &[S],
    available: &[String],
) -> GpuResult<Vec<String>> {
    let has = |name: &str| available.iter().any(|a| a == name);
    let mut enabled: Vec<String> = Vec::new();
    for name in optional {
        if has(name) && !enabled.iter().any(|e| e == name) {
            enabled.push((*name).to_string());
        }
    }
    for name in required {
        let name = name.as_ref();
        if !has(name) {
            return Err(GpuError::DeviceCreation(format!(
                "required Vulkan {kind} {name:?} is not available"
            )));
        }
        if !enabled.iter().any(|e| e == name) {
            enabled.push(name.to_string());
        }
    }
    Ok(enabled)
}

/// Name of the Khronos validation layer.
const VALIDATION_LAYER: &str = "VK_LAYER_KHRONOS_validation";
/// Name of the debug-utils instance extension.
const DEBUG_UTILS_EXTENSION: &str = "VK_EXT_debug_utils";

/// Vulkan instance extensions skia-rs uses for presentation.
///
/// These are *requested when the loader reports them* rather than demanded:
/// a headless driver, or one built with only one of the Linux window-system
/// integrations, still yields a working context (see
/// [`VulkanContext::enabled_instance_extensions`] for what was enabled).
pub const REQUIRED_INSTANCE_EXTENSIONS: &[&str] = &[
    "VK_KHR_surface",
    #[cfg(target_os = "windows")]
    "VK_KHR_win32_surface",
    #[cfg(target_os = "linux")]
    "VK_KHR_xcb_surface",
    #[cfg(target_os = "linux")]
    "VK_KHR_wayland_surface",
    #[cfg(target_os = "macos")]
    "VK_EXT_metal_surface",
    #[cfg(target_os = "android")]
    "VK_KHR_android_surface",
];

/// Vulkan device extensions skia-rs uses for presentation.
///
/// Enabled when the selected device supports them; a device without
/// swapchain support can still be used for offscreen work (see
/// [`VulkanContext::enabled_device_extensions`]).
pub const REQUIRED_DEVICE_EXTENSIONS: &[&str] = &["VK_KHR_swapchain"];

/// Optional Vulkan device extensions for advanced features.
pub const OPTIONAL_DEVICE_EXTENSIONS: &[&str] = &[
    "VK_KHR_maintenance1",
    "VK_KHR_maintenance2",
    "VK_KHR_maintenance3",
    "VK_KHR_bind_memory2",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_descriptor_update_template",
    "VK_KHR_sampler_ycbcr_conversion",
    "VK_EXT_descriptor_indexing",
    "VK_KHR_buffer_device_address",
    "VK_EXT_memory_budget",
];

/// Vulkan version requirements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanVersion {
    /// Major version.
    pub major: u32,
    /// Minor version.
    pub minor: u32,
    /// Patch version.
    pub patch: u32,
}

impl VulkanVersion {
    /// Vulkan 1.0.
    pub const V1_0: Self = Self {
        major: 1,
        minor: 0,
        patch: 0,
    };
    /// Vulkan 1.1.
    pub const V1_1: Self = Self {
        major: 1,
        minor: 1,
        patch: 0,
    };
    /// Vulkan 1.2.
    pub const V1_2: Self = Self {
        major: 1,
        minor: 2,
        patch: 0,
    };
    /// Vulkan 1.3.
    pub const V1_3: Self = Self {
        major: 1,
        minor: 3,
        patch: 0,
    };

    /// Create a new version.
    #[must_use]
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Convert to Vulkan API version.
    #[cfg(feature = "vulkan")]
    #[must_use]
    pub const fn to_vk_version(&self) -> u32 {
        vk::make_api_version(0, self.major, self.minor, self.patch)
    }

    /// Create from Vulkan API version.
    #[cfg(feature = "vulkan")]
    #[must_use]
    pub const fn from_vk_version(version: u32) -> Self {
        Self {
            major: vk::api_version_major(version),
            minor: vk::api_version_minor(version),
            patch: vk::api_version_patch(version),
        }
    }
}

impl VulkanVersion {
    /// True if this version is at least `min`, comparing `major.minor` only.
    ///
    /// The patch component of a device's `apiVersion` is the revision of the
    /// specification its driver was built against; it does not add or remove
    /// functionality, so it takes no part in a "minimum version" decision.
    #[must_use]
    pub const fn meets(&self, min: &Self) -> bool {
        self.major > min.major || (self.major == min.major && self.minor >= min.minor)
    }
}

impl std::fmt::Display for VulkanVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Vulkan context configuration.
#[derive(Debug, Clone)]
pub struct VulkanContextConfig {
    /// Application name.
    pub app_name: String,
    /// Application version.
    pub app_version: VulkanVersion,
    /// Minimum required Vulkan version. Requested as the instance API
    /// version, and physical devices whose own `apiVersion` is lower
    /// (compared by `major.minor`, see [`VulkanVersion::meets`]) are not
    /// considered.
    pub min_vulkan_version: VulkanVersion,
    /// Enable validation layers.
    ///
    /// Best-effort: the Khronos validation layer and `VK_EXT_debug_utils`
    /// are enabled only when installed, so a debug build still creates a
    /// context on machines without the Vulkan SDK.
    pub enable_validation: bool,
    /// Additional instance extensions. These are mandatory: context creation
    /// fails if the loader does not offer one of them.
    pub instance_extensions: Vec<String>,
    /// Additional device extensions. These are mandatory: only devices
    /// supporting all of them are considered.
    pub device_extensions: Vec<String>,
    /// Prefer discrete GPU.
    pub prefer_discrete: bool,
}

impl Default for VulkanContextConfig {
    fn default() -> Self {
        Self {
            app_name: "skia-rs".to_string(),
            app_version: VulkanVersion::new(0, 1, 0),
            min_vulkan_version: VulkanVersion::V1_1,
            enable_validation: cfg!(debug_assertions),
            instance_extensions: Vec::new(),
            device_extensions: Vec::new(),
            prefer_discrete: true,
        }
    }
}

/// Vulkan physical device information.
#[derive(Debug, Clone)]
pub struct VulkanPhysicalDeviceInfo {
    /// Device name.
    pub name: String,
    /// Vendor ID.
    pub vendor_id: u32,
    /// Device ID.
    pub device_id: u32,
    /// Device type.
    pub device_type: GpuDeviceType,
    /// API version.
    pub api_version: VulkanVersion,
    /// Driver version.
    pub driver_version: u32,
}

/// Vulkan queue family information.
#[derive(Debug, Clone)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each bool mirrors an independent Vulkan capability/flag bit; keeping them as named fields preserves the 1:1 mapping to the Vulkan structs"
)]
pub struct VulkanQueueFamilyInfo {
    /// Queue family index.
    pub index: u32,
    /// Queue count.
    pub count: u32,
    /// Supports graphics.
    pub graphics: bool,
    /// Supports compute.
    pub compute: bool,
    /// Supports transfer.
    pub transfer: bool,
    /// Supports sparse binding.
    pub sparse_binding: bool,
}

/// Vulkan memory type information.
#[derive(Debug, Clone)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each bool mirrors an independent Vulkan capability/flag bit; keeping them as named fields preserves the 1:1 mapping to the Vulkan structs"
)]
pub struct VulkanMemoryTypeInfo {
    /// Memory type index.
    pub index: u32,
    /// Heap index.
    pub heap_index: u32,
    /// Is device local.
    pub device_local: bool,
    /// Is host visible.
    pub host_visible: bool,
    /// Is host coherent.
    pub host_coherent: bool,
    /// Is host cached.
    pub host_cached: bool,
    /// Is lazily allocated.
    pub lazily_allocated: bool,
}

/// Vulkan memory heap information.
#[derive(Debug, Clone)]
pub struct VulkanMemoryHeapInfo {
    /// Heap index.
    pub index: u32,
    /// Heap size in bytes.
    pub size: u64,
    /// Is device local.
    pub device_local: bool,
}

/// Vulkan capabilities and limits.
#[derive(Debug, Clone, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each bool mirrors an independent Vulkan capability/flag bit; keeping them as named fields preserves the 1:1 mapping to the Vulkan structs"
)]
pub struct VulkanCaps {
    /// Base GPU capabilities.
    pub base: GpuCaps,
    /// Vulkan version.
    pub vulkan_version: Option<VulkanVersion>,
    /// Maximum push constant size.
    pub max_push_constant_size: u32,
    /// Maximum bound descriptor sets.
    pub max_bound_descriptor_sets: u32,
    /// Maximum per-stage descriptor samplers.
    pub max_per_stage_descriptor_samplers: u32,
    /// Maximum per-stage descriptor uniform buffers.
    pub max_per_stage_descriptor_uniform_buffers: u32,
    /// Maximum per-stage descriptor storage buffers.
    pub max_per_stage_descriptor_storage_buffers: u32,
    /// Maximum per-stage descriptor sampled images.
    pub max_per_stage_descriptor_sampled_images: u32,
    /// Maximum per-stage descriptor storage images.
    pub max_per_stage_descriptor_storage_images: u32,
    /// Maximum per-stage resources.
    pub max_per_stage_resources: u32,
    /// Maximum descriptor set samplers.
    pub max_descriptor_set_samplers: u32,
    /// Maximum descriptor set uniform buffers.
    pub max_descriptor_set_uniform_buffers: u32,
    /// Maximum descriptor set storage buffers.
    pub max_descriptor_set_storage_buffers: u32,
    /// Maximum framebuffer width.
    pub max_framebuffer_width: u32,
    /// Maximum framebuffer height.
    pub max_framebuffer_height: u32,
    /// Maximum framebuffer layers.
    pub max_framebuffer_layers: u32,
    /// Maximum viewports.
    pub max_viewports: u32,
    /// Supports geometry shaders.
    pub geometry_shader: bool,
    /// Supports tessellation shaders.
    pub tessellation_shader: bool,
    /// Supports multi-draw indirect.
    pub multi_draw_indirect: bool,
    /// Supports draw indirect first instance.
    pub draw_indirect_first_instance: bool,
    /// Supports depth clamp.
    pub depth_clamp: bool,
    /// Supports depth bias clamp.
    pub depth_bias_clamp: bool,
    /// Supports fill mode non-solid.
    pub fill_mode_non_solid: bool,
    /// Supports wide lines.
    pub wide_lines: bool,
    /// Supports large points.
    pub large_points: bool,
    /// Supports alpha to one.
    pub alpha_to_one: bool,
    /// Supports multi viewport.
    pub multi_viewport: bool,
    /// Supports sampler anisotropy.
    pub sampler_anisotropy: bool,
    /// Supports texture compression ETC2.
    pub texture_compression_etc2: bool,
    /// Supports texture compression ASTC LDR.
    pub texture_compression_astc_ldr: bool,
    /// Supports texture compression BC.
    pub texture_compression_bc: bool,
}

/// Vulkan format support flags.
#[derive(Debug, Clone, Copy, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each bool mirrors an independent Vulkan capability/flag bit; keeping them as named fields preserves the 1:1 mapping to the Vulkan structs"
)]
pub struct VulkanFormatFeatures {
    /// Can be sampled.
    pub sampled: bool,
    /// Can be used as storage image.
    pub storage: bool,
    /// Can be used as color attachment.
    pub color_attachment: bool,
    /// Can be used as color attachment with blending.
    pub color_attachment_blend: bool,
    /// Can be used as depth/stencil attachment.
    pub depth_stencil_attachment: bool,
    /// Can be used for blit source.
    pub blit_src: bool,
    /// Can be used for blit destination.
    pub blit_dst: bool,
    /// Supports linear filtering when sampled.
    pub sampled_filter_linear: bool,
    /// Supports transfer source.
    pub transfer_src: bool,
    /// Supports transfer destination.
    pub transfer_dst: bool,
}

/// Convert `TextureFormat` to Vulkan format.
#[cfg(feature = "vulkan")]
#[must_use]
pub const fn texture_format_to_vk(format: TextureFormat) -> vk::Format {
    match format {
        TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        TextureFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        TextureFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        TextureFormat::Bgra8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
        TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        TextureFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
        TextureFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        TextureFormat::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
        TextureFormat::Depth24Stencil8 => vk::Format::D24_UNORM_S8_UINT,
        TextureFormat::Depth32Float => vk::Format::D32_SFLOAT,
    }
}

/// Convert Vulkan format to `TextureFormat`.
#[cfg(feature = "vulkan")]
#[must_use]
pub const fn vk_format_to_texture(format: vk::Format) -> Option<TextureFormat> {
    match format {
        vk::Format::R8G8B8A8_UNORM => Some(TextureFormat::Rgba8Unorm),
        vk::Format::R8G8B8A8_SRGB => Some(TextureFormat::Rgba8UnormSrgb),
        vk::Format::B8G8R8A8_UNORM => Some(TextureFormat::Bgra8Unorm),
        vk::Format::B8G8R8A8_SRGB => Some(TextureFormat::Bgra8UnormSrgb),
        vk::Format::R8_UNORM => Some(TextureFormat::R8Unorm),
        vk::Format::R8G8_UNORM => Some(TextureFormat::Rg8Unorm),
        vk::Format::R16G16B16A16_SFLOAT => Some(TextureFormat::Rgba16Float),
        vk::Format::R32G32B32A32_SFLOAT => Some(TextureFormat::Rgba32Float),
        vk::Format::D24_UNORM_S8_UINT => Some(TextureFormat::Depth24Stencil8),
        vk::Format::D32_SFLOAT => Some(TextureFormat::Depth32Float),
        _ => None,
    }
}

/// Vulkan-based GPU context.
// Handle/state fields (e.g. `entry`, queue-family indices) are retained to
// keep Vulkan objects alive or for future use even when not read directly.
#[cfg(feature = "vulkan")]
#[allow(dead_code)]
pub struct VulkanContext {
    /// Vulkan entry point.
    entry: ash::Entry,
    /// Vulkan instance.
    instance: ash::Instance,
    /// Physical device.
    physical_device: vk::PhysicalDevice,
    /// Logical device.
    device: ash::Device,
    /// Graphics queue.
    graphics_queue: vk::Queue,
    /// Graphics queue family index.
    graphics_queue_family: u32,
    /// Transfer queue (may be same as graphics).
    transfer_queue: vk::Queue,
    /// Transfer queue family index.
    transfer_queue_family: u32,
    /// Compute queue (may be same as graphics).
    compute_queue: vk::Queue,
    /// Compute queue family index.
    compute_queue_family: u32,
    /// Command pool for graphics operations.
    graphics_command_pool: vk::CommandPool,
    /// Command pool for transfer operations.
    transfer_command_pool: vk::CommandPool,
    /// Adapter info.
    adapter_info: GpuAdapterInfo,
    /// Vulkan capabilities.
    caps: VulkanCaps,
    /// Debug messenger (if validation enabled).
    debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
    /// Debug utils extension loader.
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    /// Instance extensions that were actually enabled.
    enabled_instance_extensions: Vec<String>,
    /// Instance layers that were actually enabled.
    enabled_layers: Vec<String>,
    /// Device extensions that were actually enabled.
    enabled_device_extensions: Vec<String>,
    /// Serializes host access to the device's queues.
    ///
    /// `vkDeviceWaitIdle` (and `vkQueueSubmit` / `vkQueueWaitIdle`) require
    /// host access to the queues to be externally synchronized. The context
    /// is `Send + Sync`, so the safe [`Self::wait_idle`] takes this lock;
    /// callers submitting through the raw queue handles should hold
    /// [`Self::lock_queues`] too.
    queue_lock: parking_lot::Mutex<()>,
}

/// Owns a `VkInstance` (and its debug messenger) until context construction
/// succeeds, so every early return destroys them instead of leaking.
#[cfg(feature = "vulkan")]
struct InstanceGuard {
    instance: ash::Instance,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
    armed: bool,
}

#[cfg(feature = "vulkan")]
impl Drop for InstanceGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // SAFETY: the handles were created by us, are not shared, and any
        // device created from the instance has already been destroyed (the
        // device guard is declared later and therefore dropped first).
        unsafe {
            if let (Some(debug_utils), Some(messenger)) = (&self.debug_utils, self.debug_messenger)
            {
                debug_utils.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Owns a `VkDevice` and its command pools until context construction
/// succeeds.
#[cfg(feature = "vulkan")]
struct DeviceGuard {
    device: ash::Device,
    command_pools: Vec<vk::CommandPool>,
    armed: bool,
}

#[cfg(feature = "vulkan")]
impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // SAFETY: the device and pools were created by us and nothing else
        // references them yet.
        unsafe {
            for pool in self.command_pools.drain(..) {
                self.device.destroy_command_pool(pool, None);
            }
            self.device.destroy_device(None);
        }
    }
}

/// Collect the names from a list of Vulkan extension properties.
#[cfg(feature = "vulkan")]
fn extension_names(props: &[vk::ExtensionProperties]) -> Vec<String> {
    props
        .iter()
        .map(|p| parse_device_name(&p.extension_name))
        .collect()
}

#[cfg(feature = "vulkan")]
impl VulkanContext {
    /// Create a new Vulkan context with default configuration.
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if the Vulkan loader, a mandatory
    /// extension, a suitable physical device or the logical device is
    /// unavailable, and [`GpuError::ResourceCreation`] if a command pool cannot
    /// be created.
    pub fn new() -> GpuResult<Self> {
        Self::with_config(VulkanContextConfig::default())
    }

    /// Create a new Vulkan context with custom configuration.
    ///
    /// Layers and window-system extensions are enabled only when the loader
    /// (and the selected device) report them; extensions listed explicitly
    /// in `config` are mandatory. On any failure every Vulkan object created
    /// so far is destroyed before the error is returned.
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if the Vulkan loader, a mandatory
    /// extension, a suitable physical device or the logical device is
    /// unavailable, and [`GpuError::ResourceCreation`] if a command pool cannot
    /// be created.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "public constructor takes the config by value (builder-style, like Skia's GrContextOptions); changing to a reference would break callers"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "Vulkan bring-up is one linear sequence (loader, instance, debug messenger, physical device, queues, device); splitting it would thread many intermediate handles through helpers"
    )]
    pub fn with_config(config: VulkanContextConfig) -> GpuResult<Self> {
        unsafe {
            // Load Vulkan
            let entry = ash::Entry::load()
                .map_err(|e| GpuError::DeviceCreation(format!("Failed to load Vulkan: {e:?}")))?;

            // Create instance
            let app_name = to_cstring("application name", &config.app_name)?;
            let engine_name = c"skia-rs";

            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .application_version(config.app_version.to_vk_version())
                .engine_name(engine_name)
                .engine_version(vk::make_api_version(0, 0, 1, 0))
                .api_version(config.min_vulkan_version.to_vk_version());

            // What does this loader actually offer? Requesting an absent
            // layer or extension fails instance creation outright
            // (ERROR_LAYER_NOT_PRESENT / ERROR_EXTENSION_NOT_PRESENT).
            let available_layers: Vec<String> = entry
                .enumerate_instance_layer_properties()
                .unwrap_or_default()
                .iter()
                .map(|p| parse_device_name(&p.layer_name))
                .collect();
            let available_instance_extensions = extension_names(
                &entry
                    .enumerate_instance_extension_properties(None)
                    .map_err(|e| {
                        GpuError::DeviceCreation(format!(
                            "Failed to enumerate instance extensions: {e:?}"
                        ))
                    })?,
            );

            let mut optional_instance_extensions: Vec<&str> = REQUIRED_INSTANCE_EXTENSIONS.to_vec();
            let mut optional_layers: Vec<&str> = Vec::new();
            if config.enable_validation {
                optional_instance_extensions.push(DEBUG_UTILS_EXTENSION);
                optional_layers.push(VALIDATION_LAYER);
            }

            let enabled_instance_extensions = select_available(
                "instance extension",
                &optional_instance_extensions,
                &config.instance_extensions,
                &available_instance_extensions,
            )?;
            let enabled_layers = select_available::<&str>(
                "instance layer",
                &optional_layers,
                &[],
                &available_layers,
            )?;

            let extensions: Vec<CString> = enabled_instance_extensions
                .iter()
                .map(|s| to_cstring("instance extension", s))
                .collect::<GpuResult<_>>()?;
            let extension_ptrs: Vec<*const std::ffi::c_char> =
                extensions.iter().map(|s| s.as_ptr()).collect();

            let layers: Vec<CString> = enabled_layers
                .iter()
                .map(|s| to_cstring("instance layer", s))
                .collect::<GpuResult<_>>()?;
            let layer_ptrs: Vec<*const std::ffi::c_char> =
                layers.iter().map(|s| s.as_ptr()).collect();

            let create_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(&extension_ptrs)
                .enabled_layer_names(&layer_ptrs);

            let instance = entry.create_instance(&create_info, None).map_err(|e| {
                GpuError::DeviceCreation(format!("Failed to create Vulkan instance: {e:?}"))
            })?;

            // From here on every early return must destroy the instance.
            let mut instance_guard = InstanceGuard {
                instance: instance.clone(),
                debug_utils: None,
                debug_messenger: None,
                armed: true,
            };

            // Set up debug messenger (only if the extension was enabled).
            if enabled_instance_extensions
                .iter()
                .any(|e| e == DEBUG_UTILS_EXTENSION)
            {
                let debug_utils = ash::ext::debug_utils::Instance::new(&entry, &instance);

                let debug_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(
                        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                    )
                    .message_type(
                        vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                            | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                            | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                    )
                    .pfn_user_callback(Some(vulkan_debug_callback));

                instance_guard.debug_messenger = debug_utils
                    .create_debug_utils_messenger(&debug_info, None)
                    .ok();
                instance_guard.debug_utils = Some(debug_utils);
            }

            // Select physical device
            let physical_devices = instance.enumerate_physical_devices().map_err(|e| {
                GpuError::DeviceCreation(format!("Failed to enumerate devices: {e:?}"))
            })?;

            if physical_devices.is_empty() {
                return Err(GpuError::DeviceCreation("No Vulkan devices found".into()));
            }

            // Score and select best device. A device that lacks one of the
            // caller's mandatory device extensions, or whose own API version
            // is below the configured minimum, is not a candidate. (The
            // instance version only bounds what the *loader* offers; each
            // device reports its own, possibly lower, version.)
            let mut best: Option<(vk::PhysicalDevice, Vec<String>)> = None;
            let mut best_score = 0i32;

            for pdevice in physical_devices {
                let props = instance.get_physical_device_properties(pdevice);
                let score = Self::score_device(&instance, pdevice, &props, config.prefer_discrete);
                if score <= best_score {
                    continue;
                }
                if !VulkanVersion::from_vk_version(props.api_version)
                    .meets(&config.min_vulkan_version)
                {
                    continue;
                }
                let available = extension_names(
                    &instance
                        .enumerate_device_extension_properties(pdevice)
                        .unwrap_or_default(),
                );
                let Ok(enabled) = select_available(
                    "device extension",
                    REQUIRED_DEVICE_EXTENSIONS,
                    &config.device_extensions,
                    &available,
                ) else {
                    continue;
                };
                best_score = score;
                best = Some((pdevice, enabled));
            }

            let (physical_device, enabled_device_extensions) = best.ok_or_else(|| {
                GpuError::DeviceCreation("No suitable Vulkan device found".into())
            })?;

            let device_props = instance.get_physical_device_properties(physical_device);
            let device_features = instance.get_physical_device_features(physical_device);

            // Find queue families
            let queue_families =
                instance.get_physical_device_queue_family_properties(physical_device);

            let mut graphics_family = None;
            let mut transfer_family = None;
            let mut compute_family = None;

            // Vulkan reports queue family counts as u32, so indices always fit.
            for (i, family) in (0u32..).zip(queue_families.iter()) {
                if family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                    graphics_family = Some(i);
                }
                if family.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    && !family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                {
                    transfer_family = Some(i);
                }
                if family.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                {
                    compute_family = Some(i);
                }
            }

            let graphics_queue_family = graphics_family
                .ok_or_else(|| GpuError::DeviceCreation("No graphics queue family found".into()))?;

            // Fall back to graphics queue for transfer/compute if dedicated not available
            let transfer_queue_family = transfer_family.unwrap_or(graphics_queue_family);
            let compute_queue_family = compute_family.unwrap_or(graphics_queue_family);

            // Create logical device
            let queue_priorities = [1.0f32];
            let mut unique_families = vec![graphics_queue_family];
            if transfer_queue_family != graphics_queue_family {
                unique_families.push(transfer_queue_family);
            }
            if compute_queue_family != graphics_queue_family
                && compute_queue_family != transfer_queue_family
            {
                unique_families.push(compute_queue_family);
            }

            let queue_create_infos: Vec<_> = unique_families
                .iter()
                .map(|&family| {
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(family)
                        .queue_priorities(&queue_priorities)
                })
                .collect();

            let device_extensions: Vec<CString> = enabled_device_extensions
                .iter()
                .map(|s| to_cstring("device extension", s))
                .collect::<GpuResult<_>>()?;

            let device_extension_ptrs: Vec<*const std::ffi::c_char> =
                device_extensions.iter().map(|s| s.as_ptr()).collect();

            let device_create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_create_infos)
                .enabled_extension_names(&device_extension_ptrs)
                .enabled_features(&device_features);

            let device = instance
                .create_device(physical_device, &device_create_info, None)
                .map_err(|e| GpuError::DeviceCreation(format!("Failed to create device: {e:?}")))?;

            // From here on every early return must destroy the device (and
            // any command pool created on it) before the instance.
            let mut device_guard = DeviceGuard {
                device: device.clone(),
                command_pools: Vec::new(),
                armed: true,
            };

            // Get queues
            let graphics_queue = device.get_device_queue(graphics_queue_family, 0);
            let transfer_queue = device.get_device_queue(transfer_queue_family, 0);
            let compute_queue = device.get_device_queue(compute_queue_family, 0);

            // Create command pools
            let graphics_pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(graphics_queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

            let graphics_command_pool = device
                .create_command_pool(&graphics_pool_info, None)
                .map_err(|e| {
                    GpuError::ResourceCreation(format!("Failed to create command pool: {e:?}"))
                })?;
            device_guard.command_pools.push(graphics_command_pool);

            let transfer_pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(transfer_queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

            let transfer_command_pool = device
                .create_command_pool(&transfer_pool_info, None)
                .map_err(|e| {
                    GpuError::ResourceCreation(format!("Failed to create command pool: {e:?}"))
                })?;
            device_guard.command_pools.push(transfer_command_pool);

            // Build adapter info.
            //
            // `device_props.device_name` is a fixed-size, NUL-terminated
            // `[c_char; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]` array owned by the
            // props struct. We must NOT build a `CString` from it: that would
            // take ownership of borrowed stack memory and free it on drop
            // (undefined behavior). Instead, borrow the bytes up to the first
            // NUL via `CStr::from_bytes_until_nul` — no ownership, no free.
            let device_name = parse_device_name(&device_props.device_name);

            let adapter_info = GpuAdapterInfo {
                name: device_name,
                vendor: format!("{:04x}", device_props.vendor_id),
                backend: GpuBackendType::Vulkan,
                device_type: match device_props.device_type {
                    vk::PhysicalDeviceType::INTEGRATED_GPU => GpuDeviceType::Integrated,
                    vk::PhysicalDeviceType::DISCRETE_GPU => GpuDeviceType::Discrete,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => GpuDeviceType::Virtual,
                    vk::PhysicalDeviceType::CPU => GpuDeviceType::Cpu,
                    _ => GpuDeviceType::Unknown,
                },
            };

            // Build capabilities
            let limits = device_props.limits;
            let caps = VulkanCaps {
                base: GpuCaps {
                    max_texture_size: limits.max_image_dimension2_d,
                    max_render_target_size: limits
                        .max_framebuffer_width
                        .min(limits.max_framebuffer_height),
                    msaa_support: true,
                    max_msaa_samples: Self::get_max_sample_count(
                        limits.framebuffer_color_sample_counts,
                    ),
                    compute_support: true,
                    instancing_support: true,
                },
                vulkan_version: Some(VulkanVersion::from_vk_version(device_props.api_version)),
                max_push_constant_size: limits.max_push_constants_size,
                max_bound_descriptor_sets: limits.max_bound_descriptor_sets,
                max_per_stage_descriptor_samplers: limits.max_per_stage_descriptor_samplers,
                max_per_stage_descriptor_uniform_buffers: limits
                    .max_per_stage_descriptor_uniform_buffers,
                max_per_stage_descriptor_storage_buffers: limits
                    .max_per_stage_descriptor_storage_buffers,
                max_per_stage_descriptor_sampled_images: limits
                    .max_per_stage_descriptor_sampled_images,
                max_per_stage_descriptor_storage_images: limits
                    .max_per_stage_descriptor_storage_images,
                max_per_stage_resources: limits.max_per_stage_resources,
                max_descriptor_set_samplers: limits.max_descriptor_set_samplers,
                max_descriptor_set_uniform_buffers: limits.max_descriptor_set_uniform_buffers,
                max_descriptor_set_storage_buffers: limits.max_descriptor_set_storage_buffers,
                max_framebuffer_width: limits.max_framebuffer_width,
                max_framebuffer_height: limits.max_framebuffer_height,
                max_framebuffer_layers: limits.max_framebuffer_layers,
                max_viewports: limits.max_viewports,
                geometry_shader: device_features.geometry_shader != 0,
                tessellation_shader: device_features.tessellation_shader != 0,
                multi_draw_indirect: device_features.multi_draw_indirect != 0,
                draw_indirect_first_instance: device_features.draw_indirect_first_instance != 0,
                depth_clamp: device_features.depth_clamp != 0,
                depth_bias_clamp: device_features.depth_bias_clamp != 0,
                fill_mode_non_solid: device_features.fill_mode_non_solid != 0,
                wide_lines: device_features.wide_lines != 0,
                large_points: device_features.large_points != 0,
                alpha_to_one: device_features.alpha_to_one != 0,
                multi_viewport: device_features.multi_viewport != 0,
                sampler_anisotropy: device_features.sampler_anisotropy != 0,
                texture_compression_etc2: device_features.texture_compression_etc2 != 0,
                texture_compression_astc_ldr: device_features.texture_compression_astc_ldr != 0,
                texture_compression_bc: device_features.texture_compression_bc != 0,
            };

            // Success: ownership of every handle passes to `Self` (whose
            // `Drop` destroys them), so defuse the guards.
            device_guard.armed = false;
            instance_guard.armed = false;
            let debug_messenger = instance_guard.debug_messenger;
            let debug_utils = instance_guard.debug_utils.take();

            Ok(Self {
                entry,
                instance,
                physical_device,
                device,
                graphics_queue,
                graphics_queue_family,
                transfer_queue,
                transfer_queue_family,
                compute_queue,
                compute_queue_family,
                graphics_command_pool,
                transfer_command_pool,
                adapter_info,
                caps,
                debug_messenger,
                debug_utils,
                enabled_instance_extensions,
                enabled_layers,
                enabled_device_extensions,
                queue_lock: parking_lot::Mutex::new(()),
            })
        }
    }

    /// Score a physical device for selection.
    unsafe fn score_device(
        instance: &ash::Instance,
        device: vk::PhysicalDevice,
        props: &vk::PhysicalDeviceProperties,
        prefer_discrete: bool,
    ) -> i32 {
        let mut score = 0i32;

        // Prefer discrete GPUs
        match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => {
                score += if prefer_discrete { 1000 } else { 500 };
            }
            vk::PhysicalDeviceType::INTEGRATED_GPU => {
                score += if prefer_discrete { 500 } else { 1000 };
            }
            vk::PhysicalDeviceType::VIRTUAL_GPU => {
                score += 100;
            }
            vk::PhysicalDeviceType::CPU => {
                score += 10;
            }
            _ => {}
        }

        // Check for graphics queue
        // SAFETY: device is valid and instance is valid
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(device) };
        let has_graphics = queue_families
            .iter()
            .any(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS));

        if !has_graphics {
            return -1; // Not suitable
        }

        // Bonus for higher max texture size. u32::MAX / 1024 always fits in
        // an i32, but saturate anyway so the score can never overflow.
        score = score.saturating_add(
            i32::try_from(props.limits.max_image_dimension2_d / 1024).unwrap_or(i32::MAX),
        );

        score
    }

    /// Get maximum sample count from sample count flags.
    const fn get_max_sample_count(flags: vk::SampleCountFlags) -> u32 {
        if flags.contains(vk::SampleCountFlags::TYPE_64) {
            64
        } else if flags.contains(vk::SampleCountFlags::TYPE_32) {
            32
        } else if flags.contains(vk::SampleCountFlags::TYPE_16) {
            16
        } else if flags.contains(vk::SampleCountFlags::TYPE_8) {
            8
        } else if flags.contains(vk::SampleCountFlags::TYPE_4) {
            4
        } else if flags.contains(vk::SampleCountFlags::TYPE_2) {
            2
        } else {
            1
        }
    }

    /// Get the Vulkan device.
    #[must_use]
    pub const fn device(&self) -> &ash::Device {
        &self.device
    }

    /// Get the physical device.
    #[must_use]
    pub const fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    /// Get the Vulkan instance.
    #[must_use]
    pub const fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    /// Lock host access to the device's queues.
    ///
    /// Vulkan requires queue access (`vkQueueSubmit`, `vkQueueWaitIdle`,
    /// `vkDeviceWaitIdle`, ...) to be externally synchronized. Hold the
    /// returned guard while using the raw handles from
    /// [`Self::graphics_queue`], [`Self::transfer_queue`] or
    /// [`Self::compute_queue`]; [`Self::wait_idle`] takes the same lock.
    pub fn lock_queues(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.queue_lock.lock()
    }

    /// Get the graphics queue.
    #[must_use]
    pub const fn graphics_queue(&self) -> vk::Queue {
        self.graphics_queue
    }

    /// Get the graphics queue family index.
    #[must_use]
    pub const fn graphics_queue_family(&self) -> u32 {
        self.graphics_queue_family
    }

    /// Get the transfer queue.
    #[must_use]
    pub const fn transfer_queue(&self) -> vk::Queue {
        self.transfer_queue
    }

    /// Get the compute queue.
    #[must_use]
    pub const fn compute_queue(&self) -> vk::Queue {
        self.compute_queue
    }

    /// Get the graphics command pool.
    #[must_use]
    pub const fn graphics_command_pool(&self) -> vk::CommandPool {
        self.graphics_command_pool
    }

    /// Get Vulkan-specific capabilities.
    #[must_use]
    pub const fn vulkan_caps(&self) -> &VulkanCaps {
        &self.caps
    }

    /// Instance extensions that were actually enabled (a subset of
    /// [`REQUIRED_INSTANCE_EXTENSIONS`] plus the configured extras).
    #[must_use]
    pub fn enabled_instance_extensions(&self) -> &[String] {
        &self.enabled_instance_extensions
    }

    /// Instance layers that were actually enabled (the validation layer, if
    /// requested and installed).
    #[must_use]
    pub fn enabled_layers(&self) -> &[String] {
        &self.enabled_layers
    }

    /// Device extensions that were actually enabled.
    #[must_use]
    pub fn enabled_device_extensions(&self) -> &[String] {
        &self.enabled_device_extensions
    }

    /// True if `VK_KHR_swapchain` was enabled on the device, i.e. the
    /// context can present to a surface.
    #[must_use]
    pub fn supports_swapchain(&self) -> bool {
        self.enabled_device_extensions
            .iter()
            .any(|e| e == "VK_KHR_swapchain")
    }

    /// Query format features.
    #[must_use]
    pub fn query_format_features(&self, format: TextureFormat) -> VulkanFormatFeatures {
        unsafe {
            let vk_format = texture_format_to_vk(format);
            let props = self
                .instance
                .get_physical_device_format_properties(self.physical_device, vk_format);

            let optimal = props.optimal_tiling_features;

            VulkanFormatFeatures {
                sampled: optimal.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
                storage: optimal.contains(vk::FormatFeatureFlags::STORAGE_IMAGE),
                color_attachment: optimal.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT),
                color_attachment_blend: optimal
                    .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND),
                depth_stencil_attachment: optimal
                    .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
                blit_src: optimal.contains(vk::FormatFeatureFlags::BLIT_SRC),
                blit_dst: optimal.contains(vk::FormatFeatureFlags::BLIT_DST),
                sampled_filter_linear: optimal
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
                transfer_src: optimal.contains(vk::FormatFeatureFlags::TRANSFER_SRC),
                transfer_dst: optimal.contains(vk::FormatFeatureFlags::TRANSFER_DST),
            }
        }
    }

    /// Wait for device idle.
    ///
    /// # Errors
    /// Returns [`GpuError::OperationFailed`] if `vkDeviceWaitIdle` fails (for
    /// example because the device was lost).
    pub fn wait_idle(&self) -> GpuResult<()> {
        let _queues = self.queue_lock.lock();
        // SAFETY: `vkDeviceWaitIdle` requires external synchronization of
        // every queue of the device; `queue_lock` serializes it with other
        // `wait_idle` calls and with callers holding `lock_queues`.
        unsafe {
            self.device
                .device_wait_idle()
                .map_err(|e| GpuError::OperationFailed(format!("Wait idle failed: {e:?}")))
        }
    }
}

#[cfg(feature = "vulkan")]
impl GpuContext for VulkanContext {
    fn backend_type(&self) -> GpuBackendType {
        GpuBackendType::Vulkan
    }

    fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.adapter_info
    }

    fn flush(&self) {
        // Vulkan doesn't have an explicit flush
    }

    fn submit_and_wait(&self) {
        let _ = self.wait_idle();
    }

    fn is_valid(&self) -> bool {
        true
    }
}

/// Build a Vulkan-backed [`crate::wgpu_backend::WgpuContext`].
///
/// Constructs a standalone `wgpu::Instance` restricted to `Backends::VULKAN`
/// and requests an adapter + device through it. wgpu creates its own
/// `VkInstance` / `VkDevice` internally — this does *not* share state with
/// the `ash::Instance` inside [`VulkanContext`]. The two Vulkan worlds live
/// side-by-side; use ash for driver-direct work, use the returned context
/// for the command-buffer / pipeline-descriptor replay path.
///
/// # Errors
/// Returns `Err(GpuError::DeviceCreation)` on systems without a usable
/// Vulkan loader (missing ICD, no physical device, etc.).
#[cfg(all(feature = "vulkan", feature = "wgpu-backend"))]
///
/// # Errors
/// Returns [`GpuError::DeviceCreation`] if wgpu finds no Vulkan adapter or
/// cannot create a device on it.
pub fn new_vulkan_wgpu_context() -> GpuResult<crate::wgpu_backend::WgpuContext> {
    crate::wgpu_backend::WgpuContext::new_with_backends_blocking(wgpu::Backends::VULKAN)
}

#[cfg(all(feature = "vulkan", feature = "wgpu-backend"))]
impl VulkanContext {
    /// Create a [`crate::wgpu_backend::WgpuExecutor`] routed through wgpu's
    /// Vulkan backend.
    ///
    /// The returned `(WgpuContext, WgpuExecutor)` pair is independent of
    /// this `VulkanContext` — the caller gets a fresh wgpu-managed Vulkan
    /// device that can consume `CommandBuffer` and `RenderPipelineDescriptor`.
    /// The existing ash handles on `self` remain valid for any caller-driven
    /// native work.
    ///
    /// # Errors
    /// Returns [`GpuError::DeviceCreation`] if wgpu finds no Vulkan adapter or
    /// cannot create a device on it.
    pub fn new_wgpu_executor(
        &self,
    ) -> GpuResult<(
        crate::wgpu_backend::WgpuContext,
        crate::wgpu_backend::WgpuExecutor,
    )> {
        let ctx = new_vulkan_wgpu_context()?;
        let executor = crate::wgpu_backend::WgpuExecutor::new(&ctx);
        Ok((ctx, executor))
    }
}

#[cfg(feature = "vulkan")]
impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();

            self.device
                .destroy_command_pool(self.graphics_command_pool, None);
            self.device
                .destroy_command_pool(self.transfer_command_pool, None);

            self.device.destroy_device(None);

            if let (Some(debug_utils), Some(messenger)) = (&self.debug_utils, self.debug_messenger)
            {
                debug_utils.destroy_debug_utils_messenger(messenger, None);
            }

            self.instance.destroy_instance(None);
        }
    }
}

/// Vulkan debug callback.
#[cfg(feature = "vulkan")]
unsafe extern "system" fn vulkan_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    // SAFETY: p_callback_data is guaranteed to be valid by the Vulkan spec
    let callback_data = unsafe { *p_callback_data };
    let message = if callback_data.p_message.is_null() {
        std::borrow::Cow::from("")
    } else {
        // SAFETY: p_message is a valid C string when not null
        unsafe { std::ffi::CStr::from_ptr(callback_data.p_message).to_string_lossy() }
    };

    let severity = match message_severity {
        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR => "ERROR",
        vk::DebugUtilsMessageSeverityFlagsEXT::WARNING => "WARNING",
        vk::DebugUtilsMessageSeverityFlagsEXT::INFO => "INFO",
        _ => "VERBOSE",
    };

    let msg_type = match message_type {
        vk::DebugUtilsMessageTypeFlagsEXT::GENERAL => "GENERAL",
        vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION => "VALIDATION",
        vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE => "PERFORMANCE",
        _ => "UNKNOWN",
    };

    eprintln!("[Vulkan {severity} {msg_type}] {message}");

    vk::FALSE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_device_name_no_ownership_ub() {
        // Regression for the CString::from_raw UB: parsing must read the
        // NUL-terminated array by borrow and never free it. Build a padded
        // fixed-size array like Vulkan's device_name field.
        let mut arr = [0 as std::os::raw::c_char; 256];
        for (i, b) in b"NVIDIA RTX".iter().enumerate() {
            arr[i] = std::os::raw::c_char::from_ne_bytes([*b]);
        }
        // Trailing bytes after the NUL are garbage and must be ignored.
        arr[64] = std::os::raw::c_char::from_ne_bytes(*b"X");
        assert_eq!(parse_device_name(&arr), "NVIDIA RTX");

        // An all-zero array parses to an empty string, not a panic.
        let zeros = [0 as std::os::raw::c_char; 8];
        assert_eq!(parse_device_name(&zeros), "");

        // An array with no NUL at all does not panic (returns default).
        let no_nul = [std::os::raw::c_char::from_ne_bytes(*b"A"); 4];
        assert_eq!(parse_device_name(&no_nul), "");
    }

    #[test]
    fn test_to_cstring_rejects_interior_nul() {
        // Regression: `CString::new(..).unwrap()` panicked on an interior NUL
        // in a caller-supplied application / extension name.
        assert_eq!(
            to_cstring("application name", "skia-rs")
                .unwrap()
                .as_bytes(),
            b"skia-rs"
        );
        match to_cstring("application name", "bad\0name") {
            Err(GpuError::DeviceCreation(msg)) => assert!(msg.contains("interior NUL")),
            other => panic!("expected DeviceCreation error, got {other:?}"),
        }
    }

    #[test]
    fn test_select_available_optional_vs_required() {
        let available = vec![
            "VK_KHR_surface".to_string(),
            "VK_KHR_wayland_surface".to_string(),
            "VK_EXT_custom".to_string(),
        ];
        // Optional names that are absent (xcb, the validation layer) are
        // skipped instead of failing instance creation.
        let enabled = select_available(
            "instance extension",
            &[
                "VK_KHR_surface",
                "VK_KHR_xcb_surface",
                "VK_KHR_wayland_surface",
            ],
            &["VK_EXT_custom".to_string(), "VK_KHR_surface".to_string()],
            &available,
        )
        .unwrap();
        assert_eq!(
            enabled,
            vec!["VK_KHR_surface", "VK_KHR_wayland_surface", "VK_EXT_custom"],
            "present names only, in order, without duplicates"
        );

        let none = select_available::<&str>("instance layer", &[VALIDATION_LAYER], &[], &[]);
        assert_eq!(none.unwrap(), Vec::<String>::new());

        // A caller-required name that is missing is a clean error.
        match select_available("device extension", &[], &["VK_KHR_missing"], &available) {
            Err(GpuError::DeviceCreation(msg)) => assert!(msg.contains("VK_KHR_missing")),
            other => panic!("expected DeviceCreation error, got {other:?}"),
        }
    }

    /// `wait_idle` is safe and the context is `Sync`, so concurrent calls
    /// must be serialized (`vkDeviceWaitIdle` needs external queue sync).
    /// Skips when no Vulkan device is available.
    #[cfg(feature = "vulkan")]
    #[test]
    fn test_concurrent_wait_idle_is_serialized() {
        let _device_lock = crate::device_test::lock();
        let Ok(ctx) = VulkanContext::new() else {
            eprintln!("skipping: no Vulkan device");
            return;
        };
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..16 {
                        assert!(ctx.wait_idle().is_ok());
                    }
                });
            }
        });
        // While a caller holds the queue lock, `wait_idle` cannot run.
        let guard = ctx.lock_queues();
        assert!(ctx.queue_lock.try_lock().is_none());
        drop(guard);
        assert!(ctx.wait_idle().is_ok());
    }

    /// Creating a real context must either succeed -- with only extensions
    /// and layers the loader actually offers -- or fail cleanly; and it must
    /// be repeatable (the error paths destroy what they created).
    #[cfg(feature = "vulkan")]
    #[test]
    fn test_vulkan_context_creation_is_clean_and_repeatable() {
        let _device_lock = crate::device_test::lock();
        for _ in 0..3 {
            let config = VulkanContextConfig {
                enable_validation: true,
                ..Default::default()
            };
            match VulkanContext::with_config(config) {
                Ok(ctx) => {
                    assert_eq!(ctx.backend_type(), GpuBackendType::Vulkan);
                    assert!(ctx.vulkan_caps().base.max_texture_size > 0);
                    for ext in ctx.enabled_device_extensions() {
                        assert!(REQUIRED_DEVICE_EXTENSIONS.contains(&ext.as_str()));
                    }
                    assert_eq!(
                        ctx.supports_swapchain(),
                        !ctx.enabled_device_extensions().is_empty()
                    );
                    for layer in ctx.enabled_layers() {
                        assert_eq!(layer, VALIDATION_LAYER);
                    }
                    assert!(ctx.wait_idle().is_ok());
                }
                Err(e @ (GpuError::DeviceCreation(_) | GpuError::ResourceCreation(_))) => {
                    // No loader / no device on this host.
                    crate::device_test::skip(&format!(
                        "no native Vulkan device is available ({e})"
                    ));
                }
                Err(other) => panic!("unexpected error kind: {other:?}"),
            }

            // A mandatory extension that cannot exist must fail without
            // panicking or leaking the instance.
            let config = VulkanContextConfig {
                instance_extensions: vec!["VK_SKIA_RS_does_not_exist".to_string()],
                ..Default::default()
            };
            assert!(matches!(
                VulkanContext::with_config(config),
                Err(GpuError::DeviceCreation(_))
            ));
            // A mandatory *device* extension that cannot exist fails after
            // the instance (and, with validation on, the debug messenger)
            // has been created: no device qualifies, so this is the case
            // that actually runs `InstanceGuard::drop`. The two cases above
            // return before `vkCreateInstance`. Repeating it three times
            // (and creating a real context in between) would crash or fail
            // on a double destroy.
            let config = VulkanContextConfig {
                enable_validation: true,
                device_extensions: vec!["VK_SKIA_RS_does_not_exist".to_string()],
                ..Default::default()
            };
            match VulkanContext::with_config(config) {
                Err(GpuError::DeviceCreation(msg)) => {
                    // With a loader present the failure is the device
                    // selection; without one it is the loader itself.
                    assert!(
                        msg.contains("No suitable Vulkan device")
                            || msg.contains("No Vulkan devices")
                            || msg.contains("Failed to"),
                        "unexpected message: {msg}"
                    );
                }
                Err(other) => panic!("unexpected error kind: {other:?}"),
                Ok(_) => panic!("a device cannot support a made-up extension"),
            }
            // Likewise a minimum version no device has: every device is
            // skipped after the instance exists.
            let config = VulkanContextConfig {
                min_vulkan_version: VulkanVersion::new(1, 99, 0),
                ..Default::default()
            };
            assert!(matches!(
                VulkanContext::with_config(config),
                Err(GpuError::DeviceCreation(_))
            ));
            let config = VulkanContextConfig {
                app_name: "nul\0inside".to_string(),
                ..Default::default()
            };
            assert!(matches!(
                VulkanContext::with_config(config),
                Err(GpuError::DeviceCreation(_))
            ));
        }
    }

    #[test]
    fn test_vulkan_version_meets_minimum() {
        // Regression: `min_vulkan_version` was only passed to the instance;
        // a device reporting a lower version was still selected.
        let v = VulkanVersion::new;
        assert!(VulkanVersion::V1_1.meets(&VulkanVersion::V1_1));
        assert!(VulkanVersion::V1_3.meets(&VulkanVersion::V1_1));
        assert!(!VulkanVersion::V1_0.meets(&VulkanVersion::V1_1));
        assert!(!VulkanVersion::V1_2.meets(&VulkanVersion::V1_3));
        assert!(v(2, 0, 0).meets(&VulkanVersion::V1_3));
        assert!(!VulkanVersion::V1_3.meets(&v(2, 0, 0)));
        // The patch (header revision) is not part of the requirement.
        assert!(v(1, 2, 0).meets(&v(1, 2, 198)));
        assert!(v(1, 2, 300).meets(&v(1, 2, 0)));
    }

    /// The device's own API version, not the instance's, gates selection.
    #[cfg(feature = "vulkan")]
    #[test]
    fn test_vulkan_context_respects_min_version_per_device() {
        let _device_lock = crate::device_test::lock();
        let ctx = match VulkanContext::new() {
            Ok(ctx) => ctx,
            Err(e) => {
                crate::device_test::skip(&format!("no native Vulkan device is available ({e})"));
                return;
            }
        };
        let device_version = ctx.vulkan_caps().vulkan_version.expect("reported");
        assert!(device_version.meets(&VulkanVersion::V1_1));
        drop(ctx);
        // One minor version above what the best device offers: either
        // another device qualifies (and then reports at least that version)
        // or creation fails cleanly.
        let wanted = VulkanVersion::new(device_version.major, device_version.minor + 1, 0);
        let config = VulkanContextConfig {
            min_vulkan_version: wanted,
            ..Default::default()
        };
        match VulkanContext::with_config(config) {
            Ok(ctx) => assert!(
                ctx.vulkan_caps()
                    .vulkan_version
                    .expect("reported")
                    .meets(&wanted)
            ),
            Err(GpuError::DeviceCreation(_)) => {}
            Err(other) => panic!("unexpected error kind: {other:?}"),
        }
    }

    #[test]
    fn test_vulkan_version() {
        let v = VulkanVersion::new(1, 2, 3);
        assert_eq!(v.major, 1);
        assert_eq!(v.minor, 2);
        assert_eq!(v.patch, 3);
        assert_eq!(format!("{v}"), "1.2.3");
    }

    #[test]
    fn test_vulkan_config() {
        let config = VulkanContextConfig::default();
        assert_eq!(config.app_name, "skia-rs");
        assert_eq!(config.min_vulkan_version, VulkanVersion::V1_1);
    }

    #[test]
    fn test_vulkan_caps_default() {
        let caps = VulkanCaps::default();
        assert_eq!(caps.base.max_texture_size, 0);
    }

    #[test]
    fn test_format_features_default() {
        let features = VulkanFormatFeatures::default();
        assert!(!features.sampled);
        assert!(!features.storage);
    }

    /// The wgpu-routed Vulkan executor, end to end.
    ///
    /// If wgpu cannot enumerate a Vulkan adapter on this host the test skips
    /// (constructor must then fail cleanly with `DeviceCreation`). If an
    /// adapter *is* present, device creation must succeed -- it used to fail
    /// on adapters that cannot satisfy the full WebGPU default limits, and
    /// the old test accepted that failure -- report the right backend, and
    /// actually render: clear a surface through the executor and read the
    /// pixels back.
    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn test_vulkan_wgpu_executor_renders_when_adapter_present() {
        use crate::wgpu_backend::{WgpuContext, WgpuExecutor};
        use crate::{CommandBuffer, GpuSurface, GpuSurfaceProps};
        let _device_lock = crate::device_test::lock();

        if !WgpuContext::adapter_available(wgpu::Backends::VULKAN) {
            crate::device_test::skip("wgpu finds no Vulkan adapter on this host");
            assert!(matches!(
                new_vulkan_wgpu_context(),
                Err(GpuError::DeviceCreation(_))
            ));
            return;
        }
        let ctx = new_vulkan_wgpu_context()
            .expect("Vulkan adapter present, device creation must succeed");
        assert_eq!(ctx.backend_type(), GpuBackendType::Vulkan);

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
