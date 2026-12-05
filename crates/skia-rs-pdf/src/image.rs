//! PDF image embedding support.
//!
//! This module provides image embedding for PDF documents, including:
//! - JPEG images (`DCTDecode`, pass-through)
//! - PNG/other images (`FlateDecode` compression)
//! - Image masks and soft masks
//! - Color space handling

use crate::document::PdfError;
use std::io::Write;

/// Image color space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfColorSpace {
    /// Grayscale.
    DeviceGray,
    /// RGB.
    DeviceRGB,
    /// CMYK.
    DeviceCMYK,
    /// Indexed (palette).
    ///
    /// [`PdfImage`] carries no palette, so an image tagged `Indexed` cannot
    /// be written as a real `[/Indexed base hival lookup]` colour space; the
    /// writer emits its one-byte samples as `/DeviceGray` instead (a bare
    /// `/Indexed` name is not a valid colour space).
    Indexed,
}

impl PdfColorSpace {
    /// Get PDF name.
    #[must_use]
    pub const fn pdf_name(&self) -> &'static str {
        match self {
            Self::DeviceGray => "DeviceGray",
            Self::DeviceRGB => "DeviceRGB",
            Self::DeviceCMYK => "DeviceCMYK",
            Self::Indexed => "Indexed",
        }
    }

    /// Get number of components.
    #[must_use]
    pub const fn components(&self) -> u8 {
        match self {
            Self::DeviceGray | Self::Indexed => 1,
            Self::DeviceRGB => 3,
            Self::DeviceCMYK => 4,
        }
    }
}

/// Image filter (compression).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfImageFilter {
    /// No compression.
    None,
    /// Flate (zlib) compression.
    FlateDecode,
    /// DCT (JPEG) compression.
    DCTDecode,
    /// Run-length encoding.
    RunLengthDecode,
    /// ASCII85 encoding.
    ASCII85Decode,
}

impl PdfImageFilter {
    /// Get PDF filter name.
    #[must_use]
    pub const fn pdf_name(&self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::FlateDecode => Some("FlateDecode"),
            Self::DCTDecode => Some("DCTDecode"),
            Self::RunLengthDecode => Some("RunLengthDecode"),
            Self::ASCII85Decode => Some("ASCII85Decode"),
        }
    }
}

/// A PDF image `XObject`.
#[derive(Debug, Clone)]
pub struct PdfImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Bits per component.
    pub bits_per_component: u8,
    /// Color space.
    pub color_space: PdfColorSpace,
    /// Compression filter.
    pub filter: PdfImageFilter,
    /// Image data (raw or compressed).
    pub data: Vec<u8>,
    /// Soft mask (alpha channel) image ID.
    pub soft_mask_id: Option<u32>,
    /// Object ID (assigned when writing).
    pub object_id: Option<u32>,
    /// Whether this is a mask.
    pub is_mask: bool,
    /// Interpolation.
    pub interpolate: bool,
}

/// Byte length of a `width` x `height` raster with `channels` bytes per
/// pixel, or `None` if it does not fit in `usize`.
fn raster_len(width: u32, height: u32, channels: usize) -> Option<usize> {
    usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(channels)
}

/// Validate the dimensions and buffer length for a fallible constructor.
fn check_raster(width: u32, height: u32, channels: usize, len: usize) -> Result<(), PdfError> {
    if width == 0 || height == 0 {
        return Err(PdfError::Unsupported(format!(
            "image dimensions must be non-zero, got {width}x{height}"
        )));
    }
    match raster_len(width, height, channels) {
        Some(expected) if expected == len => Ok(()),
        Some(expected) => Err(PdfError::Unsupported(format!(
            "image data is {len} bytes, expected {expected} for {width}x{height}x{channels}"
        ))),
        None => Err(PdfError::Unsupported(format!(
            "image dimensions {width}x{height} overflow the addressable size"
        ))),
    }
}

impl PdfImage {
    /// Create a new image from raw RGB data.
    ///
    /// A zero-sized image (`width == 0` or `height == 0` with empty data)
    /// is accepted for backwards compatibility but is never painted — see
    /// [`is_zero_sized`](Self::is_zero_sized). Prefer
    /// [`try_from_rgb`](Self::try_from_rgb), which rejects it.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != width * height * 3` (computed without
    /// overflow).
    #[must_use]
    pub fn from_rgb(width: u32, height: u32, data: &[u8]) -> Self {
        assert_eq!(Some(data.len()), raster_len(width, height, 3));

        // Compress with flate
        let compressed = compress_flate(data);

        Self {
            width,
            height,
            bits_per_component: 8,
            color_space: PdfColorSpace::DeviceRGB,
            filter: PdfImageFilter::FlateDecode,
            data: compressed,
            soft_mask_id: None,
            object_id: None,
            is_mask: false,
            interpolate: true,
        }
    }

    /// Fallible variant of [`from_rgb`](Self::from_rgb).
    ///
    /// # Errors
    ///
    /// Returns [`PdfError::Unsupported`] if either dimension is zero, the
    /// pixel count overflows, or `data.len() != width * height * 3`.
    pub fn try_from_rgb(width: u32, height: u32, data: &[u8]) -> Result<Self, PdfError> {
        check_raster(width, height, 3, data.len())?;
        Ok(Self::from_rgb(width, height, data))
    }

    /// Create a new image from raw RGBA data.
    ///
    /// Returns the colour image and its alpha (soft-mask) image. Zero-sized
    /// input is accepted but never painted; prefer
    /// [`try_from_rgba`](Self::try_from_rgba), which rejects it.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != width * height * 4` (computed without
    /// overflow).
    #[must_use]
    pub fn from_rgba(width: u32, height: u32, data: &[u8]) -> (Self, Self) {
        assert_eq!(Some(data.len()), raster_len(width, height, 4));

        // Separate RGB and alpha
        let pixels = data.len() / 4;
        let mut rgb = Vec::with_capacity(pixels * 3);
        let mut alpha = Vec::with_capacity(pixels);

        for chunk in data.as_chunks::<4>().0 {
            rgb.extend_from_slice(&chunk[..3]);
            alpha.push(chunk[3]);
        }

        // Compress both
        let rgb_compressed = compress_flate(&rgb);
        let alpha_compressed = compress_flate(&alpha);

        let image = Self {
            width,
            height,
            bits_per_component: 8,
            color_space: PdfColorSpace::DeviceRGB,
            filter: PdfImageFilter::FlateDecode,
            data: rgb_compressed,
            soft_mask_id: None, // Will be set later
            object_id: None,
            is_mask: false,
            interpolate: true,
        };

        let mask = Self {
            width,
            height,
            bits_per_component: 8,
            color_space: PdfColorSpace::DeviceGray,
            filter: PdfImageFilter::FlateDecode,
            data: alpha_compressed,
            soft_mask_id: None,
            object_id: None,
            is_mask: true,
            interpolate: true,
        };

        (image, mask)
    }

    /// Fallible variant of [`from_rgba`](Self::from_rgba).
    ///
    /// # Errors
    ///
    /// Returns [`PdfError::Unsupported`] if either dimension is zero, the
    /// pixel count overflows, or `data.len() != width * height * 4`.
    pub fn try_from_rgba(width: u32, height: u32, data: &[u8]) -> Result<(Self, Self), PdfError> {
        check_raster(width, height, 4, data.len())?;
        Ok(Self::from_rgba(width, height, data))
    }

    /// Create a new image from grayscale data.
    ///
    /// Zero-sized input is accepted but never painted; prefer
    /// [`try_from_grayscale`](Self::try_from_grayscale), which rejects it.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != width * height` (computed without
    /// overflow).
    #[must_use]
    pub fn from_grayscale(width: u32, height: u32, data: &[u8]) -> Self {
        assert_eq!(Some(data.len()), raster_len(width, height, 1));

        let compressed = compress_flate(data);

        Self {
            width,
            height,
            bits_per_component: 8,
            color_space: PdfColorSpace::DeviceGray,
            filter: PdfImageFilter::FlateDecode,
            data: compressed,
            soft_mask_id: None,
            object_id: None,
            is_mask: false,
            interpolate: true,
        }
    }

    /// Fallible variant of [`from_grayscale`](Self::from_grayscale).
    ///
    /// # Errors
    ///
    /// Returns [`PdfError::Unsupported`] if either dimension is zero, the
    /// pixel count overflows, or `data.len() != width * height`.
    pub fn try_from_grayscale(width: u32, height: u32, data: &[u8]) -> Result<Self, PdfError> {
        check_raster(width, height, 1, data.len())?;
        Ok(Self::from_grayscale(width, height, data))
    }

    /// Create an image from JPEG data (pass-through, no re-encoding).
    ///
    /// The colour space and — when the JPEG's frame header can be read —
    /// the pixel dimensions are taken from the JPEG itself; `width` and
    /// `height` are only used as a fallback when no frame header is found,
    /// so a caller-supplied size can never disagree with the embedded data.
    ///
    /// CMYK JPEGs carrying an Adobe APP14 marker (the kind Photoshop and
    /// most print tools write) store inverted samples; the image dictionary
    /// then gets `/Decode [1 0 1 0 1 0 1 0]` so they render correctly.
    ///
    /// The data is embedded as given; use
    /// [`try_from_jpeg`](Self::try_from_jpeg) to refuse JPEGs `/DCTDecode`
    /// cannot read (lossless, hierarchical, arithmetic-coded or 12-bit),
    /// which PDF/A validation also reports.
    #[must_use]
    pub fn from_jpeg(width: u32, height: u32, jpeg_data: Vec<u8>) -> Self {
        let info = scan_jpeg(&jpeg_data);
        let (width, height) = match info.dimensions {
            Some((w, h)) if w > 0 && h > 0 => (w, h),
            _ => (width, height),
        };

        Self {
            width,
            height,
            bits_per_component: 8,
            color_space: info.color_space,
            filter: PdfImageFilter::DCTDecode,
            data: jpeg_data,
            soft_mask_id: None,
            object_id: None,
            is_mask: false,
            interpolate: true,
        }
    }

    /// Fallible variant of [`from_jpeg`](Self::from_jpeg): the data must be
    /// a JPEG stream `/DCTDecode` can read, i.e. start with the SOI marker
    /// and carry a frame header (SOF) declaring non-zero dimensions before
    /// its first scan, for an 8-bit baseline, extended sequential or
    /// progressive frame (SOF0, SOF1 or SOF2, the frames Skia passes
    /// through). The dimensions and colour space are taken from that
    /// header.
    ///
    /// # Errors
    ///
    /// Returns [`PdfError::Unsupported`] if `jpeg_data` is not a JPEG, or is
    /// a lossless, hierarchical, arithmetic-coded or 12-bit one.
    pub fn try_from_jpeg(jpeg_data: Vec<u8>) -> Result<Self, PdfError> {
        if !is_baseline_readable_jpeg(&jpeg_data) {
            return Err(PdfError::Unsupported(
                "data is not a JPEG /DCTDecode can read (no SOI marker, no frame \
                 header, or not an 8-bit baseline, extended or progressive frame)"
                    .to_string(),
            ));
        }
        Ok(Self::from_jpeg(0, 0, jpeg_data))
    }

    /// Whether the image has a zero width or height.
    ///
    /// Such an image has no valid PDF representation (`/Width 0` is not a
    /// legal image dictionary), so [`crate::PdfCanvas::draw_image`] ignores
    /// it and [`crate::PdfDocument::write_to`] never references it.
    #[must_use]
    pub const fn is_zero_sized(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Set the soft mask.
    ///
    /// `mask_id` is the mask image's *index* in the owning
    /// [`PdfImageManager`] (as returned by
    /// [`PdfImageManager::add_rgba`]); [`crate::PdfDocument::write_to`]
    /// translates it to the mask's real object id. An index that names no
    /// image is dropped at write time rather than emitted as a dangling
    /// reference.
    pub const fn set_soft_mask(&mut self, mask_id: u32) {
        self.soft_mask_id = Some(mask_id);
    }

    /// Generate the image `XObject` PDF dictionary.
    ///
    /// [`soft_mask_id`](Self::soft_mask_id) is written verbatim as the
    /// object number of the `/SMask` reference, so callers serialising an
    /// image by hand must have resolved it to a real object id first.
    #[must_use]
    pub fn to_pdf_xobject(&self, id: u32) -> Vec<u8> {
        let mut output = Vec::new();

        // Object header
        write!(output, "{id} 0 obj\n<<\n").unwrap();
        writeln!(output, "/Type /XObject").unwrap();
        writeln!(output, "/Subtype /Image").unwrap();
        writeln!(output, "/Width {}", self.width).unwrap();
        writeln!(output, "/Height {}", self.height).unwrap();
        writeln!(output, "/BitsPerComponent {}", self.bits_per_component).unwrap();

        // Masks are always gray; a palette-less `Indexed` image is written
        // as its one-byte-per-sample gray equivalent (see `PdfColorSpace`).
        if self.is_mask || self.color_space == PdfColorSpace::Indexed {
            writeln!(output, "/ColorSpace /DeviceGray").unwrap();
        } else {
            writeln!(output, "/ColorSpace /{}", self.color_space.pdf_name()).unwrap();
        }

        // Adobe-marker CMYK JPEGs store inverted samples.
        if self.filter == PdfImageFilter::DCTDecode
            && self.color_space == PdfColorSpace::DeviceCMYK
            && !self.is_mask
            && scan_jpeg(&self.data).adobe_marker
        {
            writeln!(output, "/Decode [1 0 1 0 1 0 1 0]").unwrap();
        }

        if let Some(filter_name) = self.filter.pdf_name() {
            writeln!(output, "/Filter /{filter_name}").unwrap();
        }

        if let Some(mask_id) = self.soft_mask_id {
            writeln!(output, "/SMask {mask_id} 0 R").unwrap();
        }

        if self.interpolate {
            writeln!(output, "/Interpolate true").unwrap();
        }

        writeln!(output, "/Length {}", self.data.len()).unwrap();
        write!(output, ">>\nstream\n").unwrap();
        output.extend_from_slice(&self.data);
        write!(output, "\nendstream\nendobj\n").unwrap();

        output
    }
}

/// Compress data using flate (zlib).
fn compress_flate(data: &[u8]) -> Vec<u8> {
    use std::io::Write;

    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(data).unwrap();
    encoder.finish().unwrap()
}

/// True if `data` starts with the JPEG SOI marker (`FF D8`) and its first
/// frame header (SOF), before the first scan, declares non-zero dimensions
/// and a frame `/DCTDecode` readers support: 8-bit baseline, extended
/// sequential or progressive Huffman-coded (SOF0, SOF1, SOF2), the frames
/// Skia passes through (`SkGetJpegInfo`). Lossless, hierarchical,
/// arithmetic-coded and 12-bit frames are not.
pub(crate) fn is_baseline_readable_jpeg(data: &[u8]) -> bool {
    let info = scan_jpeg(data);
    data.starts_with(&[0xFF, 0xD8])
        && matches!(info.dimensions, Some((w, h)) if w > 0 && h > 0)
        && matches!(info.frame, Some((0xC0..=0xC2, 8)))
}

/// What the JPEG header says about the image.
struct JpegInfo {
    /// Colour space implied by the frame's component count.
    color_space: PdfColorSpace,
    /// `(width, height)` from the frame header, if one was found.
    dimensions: Option<(u32, u32)>,
    /// `(SOF marker, sample precision in bits)` of the frame header, if
    /// one was found.
    frame: Option<(u8, u8)>,
    /// Whether an Adobe APP14 segment is present.
    adobe_marker: bool,
}

/// Walk the JPEG marker segments up to the first scan, collecting the
/// frame header (SOF) and whether an Adobe APP14 marker is present.
fn scan_jpeg(data: &[u8]) -> JpegInfo {
    let mut info = JpegInfo {
        color_space: PdfColorSpace::DeviceRGB,
        dimensions: None,
        frame: None,
        adobe_marker: false,
    };

    let mut i = 0;
    while i + 1 < data.len() {
        if data[i] != 0xFF || data[i + 1] == 0x00 || data[i + 1] == 0xFF {
            i += 1;
            continue;
        }
        let marker = data[i + 1];

        // Start of scan / end of image: no more header segments follow.
        if marker == 0xDA || marker == 0xD9 {
            break;
        }

        // SOF markers (0xC0-0xCF except 0xC4, 0xC8, 0xCC). Layout after the
        // marker: length(2) precision(1) height(2) width(2) components(1).
        let is_sof =
            (0xC0..=0xCF).contains(&marker) && marker != 0xC4 && marker != 0xC8 && marker != 0xCC;
        if is_sof && info.dimensions.is_none() && i + 9 < data.len() {
            let height = u32::from(u16::from_be_bytes([data[i + 5], data[i + 6]]));
            let width = u32::from(u16::from_be_bytes([data[i + 7], data[i + 8]]));
            info.dimensions = Some((width, height));
            info.frame = Some((marker, data[i + 4]));
            info.color_space = match data[i + 9] {
                1 => PdfColorSpace::DeviceGray,
                4 => PdfColorSpace::DeviceCMYK,
                _ => PdfColorSpace::DeviceRGB,
            };
        }

        // APP14 "Adobe" segment.
        if marker == 0xEE && data.get(i + 4..i + 9) == Some(b"Adobe".as_slice()) {
            info.adobe_marker = true;
        }

        // Standalone markers (SOI, RSTn, TEM) carry no length field.
        let standalone = marker == 0xD8 || marker == 0x01 || (0xD0..=0xD7).contains(&marker);
        if !standalone && i + 3 < data.len() {
            let length = usize::from(u16::from_be_bytes([data[i + 2], data[i + 3]]));
            i += 2 + length;
        } else {
            i += 2;
        }
    }

    info
}

/// Image manager for PDF documents.
#[derive(Debug, Default)]
pub struct PdfImageManager {
    /// Registered images.
    images: Vec<PdfImage>,
}

impl PdfImageManager {
    /// Create a new image manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an RGB image.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != width * height * 3`.
    pub fn add_rgb(&mut self, width: u32, height: u32, data: &[u8]) -> usize {
        let idx = self.images.len();
        self.images.push(PdfImage::from_rgb(width, height, data));
        idx
    }

    /// Add an RGBA image (returns image index and mask index).
    ///
    /// The returned image has its [`PdfImage::soft_mask_id`] populated with
    /// the mask's manager *index*. [`crate::PdfDocument::write_to`] resolves
    /// this index to the mask's final object id when serialising, so
    /// callers don't need to patch anything up post-hoc.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != width * height * 4`.
    pub fn add_rgba(&mut self, width: u32, height: u32, data: &[u8]) -> (usize, usize) {
        let (mut image, mask) = PdfImage::from_rgba(width, height, data);
        let mask_idx = self.images.len();
        self.images.push(mask);
        let image_idx = self.images.len();
        // Store the mask *index* here; the writer translates to object id.
        image.soft_mask_id = Some(u32::try_from(mask_idx).unwrap_or(u32::MAX));
        self.images.push(image);
        (image_idx, mask_idx)
    }

    /// Add a JPEG image.
    pub fn add_jpeg(&mut self, width: u32, height: u32, data: Vec<u8>) -> usize {
        let idx = self.images.len();
        self.images.push(PdfImage::from_jpeg(width, height, data));
        idx
    }

    /// Add a grayscale image.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != width * height`.
    pub fn add_grayscale(&mut self, width: u32, height: u32, data: &[u8]) -> usize {
        let idx = self.images.len();
        self.images
            .push(PdfImage::from_grayscale(width, height, data));
        idx
    }

    /// Get image by index.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&PdfImage> {
        self.images.get(index)
    }

    /// Get mutable image by index.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut PdfImage> {
        self.images.get_mut(index)
    }

    /// Get all images.
    #[must_use]
    pub fn images(&self) -> &[PdfImage] {
        &self.images
    }

    /// Get mutable images.
    pub fn images_mut(&mut self) -> &mut [PdfImage] {
        &mut self.images
    }

    /// Get number of images.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.images.len()
    }

    /// Check if empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.images.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_image_from_rgb() {
        let data = vec![255u8; 100 * 100 * 3]; // 100x100 white image
        let image = PdfImage::from_rgb(100, 100, &data);

        assert_eq!(image.width, 100);
        assert_eq!(image.height, 100);
        assert_eq!(image.color_space, PdfColorSpace::DeviceRGB);
        assert_eq!(image.filter, PdfImageFilter::FlateDecode);
    }

    #[test]
    fn test_image_from_rgba() {
        let data = vec![255u8; 50 * 50 * 4]; // 50x50 white opaque image
        let (image, mask) = PdfImage::from_rgba(50, 50, &data);

        assert_eq!(image.color_space, PdfColorSpace::DeviceRGB);
        assert_eq!(mask.color_space, PdfColorSpace::DeviceGray);
        assert!(mask.is_mask);
    }

    #[test]
    fn test_image_manager() {
        let mut manager = PdfImageManager::new();

        let data = vec![128u8; 10 * 10 * 3];
        let idx = manager.add_rgb(10, 10, &data);

        assert_eq!(idx, 0);
        assert_eq!(manager.len(), 1);
    }

    #[test]
    fn test_color_space_components() {
        assert_eq!(PdfColorSpace::DeviceGray.components(), 1);
        assert_eq!(PdfColorSpace::DeviceRGB.components(), 3);
        assert_eq!(PdfColorSpace::DeviceCMYK.components(), 4);
    }

    #[test]
    fn try_constructors_reject_zero_and_overflowing_dimensions() {
        assert!(PdfImage::try_from_rgb(0, 0, &[]).is_err());
        assert!(PdfImage::try_from_rgb(0, 5, &[]).is_err());
        assert!(PdfImage::try_from_rgba(0, 0, &[]).is_err());
        assert!(PdfImage::try_from_grayscale(3, 0, &[]).is_err());
        // 65536 * 65536 * 3 wraps to 0 in u32; it must not validate an
        // empty buffer.
        assert!(PdfImage::try_from_rgb(65_536, 65_536, &[]).is_err());
        assert!(PdfImage::try_from_rgba(65_536, 65_536, &[]).is_err());
        assert!(PdfImage::try_from_rgb(2, 2, &[0u8; 11]).is_err());
        assert!(PdfImage::try_from_rgb(2, 2, &[0u8; 12]).is_ok());
        assert!(PdfImage::try_from_rgba(2, 2, &[0u8; 16]).is_ok());
        assert!(PdfImage::try_from_grayscale(2, 2, &[0u8; 4]).is_ok());
    }

    #[test]
    #[should_panic(expected = "assertion")]
    fn from_rgb_does_not_accept_wrapped_length() {
        // In u32 arithmetic 65536 * 65536 * 3 == 0 == data.len().
        let _ = PdfImage::from_rgb(65_536, 65_536, &[]);
    }

    /// Minimal JPEG header: SOI, optional Adobe APP14, SOF0 with the given
    /// size and component count, then SOS.
    fn fake_jpeg(width: u16, height: u16, components: u8, adobe: bool) -> Vec<u8> {
        let mut j = vec![0xFF, 0xD8];
        if adobe {
            j.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]);
            j.extend_from_slice(b"Adobe");
            j.extend_from_slice(&[0, 100, 0, 0, 0, 0, 2]);
        }
        j.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 8]);
        j.extend_from_slice(&height.to_be_bytes());
        j.extend_from_slice(&width.to_be_bytes());
        j.push(components);
        j.extend_from_slice(&[0u8; 9]);
        j.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x02, 0xFF, 0xD9]);
        j
    }

    #[test]
    fn adobe_cmyk_jpeg_gets_inverted_decode() {
        let image = PdfImage::from_jpeg(7, 5, fake_jpeg(7, 5, 4, true));
        assert_eq!(image.color_space, PdfColorSpace::DeviceCMYK);
        let dict = String::from_utf8_lossy(&image.to_pdf_xobject(3)).into_owned();
        assert!(dict.contains("/ColorSpace /DeviceCMYK"), "{dict}");
        assert!(dict.contains("/Decode [1 0 1 0 1 0 1 0]"), "{dict}");

        // No Adobe marker, or not CMYK: no /Decode.
        let plain = PdfImage::from_jpeg(7, 5, fake_jpeg(7, 5, 4, false));
        assert!(!String::from_utf8_lossy(&plain.to_pdf_xobject(3)).contains("/Decode"));
        let rgb = PdfImage::from_jpeg(7, 5, fake_jpeg(7, 5, 3, true));
        assert_eq!(rgb.color_space, PdfColorSpace::DeviceRGB);
        assert!(!String::from_utf8_lossy(&rgb.to_pdf_xobject(3)).contains("/Decode"));
    }

    #[test]
    fn jpeg_dimensions_come_from_the_frame_header() {
        let image = PdfImage::from_jpeg(999, 999, fake_jpeg(7, 5, 1, false));
        assert_eq!((image.width, image.height), (7, 5));
        assert_eq!(image.color_space, PdfColorSpace::DeviceGray);
        // No frame header: the caller's size is kept.
        let image = PdfImage::from_jpeg(4, 6, vec![0xFF, 0xD8, 0xFF, 0xD9]);
        assert_eq!((image.width, image.height), (4, 6));
    }

    #[test]
    fn indexed_image_is_not_emitted_as_bare_name() {
        let mut image = PdfImage::from_grayscale(2, 2, &[0, 1, 2, 3]);
        image.color_space = PdfColorSpace::Indexed;
        let dict = String::from_utf8_lossy(&image.to_pdf_xobject(4)).into_owned();
        assert!(!dict.contains("/Indexed"), "{dict}");
        assert!(dict.contains("/ColorSpace /DeviceGray"), "{dict}");
    }

    #[test]
    fn test_add_rgba_links_soft_mask_index() {
        let mut m = PdfImageManager::new();
        let data = vec![0u8; 4 * 4 * 4];
        let (image_idx, mask_idx) = m.add_rgba(4, 4, &data);

        // The image stores the mask's *index* in soft_mask_id so that the
        // writer can translate it to the emitted object id.
        let image = m.get(image_idx).unwrap();
        assert_eq!(image.soft_mask_id, Some(u32::try_from(mask_idx).unwrap()));
        // Mask is a mask with gray colorspace.
        let mask = m.get(mask_idx).unwrap();
        assert!(mask.is_mask);
        assert_eq!(mask.color_space, PdfColorSpace::DeviceGray);
    }
}
