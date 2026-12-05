//! Codec trait and format-specific implementations.
//!
//! Codecs handle encoding and decoding of images in various formats.

use crate::Image;
use std::io::{Read, Write};
use thiserror::Error;

/// Errors that can occur during codec operations.
#[derive(Debug, Error)]
pub enum CodecError {
    /// I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid or corrupt data.
    #[error("invalid data: {0}")]
    InvalidData(String),
    /// Unsupported format or feature.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Encoding error.
    #[error("encoding error: {0}")]
    EncodingError(String),
    /// Decoding error.
    #[error("decoding error: {0}")]
    DecodingError(String),
}

/// Result type for codec operations.
pub type CodecResult<T> = Result<T, CodecError>;

/// Largest per-dimension pixel extent accepted from untrusted encoded
/// data, matching `SkCodec`'s guard against absurd sizes.
const MAX_DIM: usize = 1 << 24;
/// Largest total decoded-canvas byte size accepted from untrusted encoded
/// data. A format's individual dimensions can each be within [`MAX_DIM`]
/// yet still multiply out to tens of gigabytes, so this bounds the
/// product as well.
const MAX_CANVAS_BYTES: usize = 1 << 28; // 256 MiB
/// Largest cumulative decoded size accepted for all frames of one animated
/// image. Every frame is individually bounded by [`MAX_CANVAS_BYTES`], but
/// an animation keeps all of its frames alive at once, so the running total
/// needs its own ceiling.
#[cfg(feature = "gif")]
const MAX_ANIMATION_BYTES: usize = MAX_CANVAS_BYTES * 4; // 1 GiB

/// `gif` decode options shared by every GIF entry point: RGBA output, and
/// a per-frame memory limit equal to our own decode budget instead of the
/// crate's default 50 MB, which would reject valid frames that
/// [`check_decode_budget`] accepts (e.g. 4000x4000).
#[cfg(feature = "gif")]
fn gif_decode_options() -> gif::DecodeOptions {
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::RGBA);
    options.set_memory_limit(gif::MemoryLimit::Bytes(
        std::num::NonZeroU64::new(MAX_CANVAS_BYTES as u64).expect("budget is non-zero"),
    ));
    options
}

/// Validate header-declared dimensions against the shared decode budget and
/// return the size in bytes of the RGBA8888 canvas they describe.
///
/// Every decoder calls this *before* allocating anything sized from
/// untrusted header fields, so a few hostile header bytes cannot request a
/// multi-gigabyte allocation (which aborts the process rather than
/// returning an error).
fn check_decode_budget(format: &str, width: usize, height: usize) -> CodecResult<usize> {
    if width == 0 || height == 0 {
        return Err(CodecError::InvalidData(format!(
            "{format} image has zero width or height"
        )));
    }
    if width > MAX_DIM || height > MAX_DIM {
        return Err(CodecError::InvalidData(format!(
            "{format} dimensions {width}x{height} exceed the decode limit"
        )));
    }
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= MAX_CANVAS_BYTES)
        .ok_or_else(|| {
            CodecError::InvalidData(format!(
                "{format} image {width}x{height} exceeds the decode byte budget"
            ))
        })
}

/// Widen a header-declared `u32` dimension to `usize`, saturating so an
/// unrepresentable value is rejected by [`check_decode_budget`].
fn dim_from_u32(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// Returns true if an ISO-BMFF `ftyp` box (already verified to be at least
/// 12 bytes with the `ftyp` tag at offset 4) declares an AVIF brand, either
/// as its major brand or among its compatible brands.
///
/// `mif1` on its own is the generic HEIF brand — it is also the major brand
/// of HEIC files — so it only counts as AVIF when `avif`/`avis` is listed as
/// a compatible brand.
fn ftyp_declares_avif(data: &[u8]) -> bool {
    fn is_avif(brand: &[u8]) -> bool {
        brand == b"avif" || brand == b"avis"
    }
    if is_avif(&data[8..12]) {
        return true;
    }
    let box_len =
        dim_from_u32(u32::from_be_bytes([data[0], data[1], data[2], data[3]])).min(data.len());
    data.get(16..box_len)
        .is_some_and(|brands| brands.as_chunks::<4>().0.iter().any(|brand| is_avif(brand)))
}

/// Returns true if `data` starts with the signature of a camera RAW
/// container: a TIFF header (`II*\0` / `MM\0*`, which DNG, NEF, CR2, ARW,
/// PEF and most other RAW formats use), or one of the vendor-specific
/// signatures (Olympus ORF, Panasonic RW2, Canon CRW, Fujifilm RAF, Minolta
/// MRW, Sigma X3F).
///
/// A plain TIFF image shares the TIFF header; it is reported as RAW too and
/// then rejected by the RAW decoder, which is the only TIFF-based decoder
/// this crate has.
fn is_raw_container(data: &[u8]) -> bool {
    const SIGNATURES: [&[u8]; 10] = [
        b"II*\0",
        b"MM\0*",
        b"IIRO",
        b"IIRS",
        b"MMOR",
        b"IIU\0",
        b"II\x1A\0\0\0HEAPCCDR",
        b"FUJIFILMCCD-RAW",
        b"\0MRM",
        b"FOVb",
    ];
    SIGNATURES.iter().any(|sig| data.starts_with(sig))
}

/// Detected image format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    /// PNG format.
    Png,
    /// JPEG format.
    Jpeg,
    /// GIF format.
    Gif,
    /// WebP format.
    WebP,
    /// BMP format.
    Bmp,
    /// ICO format.
    Ico,
    /// WBMP format (Wireless Bitmap).
    Wbmp,
    /// AVIF format (AV1 Image File Format).
    Avif,
    /// Camera RAW format.
    Raw,
    /// Unknown format.
    Unknown,
}

impl ImageFormat {
    /// Detect format from magic bytes.
    #[must_use]
    pub fn from_magic(data: &[u8]) -> Self {
        // Every test below is a prefix comparison, so inputs shorter than a
        // signature simply fail to match it: there is no minimum length (a
        // 1x1 WBMP is five bytes).

        // PNG: 89 50 4E 47 0D 0A 1A 0A
        if data.starts_with(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
            return Self::Png;
        }

        // JPEG: FF D8 FF
        if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
            return Self::Jpeg;
        }

        // GIF: GIF87a or GIF89a
        if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
            return Self::Gif;
        }

        // WebP: RIFF....WEBP
        if data.len() >= 12 && data.starts_with(b"RIFF") && &data[8..12] == b"WEBP" {
            return Self::WebP;
        }

        // BMP: BM
        if data.starts_with(b"BM") {
            return Self::Bmp;
        }

        // ICO: 00 00 01 00
        if data.starts_with(&[0x00, 0x00, 0x01, 0x00]) {
            return Self::Ico;
        }

        // AVIF: ftyp box with 'avif' or 'avis' brand
        // HEIF/AVIF files start with ftyp box: size (4 bytes) + "ftyp" + brand
        if data.len() >= 12 && &data[4..8] == b"ftyp" && ftyp_declares_avif(data) {
            return Self::Avif;
        }

        // WBMP: Type 0, FixHeaderField 0, followed by width/height encoded
        // as WBMP multibyte integers (bit 7 = "more bytes follow"). Both
        // dimensions must be non-zero for a valid WBMP. The previous check
        // only accepted single-byte (< 128) dimensions and rejected any
        // image wider or taller than 127 pixels.
        if is_raw_container(data) {
            return Self::Raw;
        }

        if data.len() >= 4 && data[0] == 0 && data[1] == 0 {
            let mut offset = 2;
            if let (Some(width), Some(height)) = (
                read_wbmp_int(data, &mut offset),
                read_wbmp_int(data, &mut offset),
            ) && width > 0
                && height > 0
            {
                return Self::Wbmp;
            }
        }

        Self::Unknown
    }

    /// Get the typical file extension for this format.
    #[must_use]
    pub const fn extension(&self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Gif => "gif",
            Self::WebP => "webp",
            Self::Bmp => "bmp",
            Self::Ico => "ico",
            Self::Wbmp => "wbmp",
            Self::Avif => "avif",
            Self::Raw => "raw",
            Self::Unknown => "",
        }
    }

    /// Get the MIME type for this format.
    #[must_use]
    pub const fn mime_type(&self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Gif => "image/gif",
            Self::WebP => "image/webp",
            Self::Bmp => "image/bmp",
            Self::Ico => "image/x-icon",
            Self::Wbmp => "image/vnd.wap.wbmp",
            Self::Avif => "image/avif",
            Self::Raw => "image/x-raw",
            Self::Unknown => "application/octet-stream",
        }
    }
}

/// A codec that can decode images.
pub trait ImageDecoder: Send + Sync {
    /// Decode an image from a reader.
    ///
    /// # Errors
    /// Returns [`CodecError`] if the stream cannot be read or the data is
    /// not valid for this decoder's format.
    fn decode<R: Read>(&self, reader: R) -> CodecResult<Image>;

    /// Decode an image from bytes.
    ///
    /// # Errors
    /// Returns [`CodecError`] if `data` is not valid for this decoder's
    /// format.
    fn decode_bytes(&self, data: &[u8]) -> CodecResult<Image> {
        self.decode(std::io::Cursor::new(data))
    }

    /// Get the format this decoder handles.
    fn format(&self) -> ImageFormat;

    /// Check if this decoder can handle the given data.
    fn can_decode(&self, data: &[u8]) -> bool {
        ImageFormat::from_magic(data) == self.format()
    }
}

/// A codec that can encode images.
pub trait ImageEncoder: Send + Sync {
    /// Encode an image to a writer.
    ///
    /// # Errors
    /// Returns [`CodecError`] if the image cannot be encoded (e.g.
    /// unsupported color type) or the writer fails.
    fn encode<W: Write>(&self, image: &Image, writer: W) -> CodecResult<()>;

    /// Encode an image to bytes.
    ///
    /// # Errors
    /// Returns [`CodecError`] if the image cannot be encoded.
    fn encode_bytes(&self, image: &Image) -> CodecResult<Vec<u8>> {
        let mut buf = Vec::new();
        self.encode(image, &mut buf)?;
        Ok(buf)
    }

    /// Get the format this encoder produces.
    fn format(&self) -> ImageFormat;
}

/// Quality setting for lossy encoders.
#[derive(Debug, Clone, Copy)]
pub struct EncoderQuality(u8);

impl EncoderQuality {
    /// Create a quality setting (0-100).
    #[must_use]
    pub fn new(quality: u8) -> Self {
        Self(quality.min(100))
    }

    /// Get the quality value.
    #[must_use]
    pub const fn value(&self) -> u8 {
        self.0
    }

    /// Default quality (80).
    pub const DEFAULT: Self = Self(80);

    /// High quality (95).
    pub const HIGH: Self = Self(95);

    /// Low quality (50).
    pub const LOW: Self = Self(50);
}

impl Default for EncoderQuality {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A tightly packed, straight-alpha RGBA8888 copy of an image, ready to be
/// handed to an encoder.
struct EncodeSource {
    /// `width * height * 4` bytes, row-major, no row padding.
    rgba: Vec<u8>,
    /// Width in pixels (always non-zero).
    width: usize,
    /// Height in pixels (always non-zero).
    height: usize,
}

/// Build the [`EncodeSource`] for `image`.
///
/// Encoders must not interpret [`Image::peek_pixels`] directly: the image
/// may be BGRA, a non-32-bit color type (`Gray8`, `Alpha8`, `Rgb565`, F16,
/// ...), premultiplied, or carry padded rows (`row_bytes > width * bpp`).
/// Routing through [`Image::read_pixels`] normalizes all of that in one
/// place. Image formats store **straight** alpha (PNG 11.2.3, BMP V4 alpha
/// masks, WebP, AVIF) and JPEG discards alpha entirely, so premultiplied
/// sources are unpremultiplied here.
fn encode_source(image: &Image) -> CodecResult<EncodeSource> {
    let too_large = || CodecError::EncodingError("image too large to encode".into());
    let width = usize::try_from(image.width()).unwrap_or(0);
    let height = usize::try_from(image.height()).unwrap_or(0);
    if width == 0 || height == 0 {
        return Err(CodecError::EncodingError("image is empty".into()));
    }
    let row_bytes = width.checked_mul(4).ok_or_else(too_large)?;
    let size = row_bytes.checked_mul(height).ok_or_else(too_large)?;

    // Only Premul -> Unpremul needs an alpha conversion; every other alpha
    // type is passed through so only the color type is converted.
    let alpha_type = if image.alpha_type() == skia_rs_core::AlphaType::Premul {
        skia_rs_core::AlphaType::Unpremul
    } else {
        image.alpha_type()
    };
    let info = crate::ImageInfo::new(
        image.width(),
        image.height(),
        skia_rs_core::ColorType::Rgba8888,
        alpha_type,
    );

    let mut rgba = Vec::new();
    rgba.try_reserve_exact(size).map_err(|_| too_large())?;
    rgba.resize(size, 0);
    // `Image::read_pixels` covers every layout the core pixel converter
    // handles; the packed layouts it does not (`Rgb888x`, `Argb4444`,
    // `Rgba1010102`) are unpacked here.
    if !image.read_pixels(&info, &mut rgba, row_bytes, 0, 0)
        && !unpack_to_straight_rgba(image, width, height, &mut rgba)
    {
        return Err(CodecError::Unsupported(format!(
            "color type {:?} cannot be converted to RGBA8888 for encoding",
            image.color_type()
        )));
    }

    // An opaque image's alpha bytes are "don't care" (e.g. `Rgb888x`
    // padding); make them explicit so encoders that keep alpha write 255.
    if image.is_opaque() || !image.color_type().has_alpha() {
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
    }

    Ok(EncodeSource {
        rgba,
        width,
        height,
    })
}

/// Scale an `bits`-bit channel value to 8 bits with rounding
/// (`round(v * 255 / max)`).
fn scale_to_u8(value: u32, max: u32) -> u8 {
    u8::try_from((value * 255 + max / 2) / max).unwrap_or(255)
}

/// Undo premultiplication of one 8-bit channel (`round(c * 255 / a)`,
/// clamped); a zero alpha yields zero.
fn unpremul_u8(channel: u8, alpha: u8) -> u8 {
    if alpha == 0 {
        return 0;
    }
    let (c, a) = (u32::from(channel), u32::from(alpha));
    u8::try_from(((c * 255 + a / 2) / a).min(255)).unwrap_or(255)
}

/// Fill `rgba` (tightly packed, `width * height * 4` bytes) with the
/// straight-alpha RGBA8888 pixels of an image whose color type the core
/// pixel converter does not handle: `Rgb888x` (bytes R, G, B, padding),
/// `Argb4444` (little-endian `rrrr gggg bbbb aaaa`) and `Rgba1010102`
/// (little-endian, R in bits 0..10, G 10..20, B 20..30, A 30..32).
///
/// Returns `false` for any other color type or if the image's buffer is
/// shorter than its layout requires.
fn unpack_to_straight_rgba(image: &Image, width: usize, height: usize, rgba: &mut [u8]) -> bool {
    use skia_rs_core::ColorType;

    let color_type = image.color_type();
    if !matches!(
        color_type,
        ColorType::Rgb888x | ColorType::Argb4444 | ColorType::Rgba1010102
    ) {
        return false;
    }
    let Some(pixels) = image.peek_pixels() else {
        return false;
    };
    let bpp = color_type.bytes_per_pixel();
    let src_stride = image.row_bytes();
    let premul = image.alpha_type() == skia_rs_core::AlphaType::Premul;

    for (y, dst_row) in rgba.chunks_exact_mut(width * 4).take(height).enumerate() {
        let Some(src_row) = pixels.get(y * src_stride..y * src_stride + width * bpp) else {
            return false;
        };
        for (src, dst) in src_row
            .chunks_exact(bpp)
            .zip(dst_row.as_chunks_mut::<4>().0)
        {
            let mut px = match color_type {
                ColorType::Rgb888x => [src[0], src[1], src[2], 255],
                ColorType::Argb4444 => {
                    let v = u32::from(u16::from_le_bytes([src[0], src[1]]));
                    [
                        scale_to_u8((v >> 12) & 0xF, 15),
                        scale_to_u8((v >> 8) & 0xF, 15),
                        scale_to_u8((v >> 4) & 0xF, 15),
                        scale_to_u8(v & 0xF, 15),
                    ]
                }
                _ => {
                    let v = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
                    [
                        scale_to_u8(v & 0x3FF, 1023),
                        scale_to_u8((v >> 10) & 0x3FF, 1023),
                        scale_to_u8((v >> 20) & 0x3FF, 1023),
                        scale_to_u8((v >> 30) & 0x3, 3),
                    ]
                }
            };
            if premul && color_type != ColorType::Rgb888x {
                let a = px[3];
                px[0] = unpremul_u8(px[0], a);
                px[1] = unpremul_u8(px[1], a);
                px[2] = unpremul_u8(px[2], a);
            }
            *dst = px;
        }
    }
    true
}

/// Run a third-party decoder call, turning a panic inside it into a
/// [`CodecError::DecodingError`].
///
/// Some of the optional decoders' dependencies assert on malformed input
/// (`avif-parse` in builds with debug assertions) or index out of bounds
/// (`rawloader`); a hostile file must come back as an error, not unwind
/// through the caller.
///
/// This relies on unwinding: in a build with `panic = "abort"` a panic in
/// one of those dependencies still aborts the process. Applications that
/// decode untrusted AVIF or camera RAW data should not be built that way.
#[cfg(any(feature = "avif", feature = "raw"))]
fn catch_decoder_panic<T>(format: &str, call: impl FnOnce() -> CodecResult<T>) -> CodecResult<T> {
    // The closures only borrow the encoded bytes (or the decoded samples)
    // immutably and their partial results are dropped on unwind, so no
    // broken invariant can be observed afterwards.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).unwrap_or_else(|_| {
        Err(CodecError::DecodingError(format!(
            "{format} decoder panicked on malformed data"
        )))
    })
}

// =============================================================================
// Simple PNG Codec (stub - would use png crate for real implementation)
// =============================================================================

/// PNG decoder.
#[derive(Debug, Default)]
pub struct PngDecoder;

impl PngDecoder {
    /// Create a new PNG decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ImageDecoder for PngDecoder {
    #[cfg(feature = "png")]
    fn decode<R: Read>(&self, mut reader: R) -> CodecResult<Image> {
        // `png` needs a seekable, buffered source.
        let mut data = Vec::new();
        reader.read_to_end(&mut data).map_err(CodecError::Io)?;
        let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
        // The `png` crate defaults to `Transformations::IDENTITY`, which
        // hands back raw palette indices for PNG-8 and 16-bit-per-channel
        // samples for deep images — neither of which our RGBA8 pipeline can
        // consume. Enable EXPAND | STRIP_16 (the crate's
        // `normalize_to_color8`) so paletted images expand to RGB(A),
        // sub-8-bit grayscale expands to 8-bit, tRNS chunks expand to an
        // alpha channel, and 16-bit samples are stripped to 8-bit. This
        // matches SkPngCodec, which always decodes to an 8-bit destination.
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut png_reader = decoder
            .read_info()
            .map_err(|e| CodecError::DecodingError(e.to_string()))?;

        // Pull the iCCP profile bytes out of the PNG info before calling
        // next_frame (next_frame borrows the reader mutably). The `png`
        // crate stores the raw profile bytes in `Info::icc_profile`; we
        // feed them to `IccProfile::from_bytes` to build a real
        // ColorSpace, falling back to None if parsing fails.
        let icc_color_space = png_reader
            .info()
            .icc_profile
            .as_ref()
            .and_then(|bytes| skia_rs_core::IccProfile::from_bytes(bytes))
            .map(|profile| profile.color_space().clone());

        // Bound the header-declared size before allocating the output
        // buffer: IHDR width/height are attacker-controlled 31-bit fields.
        let (header_width, header_height) = png_reader.info().size();
        check_decode_budget(
            "PNG",
            dim_from_u32(header_width),
            dim_from_u32(header_height),
        )?;

        // `None` when the decoded size does not fit in memory.
        let buffer_size = png_reader
            .output_buffer_size()
            .ok_or_else(|| CodecError::DecodingError("PNG image is too large".into()))?;
        let mut buf = vec![0; buffer_size];
        let info = png_reader
            .next_frame(&mut buf)
            .map_err(|e| CodecError::DecodingError(e.to_string()))?;

        let width = i32::try_from(info.width)
            .map_err(|_| CodecError::InvalidData("PNG width exceeds i32 range".into()))?;
        let height = i32::try_from(info.height)
            .map_err(|_| CodecError::InvalidData("PNG height exceeds i32 range".into()))?;
        let width_usize = usize::try_from(info.width).unwrap_or(0);
        let height_usize = usize::try_from(info.height).unwrap_or(0);

        // Color types without an alpha channel (after EXPAND has folded any
        // tRNS chunk into one) decode to fully opaque pixels; report that so
        // `Image::is_opaque` is accurate, as SkPngCodec does.
        let alpha_type = match info.color_type {
            png::ColorType::Rgb | png::ColorType::Grayscale => skia_rs_core::AlphaType::Opaque,
            _ => skia_rs_core::AlphaType::Unpremul,
        };

        // Convert to RGBA if necessary
        let pixels = match info.color_type {
            png::ColorType::Rgba => buf[..info.buffer_size()].to_vec(),
            png::ColorType::Rgb => {
                let rgb = &buf[..info.buffer_size()];
                let mut rgba = Vec::with_capacity(width_usize * height_usize * 4);
                for chunk in rgb.chunks(3) {
                    rgba.push(chunk[0]);
                    rgba.push(chunk[1]);
                    rgba.push(chunk[2]);
                    rgba.push(255);
                }
                rgba
            }
            png::ColorType::GrayscaleAlpha => {
                let ga = &buf[..info.buffer_size()];
                let mut rgba = Vec::with_capacity(width_usize * height_usize * 4);
                for chunk in ga.chunks(2) {
                    rgba.push(chunk[0]);
                    rgba.push(chunk[0]);
                    rgba.push(chunk[0]);
                    rgba.push(chunk[1]);
                }
                rgba
            }
            png::ColorType::Grayscale => {
                let gray = &buf[..info.buffer_size()];
                let mut rgba = Vec::with_capacity(width_usize * height_usize * 4);
                for &g in gray {
                    rgba.push(g);
                    rgba.push(g);
                    rgba.push(g);
                    rgba.push(255);
                }
                rgba
            }
            png::ColorType::Indexed => {
                return Err(CodecError::Unsupported("Unsupported PNG color type".into()));
            }
        };

        let mut info =
            crate::ImageInfo::new(width, height, skia_rs_core::ColorType::Rgba8888, alpha_type);
        info.color_space = icc_color_space;

        Image::from_raster_data_owned(info, pixels, width_usize * 4)
            .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
    }

    #[cfg(not(feature = "png"))]
    fn decode<R: Read>(&self, _reader: R) -> CodecResult<Image> {
        Err(CodecError::Unsupported(
            "PNG decoding requires the 'png' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Png
    }
}

/// PNG encoder.
#[derive(Debug, Default)]
pub struct PngEncoder;

impl PngEncoder {
    /// Create a new PNG encoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ImageEncoder for PngEncoder {
    #[cfg(feature = "png")]
    fn encode<W: Write>(&self, image: &Image, writer: W) -> CodecResult<()> {
        let source = encode_source(image)?;
        let too_large = || CodecError::EncodingError("image too large for PNG".into());
        let mut encoder = png::Encoder::new(
            writer,
            u32::try_from(source.width).map_err(|_| too_large())?,
            u32::try_from(source.height).map_err(|_| too_large())?,
        );
        // An opaque image is written without an alpha channel (as
        // SkPngEncoder does), so that it decodes as opaque again.
        let opaque = image.is_opaque() || !image.color_type().has_alpha();
        encoder.set_color(if opaque {
            png::ColorType::Rgb
        } else {
            png::ColorType::Rgba
        });
        encoder.set_depth(png::BitDepth::Eight);

        let mut png_writer = encoder
            .write_header()
            .map_err(|e| CodecError::EncodingError(e.to_string()))?;

        if opaque {
            let rgb: Vec<u8> = source
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|px| [px[0], px[1], px[2]])
                .collect();
            png_writer.write_image_data(&rgb)
        } else {
            png_writer.write_image_data(&source.rgba)
        }
        .map_err(|e| CodecError::EncodingError(e.to_string()))?;

        Ok(())
    }

    #[cfg(not(feature = "png"))]
    fn encode<W: Write>(&self, _image: &Image, _writer: W) -> CodecResult<()> {
        Err(CodecError::Unsupported(
            "PNG encoding requires the 'png' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Png
    }
}

// =============================================================================
// JPEG Codec (stub)
// =============================================================================

/// JPEG decoder.
#[derive(Debug, Default)]
pub struct JpegDecoder;

impl JpegDecoder {
    /// Create a new JPEG decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ImageDecoder for JpegDecoder {
    #[cfg(feature = "jpeg-decode")]
    fn decode<R: Read>(&self, mut reader: R) -> CodecResult<Image> {
        let mut data = Vec::new();
        reader.read_to_end(&mut data).map_err(CodecError::Io)?;

        // Bound the SOF-declared size before the decoder allocates its
        // planes / progressive coefficient buffers from it (up to ~25 GB
        // for a 65535x65535 header). The dimensions come from our own
        // marker scan rather than `Decoder::info`, which panics on frames
        // with an unusual component count.
        let (header_width, header_height) = get_jpeg_dimensions(&data)?;
        let width_usize = usize::try_from(header_width).unwrap_or(0);
        let height_usize = usize::try_from(header_height).unwrap_or(0);
        let rgba_size = check_decode_budget("JPEG", width_usize, height_usize)?;

        let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(&data));
        decoder.set_max_decoding_buffer_size(MAX_CANVAS_BYTES);
        let pixels = decoder
            .decode()
            .map_err(|e| CodecError::DecodingError(e.to_string()))?;

        // JPEG ICC profiles arrive via APP2 markers; jpeg-decoder
        // re-assembles them and exposes a single contiguous byte slice.
        // Parse into a ColorSpace if present and well-formed.
        let icc_color_space = decoder
            .icc_profile()
            .and_then(|bytes| skia_rs_core::IccProfile::from_bytes(&bytes))
            .map(|profile| profile.color_space().clone());

        // Derive the sample layout from the decoded buffer itself: 3 bytes
        // per pixel is RGB24, 1 is L8. Anything else (L16, CMYK32) is not
        // supported, and a length that does not match the header is corrupt.
        let pixel_count = width_usize * height_usize;
        let mut rgba = Vec::with_capacity(rgba_size);
        if pixels.len() == pixel_count * 3 {
            for chunk in pixels.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
        } else if pixels.len() == pixel_count {
            for &g in &pixels {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        } else {
            return Err(CodecError::Unsupported(
                "Unsupported JPEG pixel format".into(),
            ));
        }

        let mut img_info = crate::ImageInfo::new(
            header_width,
            header_height,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Opaque,
        );
        img_info.color_space = icc_color_space;

        Image::from_raster_data_owned(img_info, rgba, width_usize * 4)
            .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
    }

    #[cfg(not(feature = "jpeg-decode"))]
    fn decode<R: Read>(&self, _reader: R) -> CodecResult<Image> {
        Err(CodecError::Unsupported(
            "JPEG decoding requires the 'jpeg-decode' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Jpeg
    }
}

/// JPEG encoder.
#[derive(Debug)]
pub struct JpegEncoder {
    quality: EncoderQuality,
}

impl JpegEncoder {
    /// Create a new JPEG encoder with default quality.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            quality: EncoderQuality::DEFAULT,
        }
    }

    /// Create a JPEG encoder with specified quality.
    #[must_use]
    pub const fn with_quality(quality: EncoderQuality) -> Self {
        Self { quality }
    }

    /// Get the quality setting.
    #[must_use]
    pub const fn quality(&self) -> EncoderQuality {
        self.quality
    }
}

impl Default for JpegEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageEncoder for JpegEncoder {
    #[cfg(feature = "jpeg-encode")]
    fn encode<W: Write>(&self, image: &Image, mut writer: W) -> CodecResult<()> {
        let jpeg_width = u16::try_from(image.width())
            .map_err(|_| CodecError::EncodingError("image width exceeds JPEG limit".into()))?;
        let jpeg_height = u16::try_from(image.height())
            .map_err(|_| CodecError::EncodingError("image height exceeds JPEG limit".into()))?;

        // JPEG discards alpha, so emit the *unpremultiplied* color:
        // `encode_source` has already converted to straight-alpha RGBA.
        let source = encode_source(image)?;
        let mut rgb = Vec::with_capacity(source.width * source.height * 3);
        for chunk in source.rgba.as_chunks::<4>().0 {
            rgb.extend_from_slice(&chunk[..3]);
        }

        let encoder = jpeg_encoder::Encoder::new(&mut writer, self.quality.value());
        encoder
            .encode(&rgb, jpeg_width, jpeg_height, jpeg_encoder::ColorType::Rgb)
            .map_err(|e| CodecError::EncodingError(e.to_string()))?;

        Ok(())
    }

    #[cfg(not(feature = "jpeg-encode"))]
    fn encode<W: Write>(&self, _image: &Image, _writer: W) -> CodecResult<()> {
        Err(CodecError::Unsupported(
            "JPEG encoding requires the 'jpeg-encode' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Jpeg
    }
}

// =============================================================================
// GIF Codec
// =============================================================================

/// GIF decoder.
#[derive(Debug, Default)]
pub struct GifDecoder;

impl GifDecoder {
    /// Create a new GIF decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Decode an animated GIF into all of its frames.
    ///
    /// The single-frame [`ImageDecoder::decode`] path returns only the
    /// first frame — convenient for static GIFs but loses every
    /// subsequent frame of an animation. `decode_animated` walks the
    /// full frame stream, preserving per-frame delay, disposal, and
    /// offset.
    ///
    /// Each frame's image is its own [`Image`] sized to the frame's
    /// local width/height (not the canvas). The `x_offset` / `y_offset`
    /// fields on [`crate::AnimationFrame`] place the frame inside the
    /// animation canvas; callers performing playback composite those
    /// frames onto the canvas according to the frame's
    /// [`crate::DisposalMethod`] and [`crate::BlendMethod`].
    ///
    /// GIF delays arrive in 10ms ticks (`Frame::delay`), which this
    /// converts to [`std::time::Duration`]. A zero delay is preserved
    /// as `Duration::ZERO` — downstream renderers typically clamp these
    /// to a minimum of 20ms to avoid CPU-pegging animations, but that
    /// policy belongs to the renderer, not the codec.
    ///
    /// # Errors
    /// Returns [`CodecError`] if `data` is not a valid GIF, contains no
    /// frames, or a frame image cannot be built.
    #[cfg(feature = "gif")]
    pub fn decode_animated(&self, data: &[u8]) -> CodecResult<crate::AnimatedImage> {
        Self::decode_animated_with_budget(data, MAX_ANIMATION_BYTES)
    }

    /// [`GifDecoder::decode_animated`] with an explicit ceiling on the
    /// cumulative decoded size of all frames, in bytes.
    #[cfg(feature = "gif")]
    fn decode_animated_with_budget(
        data: &[u8],
        max_total_bytes: usize,
    ) -> CodecResult<crate::AnimatedImage> {
        let mut decoder = gif_decode_options()
            .read_info(std::io::Cursor::new(data))
            .map_err(|e| CodecError::DecodingError(e.to_string()))?;

        // Logical-screen (canvas) dimensions. Individual frames may be
        // smaller and are positioned via their left/top offsets.
        let canvas_width = i32::from(decoder.width());
        let canvas_height = i32::from(decoder.height());

        // Every decoded frame stays alive in the returned animation, so
        // bound the running total as well as each frame: highly
        // compressible LZW data lets a small file declare an arbitrary
        // number of large frames.
        let mut total_bytes = 0usize;
        let mut frames = Vec::new();
        while let Some(frame) = decoder
            .read_next_frame()
            .map_err(|e| CodecError::DecodingError(e.to_string()))?
        {
            let frame_bytes = check_decode_budget(
                "GIF frame",
                usize::from(frame.width),
                usize::from(frame.height),
            )?;
            total_bytes = total_bytes.saturating_add(frame_bytes);
            if total_bytes > max_total_bytes {
                return Err(CodecError::InvalidData(
                    "GIF animation exceeds the decode byte budget".into(),
                ));
            }
            let width = i32::from(frame.width);
            let height = i32::from(frame.height);
            let info = crate::ImageInfo::new(
                width,
                height,
                skia_rs_core::ColorType::Rgba8888,
                skia_rs_core::AlphaType::Unpremul,
            );
            let image = Image::from_raster_data(&info, &frame.buffer, usize::from(frame.width) * 4)
                .ok_or_else(|| CodecError::DecodingError("Failed to build frame image".into()))?;

            frames.push(crate::AnimationFrame {
                image,
                delay: std::time::Duration::from_millis(u64::from(frame.delay) * 10),
                dispose: frame.dispose.into(),
                // GIF is palette/transparent-index only; it has no
                // "blend" concept, and every renderer treats frames as
                // alpha-blended over the canvas.
                blend: crate::BlendMethod::Over,
                x_offset: i32::from(frame.left),
                y_offset: i32::from(frame.top),
            });
        }

        if frames.is_empty() {
            return Err(CodecError::DecodingError("No frames in GIF".into()));
        }

        Ok(crate::AnimatedImage {
            loop_count: decoder.repeat().into(),
            frames,
            canvas_width,
            canvas_height,
        })
    }

    /// Stub for builds without the `gif` feature.
    ///
    /// # Errors
    ///
    /// Always returns [`CodecError::Unsupported`].
    #[cfg(not(feature = "gif"))]
    pub fn decode_animated(&self, _data: &[u8]) -> CodecResult<crate::AnimatedImage> {
        Err(CodecError::Unsupported(
            "GIF decoding requires the 'gif' feature".into(),
        ))
    }
}

impl ImageDecoder for GifDecoder {
    #[cfg(feature = "gif")]
    fn decode<R: Read>(&self, reader: R) -> CodecResult<Image> {
        let mut decoder = gif_decode_options()
            .read_info(reader)
            .map_err(|e| CodecError::DecodingError(e.to_string()))?;

        // Decode to the logical-screen canvas, not the (possibly smaller)
        // first frame. SkGifCodec always reports the logical-screen size as
        // the image dimensions and composites the first frame at its
        // left/top offset over a transparent canvas.
        let canvas_width = usize::from(decoder.width());
        let canvas_height = usize::from(decoder.height());

        // Reject absurd logical-screen sizes before allocating the canvas
        // buffer. The GIF header's width/height are attacker-controlled u16
        // fields (max 65535 each), so a tiny malicious file can otherwise
        // request a ~17GB allocation, aborting the process instead of
        // returning an error.
        let canvas_size = check_decode_budget("GIF", canvas_width, canvas_height)?;
        let canvas_stride = canvas_width * 4;

        let first_frame = decoder
            .read_next_frame()
            .map_err(|e| CodecError::DecodingError(e.to_string()))?
            .ok_or_else(|| CodecError::DecodingError("No frames in GIF".into()))?;

        let frame_width = usize::from(first_frame.width);
        let frame_height = usize::from(first_frame.height);
        let left = usize::from(first_frame.left);
        let top = usize::from(first_frame.top);

        // Transparent canvas; blit the frame into place, clipping any part
        // that falls outside the logical screen.
        let mut pixels = vec![0u8; canvas_size];
        for row in 0..frame_height {
            let dst_y = top + row;
            if dst_y >= canvas_height {
                break;
            }
            let copy_w = frame_width.min(canvas_width.saturating_sub(left));
            if copy_w == 0 {
                continue;
            }
            let src_off = row * frame_width * 4;
            let dst_off = dst_y * canvas_stride + left * 4;
            pixels[dst_off..dst_off + copy_w * 4]
                .copy_from_slice(&first_frame.buffer[src_off..src_off + copy_w * 4]);
        }

        let info = crate::ImageInfo::new(
            i32::try_from(canvas_width).unwrap_or(i32::MAX),
            i32::try_from(canvas_height).unwrap_or(i32::MAX),
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Unpremul,
        );

        Image::from_raster_data_owned(info, pixels, canvas_stride)
            .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
    }

    #[cfg(not(feature = "gif"))]
    fn decode<R: Read>(&self, _reader: R) -> CodecResult<Image> {
        Err(CodecError::Unsupported(
            "GIF decoding requires the 'gif' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Gif
    }
}

// =============================================================================
// WebP Codec
// =============================================================================

/// WebP decoder.
#[derive(Debug, Default)]
pub struct WebpDecoder;

impl WebpDecoder {
    /// Create a new WebP decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ImageDecoder for WebpDecoder {
    #[cfg(feature = "webp")]
    fn decode<R: Read>(&self, mut reader: R) -> CodecResult<Image> {
        let mut data = Vec::new();
        reader.read_to_end(&mut data).map_err(CodecError::Io)?;

        // Bound the container-declared size before libwebp allocates the
        // output buffer from it.
        let (header_width, header_height) = get_webp_dimensions(&data)?;
        check_decode_budget(
            "WebP",
            usize::try_from(header_width).unwrap_or(0),
            usize::try_from(header_height).unwrap_or(0),
        )?;

        let decoder = webp::Decoder::new(&data);
        let webp_image = decoder
            .decode()
            .ok_or_else(|| CodecError::DecodingError("Failed to decode WebP".into()))?;

        let width = i32::try_from(webp_image.width())
            .map_err(|_| CodecError::InvalidData("WebP width exceeds i32 range".into()))?;
        let height = i32::try_from(webp_image.height())
            .map_err(|_| CodecError::InvalidData("WebP height exceeds i32 range".into()))?;
        let width_usize = usize::try_from(webp_image.width()).unwrap_or(0);
        let height_usize = usize::try_from(webp_image.height()).unwrap_or(0);
        let has_alpha = webp_image.is_alpha();

        // WebP returns RGB for images without alpha and RGBA for images
        // with alpha. Normalize to RGBA so the rest of the pipeline sees
        // a predictable 4-byte-per-pixel layout.
        let src = webp_image.to_vec();
        let pixels = if has_alpha {
            src
        } else {
            // Expand RGB -> RGBA with opaque alpha.
            let mut rgba = Vec::with_capacity(width_usize * height_usize * 4);
            for chunk in src.as_chunks::<3>().0 {
                rgba.push(chunk[0]);
                rgba.push(chunk[1]);
                rgba.push(chunk[2]);
                rgba.push(255);
            }
            rgba
        };

        let info = crate::ImageInfo::new(
            width,
            height,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Unpremul,
        );

        Image::from_raster_data_owned(info, pixels, width_usize * 4)
            .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
    }

    #[cfg(not(feature = "webp"))]
    fn decode<R: Read>(&self, _reader: R) -> CodecResult<Image> {
        Err(CodecError::Unsupported(
            "WebP decoding requires the 'webp' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::WebP
    }
}

/// WebP encoder.
#[derive(Debug)]
pub struct WebpEncoder {
    // Only read by the feature-gated encode path; the stub keeps the type
    // constructible so downstream code compiles without the feature.
    #[cfg_attr(not(feature = "webp"), allow(dead_code))]
    quality: EncoderQuality,
    #[cfg_attr(not(feature = "webp"), allow(dead_code))]
    lossless: bool,
}

impl WebpEncoder {
    /// Create a new WebP encoder with default quality.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            quality: EncoderQuality::DEFAULT,
            lossless: false,
        }
    }

    /// Create a WebP encoder with specified quality.
    #[must_use]
    pub const fn with_quality(quality: EncoderQuality) -> Self {
        Self {
            quality,
            lossless: false,
        }
    }

    /// Create a lossless WebP encoder.
    #[must_use]
    pub const fn lossless() -> Self {
        Self {
            quality: EncoderQuality::DEFAULT,
            lossless: true,
        }
    }
}

impl Default for WebpEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageEncoder for WebpEncoder {
    #[cfg(feature = "webp")]
    fn encode<W: Write>(&self, image: &Image, mut writer: W) -> CodecResult<()> {
        // WebP stores straight alpha; `encode_source` normalizes color
        // type, row padding and premultiplication.
        //
        // The format caps each dimension at 16383 (`WEBP_MAX_DIMENSION`);
        // reject larger images before converting any pixels.
        const WEBP_MAX_DIMENSION: i32 = 16_383;
        if image.width() > WEBP_MAX_DIMENSION || image.height() > WEBP_MAX_DIMENSION {
            return Err(CodecError::EncodingError(format!(
                "image {}x{} exceeds the WebP maximum of {WEBP_MAX_DIMENSION} per dimension",
                image.width(),
                image.height()
            )));
        }
        let source = encode_source(image)?;
        let too_large = || CodecError::EncodingError("image too large for WebP".into());
        let width = u32::try_from(source.width).map_err(|_| too_large())?;
        let height = u32::try_from(source.height).map_err(|_| too_large())?;
        let rgba = source.rgba;

        // `Encoder::encode`/`encode_lossless` unwrap libwebp's result and
        // panic on any encoder error; `encode_simple` reports it instead.
        let webp_encoder = webp::Encoder::from_rgba(&rgba, width, height);
        let quality = if self.lossless {
            75.0
        } else {
            f32::from(self.quality.value())
        };
        let webp_bytes = webp_encoder
            .encode_simple(self.lossless, quality)
            .map_err(|e| CodecError::EncodingError(format!("WebP encoding failed: {e:?}")))?;

        writer.write_all(&webp_bytes).map_err(CodecError::Io)?;
        Ok(())
    }

    #[cfg(not(feature = "webp"))]
    fn encode<W: Write>(&self, _image: &Image, _writer: W) -> CodecResult<()> {
        Err(CodecError::Unsupported(
            "WebP encoding requires the 'webp' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::WebP
    }
}

// =============================================================================
// BMP Codec
// =============================================================================

/// BMP decoder.
#[derive(Debug, Default)]
pub struct BmpDecoder;

impl BmpDecoder {
    /// Create a new BMP decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ImageDecoder for BmpDecoder {
    fn decode<R: Read>(&self, mut reader: R) -> CodecResult<Image> {
        let mut data = Vec::new();
        reader.read_to_end(&mut data).map_err(CodecError::Io)?;
        decode_bmp(&data)
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Bmp
    }
}

/// BMP encoder.
#[derive(Debug, Default)]
pub struct BmpEncoder;

impl BmpEncoder {
    /// Create a new BMP encoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ImageEncoder for BmpEncoder {
    fn encode<W: Write>(&self, image: &Image, mut writer: W) -> CodecResult<()> {
        /// BITMAPFILEHEADER size.
        const FILE_HEADER_SIZE: u32 = 14;
        /// BITMAPV4HEADER size.
        const V4_HEADER_SIZE: u32 = 108;
        /// `BI_BITFIELDS`: pixel layout is described by the channel masks.
        const BI_BITFIELDS: u32 = 3;
        /// `LCS_sRGB` color-space tag (`'sRGB'`).
        const LCS_SRGB: u32 = 0x7352_4742;

        // Straight-alpha RGBA, tightly packed, whatever the source layout.
        let source = encode_source(image)?;
        let too_large = || CodecError::EncodingError("image too large for BMP".into());
        let width = i32::try_from(source.width).map_err(|_| too_large())?;
        let height = i32::try_from(source.height).map_err(|_| too_large())?;

        // 32-bit rows are already 4-byte aligned, so there is no row
        // padding. The BMP size fields are u32: reject images whose pixel
        // array or file size cannot be represented instead of wrapping.
        let pixel_data_size = u32::try_from(source.rgba.len()).map_err(|_| too_large())?;
        let pixel_offset = FILE_HEADER_SIZE + V4_HEADER_SIZE;
        let file_size = pixel_data_size
            .checked_add(pixel_offset)
            .ok_or_else(too_large)?;

        // BITMAPFILEHEADER (14 bytes)
        writer.write_all(b"BM")?; // Signature
        writer.write_all(&file_size.to_le_bytes())?; // File size
        writer.write_all(&[0u8; 4])?; // Reserved
        writer.write_all(&pixel_offset.to_le_bytes())?; // Pixel data offset

        // BITMAPV4HEADER (108 bytes). A plain 40-byte BITMAPINFOHEADER with
        // BI_RGB defines the fourth byte of a 32-bit pixel as padding, so
        // readers (including `decode_bmp` and SkBmpCodec) treat it as
        // opaque and alpha is lost. V4 + BI_BITFIELDS carries an explicit
        // alpha mask, which is what makes the alpha channel round-trip.
        writer.write_all(&V4_HEADER_SIZE.to_le_bytes())?; // Header size
        writer.write_all(&width.to_le_bytes())?; // Width
        writer.write_all(&height.to_le_bytes())?; // Height (positive = bottom-up)
        writer.write_all(&1u16.to_le_bytes())?; // Planes
        writer.write_all(&32u16.to_le_bytes())?; // Bits per pixel
        writer.write_all(&BI_BITFIELDS.to_le_bytes())?; // Compression
        writer.write_all(&pixel_data_size.to_le_bytes())?; // Image size
        writer.write_all(&2835u32.to_le_bytes())?; // X pixels per meter (~72 DPI)
        writer.write_all(&2835u32.to_le_bytes())?; // Y pixels per meter
        writer.write_all(&0u32.to_le_bytes())?; // Colors used
        writer.write_all(&0u32.to_le_bytes())?; // Important colors
        writer.write_all(&0x00FF_0000_u32.to_le_bytes())?; // Red mask
        writer.write_all(&0x0000_FF00_u32.to_le_bytes())?; // Green mask
        writer.write_all(&0x0000_00FF_u32.to_le_bytes())?; // Blue mask
        writer.write_all(&0xFF00_0000_u32.to_le_bytes())?; // Alpha mask
        writer.write_all(&LCS_SRGB.to_le_bytes())?; // Color space type
        writer.write_all(&[0u8; 36])?; // CIEXYZTRIPLE endpoints (unused for sRGB)
        writer.write_all(&[0u8; 12])?; // Gamma red/green/blue (unused for sRGB)

        // Pixel data: bottom-to-top rows of little-endian 0xAARRGGBB, i.e.
        // B, G, R, A byte order.
        let mut line = Vec::with_capacity(source.width * 4);
        for row in source.rgba.chunks_exact(source.width * 4).rev() {
            line.clear();
            for px in row.as_chunks::<4>().0 {
                line.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
            writer.write_all(&line)?;
        }

        Ok(())
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Bmp
    }
}

/// Channel masks for a `BI_BITFIELDS` BMP.
#[derive(Debug, Clone, Copy)]
struct BitfieldMasks {
    red: u32,
    green: u32,
    blue: u32,
    alpha: u32,
}

impl BitfieldMasks {
    /// Extract `mask`'s channel out of `value` and scale it to a full 8-bit
    /// range (`round(raw * 255 / channel_max)`), matching `SkMasks`.
    ///
    /// `channel_max` is the mask shifted down to bit 0 — the largest value
    /// the extracted field can hold. For an ordinary contiguous mask that
    /// is `2^bits - 1`; deriving it from the mask itself (instead of
    /// `1 << count_ones`) keeps this total for hostile masks: a full-width
    /// `0xFFFF_FFFF` mask (where `1u32 << 32` overflows and the old divisor
    /// became zero) and non-contiguous masks both stay in range. The math is
    /// done in `u64` because `raw * 255` overflows `u32` for masks wider
    /// than 24 bits.
    fn sample(value: u32, mask: u32) -> u8 {
        if mask == 0 {
            return 0;
        }
        let shift = mask.trailing_zeros();
        let max = u64::from(mask >> shift);
        let raw = u64::from((value & mask) >> shift);
        // `raw <= max` and `max >= 1` by construction, so the quotient is
        // always in `0..=255`; `unwrap_or(255)` is an unreachable fallback.
        u8::try_from((raw * 255 + max / 2) / max).unwrap_or(255)
    }
}

/// Decode a BMP image from bytes.
#[allow(
    clippy::too_many_lines,
    reason = "BMP's several bit-depth/compression paths (24/16/8-bit, BI_BITFIELDS) read \
    more clearly inlined in one function than split across helpers that would each need \
    the same header/bounds context threaded through"
)]
fn decode_bmp(data: &[u8]) -> CodecResult<Image> {
    if data.len() < 54 {
        return Err(CodecError::InvalidData("BMP too short".into()));
    }

    // Validate signature
    if &data[0..2] != b"BM" {
        return Err(CodecError::InvalidData("Invalid BMP signature".into()));
    }

    // Parse BITMAPFILEHEADER
    let pixel_offset = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;

    // Parse BITMAPINFOHEADER
    let header_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]);
    if header_size < 40 {
        return Err(CodecError::Unsupported(
            "Only BITMAPINFOHEADER and later supported".into(),
        ));
    }

    let width = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let height = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let bits_per_pixel = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);

    // Reject non-positive / absurd dimensions before allocating. `height`
    // may be `i32::MIN`, whose negation overflows, so use `unsigned_abs`.
    if width <= 0 || height == 0 {
        return Err(CodecError::InvalidData("Invalid BMP dimensions".into()));
    }
    let width = usize::try_from(width).unwrap_or(0);
    let (height, bottom_up) = if height < 0 {
        (usize::try_from(height.unsigned_abs()).unwrap_or(0), false)
    } else {
        (usize::try_from(height).unwrap_or(0), true)
    };
    let rgba_size = check_decode_budget("BMP", width, height)?;

    // Only support uncompressed (BI_RGB) and BI_BITFIELDS.
    if compression != 0 && compression != 3 {
        return Err(CodecError::Unsupported(format!(
            "BMP compression {compression} not supported"
        )));
    }

    // The pixel array cannot start inside the headers (SkBmpCodec: "pixel
    // data offset less than header size"). For BI_BITFIELDS with a plain
    // 40-byte header the three channel masks sit between the header and
    // the pixels (absolute offsets 54..66).
    let header_end = usize::try_from(header_size)
        .ok()
        .and_then(|h| h.checked_add(14))
        .ok_or_else(|| CodecError::InvalidData("Invalid BMP header size".into()))?;
    let min_pixel_offset = if compression == 3 {
        header_end.max(66)
    } else {
        header_end
    };
    if pixel_offset < min_pixel_offset || pixel_offset >= data.len() {
        return Err(CodecError::InvalidData("Invalid pixel data offset".into()));
    }

    let pixel_data = &data[pixel_offset..];

    // Row stride (padded to a 4-byte boundary) and the total number of
    // source bytes the pixel array must contain. A file that stops short of
    // this is truncated and must be reported, not silently zero-filled.
    let src_row_size = match bits_per_pixel {
        32 => width
            .checked_mul(4)
            .ok_or_else(|| CodecError::InvalidData("BMP row too large".into()))?,
        24 => (width * 3 + 3) & !3,
        16 => (width * 2 + 3) & !3,
        8 => (width + 3) & !3,
        _ => {
            return Err(CodecError::Unsupported(format!(
                "BMP {bits_per_pixel} bits per pixel not supported"
            )));
        }
    };
    let required = src_row_size
        .checked_mul(height)
        .ok_or_else(|| CodecError::InvalidData("BMP pixel array too large".into()))?;
    if pixel_data.len() < required {
        return Err(CodecError::InvalidData("BMP pixel data truncated".into()));
    }

    // BI_BITFIELDS: channel masks live either inside a V4+ header or in the
    // 12 bytes immediately after a 40-byte BITMAPINFOHEADER (absolute offset
    // 54). Both land the red mask at absolute offset 54.
    let masks = if compression == 3 {
        let mask_at = |off: usize| -> u32 {
            if off + 4 <= data.len() {
                u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
            } else {
                0
            }
        };
        let red = mask_at(54);
        let green = mask_at(58);
        let blue = mask_at(62);
        // Alpha mask is only present for V3+ headers (>= 56 bytes) / V4.
        let alpha = if header_size >= 56 { mask_at(66) } else { 0 };
        Some(BitfieldMasks {
            red,
            green,
            blue,
            alpha,
        })
    } else {
        None
    };

    let mut rgba = vec![0u8; rgba_size];

    match bits_per_pixel {
        24 => {
            // 24-bit BGR
            let row_size = src_row_size;
            for y in 0..height {
                let src_y = if bottom_up { height - 1 - y } else { y };
                let src_row = src_y * row_size;
                let dst_row = y * width * 4;

                for x in 0..width {
                    let src = src_row + x * 3;
                    let dst = dst_row + x * 4;
                    if src + 2 < pixel_data.len() {
                        rgba[dst] = pixel_data[src + 2]; // R
                        rgba[dst + 1] = pixel_data[src + 1]; // G
                        rgba[dst + 2] = pixel_data[src]; // B
                        rgba[dst + 3] = 255; // A
                    }
                }
            }
        }
        16 => {
            // 16-bit is always mask-based. Default to X1R5G5B5 when no
            // explicit bitfields are given.
            let m = masks.unwrap_or(BitfieldMasks {
                red: 0x7C00,
                green: 0x03E0,
                blue: 0x001F,
                alpha: 0,
            });
            let row_size = src_row_size;
            for y in 0..height {
                let src_y = if bottom_up { height - 1 - y } else { y };
                let src_row = src_y * row_size;
                let dst_row = y * width * 4;
                for x in 0..width {
                    let src = src_row + x * 2;
                    let dst = dst_row + x * 4;
                    if src + 1 < pixel_data.len() {
                        let value =
                            u32::from(u16::from_le_bytes([pixel_data[src], pixel_data[src + 1]]));
                        rgba[dst] = BitfieldMasks::sample(value, m.red);
                        rgba[dst + 1] = BitfieldMasks::sample(value, m.green);
                        rgba[dst + 2] = BitfieldMasks::sample(value, m.blue);
                        rgba[dst + 3] = if m.alpha == 0 {
                            255
                        } else {
                            BitfieldMasks::sample(value, m.alpha)
                        };
                    }
                }
            }
        }
        32 => {
            // 32-bit. For BI_RGB the fourth byte is undefined padding
            // (kBGRX): SkBmpCodec treats a standalone 32-bit BI_RGB image as
            // opaque and only honors the alpha byte for BMP-in-ICO. For
            // BI_BITFIELDS we apply the declared channel masks.
            let row_size = src_row_size;
            for y in 0..height {
                let src_y = if bottom_up { height - 1 - y } else { y };
                let src_row = src_y * row_size;
                let dst_row = y * width * 4;

                for x in 0..width {
                    let src = src_row + x * 4;
                    let dst = dst_row + x * 4;
                    if src + 3 < pixel_data.len() {
                        if let Some(m) = masks {
                            let value = u32::from_le_bytes([
                                pixel_data[src],
                                pixel_data[src + 1],
                                pixel_data[src + 2],
                                pixel_data[src + 3],
                            ]);
                            rgba[dst] = BitfieldMasks::sample(value, m.red);
                            rgba[dst + 1] = BitfieldMasks::sample(value, m.green);
                            rgba[dst + 2] = BitfieldMasks::sample(value, m.blue);
                            rgba[dst + 3] = if m.alpha == 0 {
                                255
                            } else {
                                BitfieldMasks::sample(value, m.alpha)
                            };
                        } else {
                            rgba[dst] = pixel_data[src + 2]; // R
                            rgba[dst + 1] = pixel_data[src + 1]; // G
                            rgba[dst + 2] = pixel_data[src]; // B
                            // BI_RGB: 4th byte is padding, image is opaque.
                            rgba[dst + 3] = 255; // A
                        }
                    }
                }
            }
        }
        8 => {
            // 8-bit indexed (need to read color table)
            let colors_used = u32::from_le_bytes([data[46], data[47], data[48], data[49]]) as usize;
            // SkBmpCodec: min(biClrUsed, 1 << bpp) colors, 0 meaning all.
            let palette_size = if colors_used == 0 || colors_used > 256 {
                256
            } else {
                colors_used
            };
            let palette_offset = 14 + header_size as usize;
            let palette_end = palette_offset + palette_size * 4;

            if palette_end > pixel_offset {
                return Err(CodecError::InvalidData("Invalid palette".into()));
            }

            let palette = &data[palette_offset..palette_end];
            let row_size = (width + 3) & !3;

            for y in 0..height {
                let src_y = if bottom_up { height - 1 - y } else { y };
                let src_row = src_y * row_size;
                let dst_row = y * width * 4;

                for x in 0..width {
                    let src = src_row + x;
                    let dst = dst_row + x * 4;
                    if src < pixel_data.len() {
                        let index = pixel_data[src] as usize;
                        if index < palette_size {
                            let p = index * 4;
                            rgba[dst] = palette[p + 2]; // R
                            rgba[dst + 1] = palette[p + 1]; // G
                            rgba[dst + 2] = palette[p]; // B
                        }
                        // An index past the declared palette reads as
                        // black (SkBmpCodec pads the color table with
                        // opaque black); either way the pixel is opaque.
                        rgba[dst + 3] = 255; // A
                    }
                }
            }
        }
        _ => {
            return Err(CodecError::Unsupported(format!(
                "BMP {bits_per_pixel} bits per pixel not supported"
            )));
        }
    }

    // Only a mask-based (16/32-bit BI_BITFIELDS) image with a non-zero
    // alpha mask carries alpha. Every other layout decodes to alpha 255
    // throughout and is reported as opaque, as SkBmpCodec does.
    let has_alpha =
        matches!(bits_per_pixel, 16 | 32) && masks.is_some_and(|m: BitfieldMasks| m.alpha != 0);
    let alpha_type = if has_alpha {
        skia_rs_core::AlphaType::Unpremul
    } else {
        skia_rs_core::AlphaType::Opaque
    };
    let info = crate::ImageInfo::new(
        i32::try_from(width).unwrap_or(i32::MAX),
        i32::try_from(height).unwrap_or(i32::MAX),
        skia_rs_core::ColorType::Rgba8888,
        alpha_type,
    );

    Image::from_raster_data_owned(info, rgba, width * 4)
        .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
}

// =============================================================================
// ICO Codec
// =============================================================================

/// ICO decoder.
#[derive(Debug, Default)]
pub struct IcoDecoder;

impl IcoDecoder {
    /// Create a new ICO decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ImageDecoder for IcoDecoder {
    fn decode<R: Read>(&self, mut reader: R) -> CodecResult<Image> {
        let mut data = Vec::new();
        reader.read_to_end(&mut data).map_err(CodecError::Io)?;
        decode_ico(&data)
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Ico
    }
}

/// The data of the image an ICO file decodes to: the embedded image of the
/// directory entry announcing the largest size (the first such entry).
///
/// Shared by [`decode_ico`] and the dimension probe so that both look at the
/// same embedded image.
fn ico_best_image(data: &[u8]) -> CodecResult<&[u8]> {
    if data.len() < 6 {
        return Err(CodecError::InvalidData("ICO too short".into()));
    }

    // Validate header
    let reserved = u16::from_le_bytes([data[0], data[1]]);
    let image_type = u16::from_le_bytes([data[2], data[3]]);
    let image_count = u16::from_le_bytes([data[4], data[5]]) as usize;

    if reserved != 0 || image_type != 1 {
        return Err(CodecError::InvalidData("Invalid ICO header".into()));
    }

    if image_count == 0 {
        return Err(CodecError::InvalidData("ICO has no images".into()));
    }

    // Find the largest image. Only consider directory entries that are
    // fully present in the buffer — a truncated directory must not cause an
    // out-of-bounds read.
    let mut best_index: Option<usize> = None;
    let mut best_size = 0u32;

    for i in 0..image_count {
        let entry_offset = 6 + i * 16;
        if entry_offset + 16 > data.len() {
            break;
        }

        let width = if data[entry_offset] == 0 {
            256
        } else {
            u32::from(data[entry_offset])
        };
        let height = if data[entry_offset + 1] == 0 {
            256
        } else {
            u32::from(data[entry_offset + 1])
        };

        let size = width * height;
        if best_index.is_none() || size > best_size {
            best_size = size;
            best_index = Some(i);
        }
    }

    // Get the best entry. If no complete entry was found the directory is
    // truncated.
    let best_index =
        best_index.ok_or_else(|| CodecError::InvalidData("ICO directory truncated".into()))?;
    let entry_offset = 6 + best_index * 16;
    let image_offset = u32::from_le_bytes([
        data[entry_offset + 12],
        data[entry_offset + 13],
        data[entry_offset + 14],
        data[entry_offset + 15],
    ]) as usize;
    let image_size = u32::from_le_bytes([
        data[entry_offset + 8],
        data[entry_offset + 9],
        data[entry_offset + 10],
        data[entry_offset + 11],
    ]) as usize;

    // Bounds-check the embedded image slice. `image_offset`/`image_size` are
    // u32-derived, so their sum cannot overflow usize on 64-bit, but use a
    // checked add for portability and reject offsets past the buffer end.
    let end = image_offset
        .checked_add(image_size)
        .ok_or_else(|| CodecError::InvalidData("Invalid ICO image data".into()))?;
    if image_size == 0 || image_offset >= data.len() || end > data.len() {
        return Err(CodecError::InvalidData("Invalid ICO image data".into()));
    }

    Ok(&data[image_offset..end])
}

/// Whether an image embedded in an ICO file is a PNG (else it is a BMP
/// without its file header).
fn ico_image_is_png(image_data: &[u8]) -> bool {
    image_data.starts_with(&[0x89, 0x50, 0x4E, 0x47])
}

/// Decode an ICO image from bytes.
/// Returns the largest image in the icon file.
fn decode_ico(data: &[u8]) -> CodecResult<Image> {
    let image_data = ico_best_image(data)?;
    if ico_image_is_png(image_data) {
        PngDecoder::new().decode_bytes(image_data)
    } else {
        // BMP encoded (without file header)
        decode_ico_bmp(image_data)
    }
}

/// Width and height declared by the header of a BMP embedded in an ICO file
/// (no BITMAPFILEHEADER), validated as [`decode_ico_bmp`] validates them.
/// The stored height counts both the color bitmap and the AND mask, so it
/// is halved.
fn ico_bmp_dimensions(data: &[u8]) -> CodecResult<(usize, usize)> {
    if data.len() < 40 {
        return Err(CodecError::InvalidData("ICO BMP too short".into()));
    }
    let width = i32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    let height = i32::from_le_bytes([data[8], data[9], data[10], data[11]]);
    if width <= 0 || height <= 0 {
        return Err(CodecError::InvalidData("Invalid ICO BMP dimensions".into()));
    }
    Ok((
        usize::try_from(width).unwrap_or(0),
        usize::try_from(height).unwrap_or(0) / 2,
    ))
}

/// Decode a BMP from ICO format (no BITMAPFILEHEADER).
#[allow(
    clippy::too_many_lines,
    reason = "ICO-embedded BMP's 32/24-bit pixel + AND-mask paths read more clearly inlined \
    than split across helpers that would each need the same header/bounds context threaded through"
)]
fn decode_ico_bmp(data: &[u8]) -> CodecResult<Image> {
    if data.len() < 40 {
        return Err(CodecError::InvalidData("ICO BMP too short".into()));
    }

    let header_size = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if header_size < 40 || header_size > data.len() {
        return Err(CodecError::Unsupported("Invalid ICO BMP header".into()));
    }

    // Reject non-positive / absurd dimensions before allocating.
    let (width, height) = ico_bmp_dimensions(data)?;
    let rgba_size = check_decode_budget("ICO BMP", width, height)?;
    let bits_per_pixel = u16::from_le_bytes([data[14], data[15]]);

    let pixel_offset = header_size;
    let pixel_data = &data[pixel_offset..];

    // Before allocating the (width * height * 4) output buffer, verify the
    // file actually contains the color bitmap it claims: a tiny file with a
    // header claiming huge in-range dimensions must be rejected here, not
    // handed to the allocator.
    let src_row_size = match bits_per_pixel {
        32 => width
            .checked_mul(4)
            .ok_or_else(|| CodecError::InvalidData("ICO BMP row too large".into()))?,
        24 => (width * 3 + 3) & !3,
        _ => {
            return Err(CodecError::Unsupported(format!(
                "ICO {bits_per_pixel} bits per pixel not supported"
            )));
        }
    };
    let required = src_row_size
        .checked_mul(height)
        .ok_or_else(|| CodecError::InvalidData("ICO BMP pixel array too large".into()))?;
    if pixel_data.len() < required {
        return Err(CodecError::InvalidData(
            "ICO BMP pixel data truncated".into(),
        ));
    }

    let mut rgba = vec![0u8; rgba_size];

    match bits_per_pixel {
        32 => {
            // 32-bit BGRA
            let row_size = width * 4;
            for y in 0..height {
                let src_y = height - 1 - y; // Bottom-up
                let src_row = src_y * row_size;
                let dst_row = y * width * 4;

                for x in 0..width {
                    let src = src_row + x * 4;
                    let dst = dst_row + x * 4;
                    if src + 3 < pixel_data.len() {
                        rgba[dst] = pixel_data[src + 2]; // R
                        rgba[dst + 1] = pixel_data[src + 1]; // G
                        rgba[dst + 2] = pixel_data[src]; // B
                        rgba[dst + 3] = pixel_data[src + 3]; // A
                    }
                }
            }
        }
        24 => {
            // 24-bit BGR with separate alpha mask
            let row_size = (width * 3 + 3) & !3;
            let mask_row_size = width.div_ceil(32) * 4;
            let mask_offset = height * row_size;

            for y in 0..height {
                let src_y = height - 1 - y;
                let src_row = src_y * row_size;
                let dst_row = y * width * 4;
                let mask_row = mask_offset + src_y * mask_row_size;

                for x in 0..width {
                    let src = src_row + x * 3;
                    let dst = dst_row + x * 4;
                    if src + 2 < pixel_data.len() {
                        rgba[dst] = pixel_data[src + 2]; // R
                        rgba[dst + 1] = pixel_data[src + 1]; // G
                        rgba[dst + 2] = pixel_data[src]; // B

                        // Check mask
                        let mask_byte = mask_row + x / 8;
                        let mask_bit = 7 - (x % 8);
                        let alpha = if mask_byte < pixel_data.len() {
                            if (pixel_data[mask_byte] >> mask_bit) & 1 == 0 {
                                255
                            } else {
                                0
                            }
                        } else {
                            255
                        };
                        rgba[dst + 3] = alpha;
                    }
                }
            }
        }
        _ => {
            return Err(CodecError::Unsupported(format!(
                "ICO {bits_per_pixel} bits per pixel not supported"
            )));
        }
    }

    let info = crate::ImageInfo::new(
        i32::try_from(width).unwrap_or(i32::MAX),
        i32::try_from(height).unwrap_or(i32::MAX),
        skia_rs_core::ColorType::Rgba8888,
        skia_rs_core::AlphaType::Unpremul,
    );

    Image::from_raster_data_owned(info, rgba, width * 4)
        .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
}

// =============================================================================
// WBMP Codec (Wireless Bitmap)
// =============================================================================

/// WBMP decoder.
///
/// WBMP is a simple monochrome image format used in WAP applications.
pub struct WbmpDecoder;

impl WbmpDecoder {
    /// Create a new WBMP decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Default for WbmpDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageDecoder for WbmpDecoder {
    fn decode<R: Read>(&self, mut reader: R) -> CodecResult<Image> {
        let mut data = Vec::new();
        reader.read_to_end(&mut data).map_err(CodecError::Io)?;
        decode_wbmp(&data)
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Wbmp
    }
}

/// WBMP encoder.
pub struct WbmpEncoder;

impl WbmpEncoder {
    /// Create a new WBMP encoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Default for WbmpEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageEncoder for WbmpEncoder {
    fn encode<W: Write>(&self, image: &Image, mut writer: W) -> CodecResult<()> {
        encode_wbmp(image, &mut writer)
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Wbmp
    }
}

/// Read a WBMP multi-byte integer.
/// Each byte has 7 bits of data, MSB indicates if more bytes follow.
fn read_wbmp_int(data: &[u8], offset: &mut usize) -> Option<u32> {
    let mut value = 0u32;
    loop {
        if *offset >= data.len() {
            return None;
        }
        let byte = data[*offset];
        *offset += 1;
        value = (value << 7) | u32::from(byte & 0x7F);
        if byte & 0x80 == 0 {
            break;
        }
        if value > 0xFFFF {
            return None; // Sanity check
        }
    }
    Some(value)
}

/// Write a WBMP multi-byte integer.
fn write_wbmp_int<W: Write>(writer: &mut W, mut value: u32) -> CodecResult<()> {
    let mut bytes = Vec::new();
    bytes.push(u8::try_from(value & 0x7F).unwrap_or(0));
    value >>= 7;
    while value > 0 {
        bytes.push(0x80 | u8::try_from(value & 0x7F).unwrap_or(0));
        value >>= 7;
    }
    bytes.reverse();
    writer.write_all(&bytes).map_err(CodecError::Io)
}

/// Decode a WBMP image from bytes.
fn decode_wbmp(data: &[u8]) -> CodecResult<Image> {
    if data.len() < 4 {
        return Err(CodecError::InvalidData("WBMP too short".into()));
    }

    let mut offset = 0;

    // Read type (should be 0 for WBMP type 0)
    let type_field = read_wbmp_int(data, &mut offset)
        .ok_or_else(|| CodecError::InvalidData("Invalid WBMP type".into()))?;
    if type_field != 0 {
        return Err(CodecError::Unsupported(format!(
            "WBMP type {type_field} not supported"
        )));
    }

    // Read fixed header field (should be 0)
    let fix_header = read_wbmp_int(data, &mut offset)
        .ok_or_else(|| CodecError::InvalidData("Invalid WBMP header".into()))?;
    if fix_header != 0 {
        return Err(CodecError::Unsupported(
            "Extended WBMP headers not supported".into(),
        ));
    }

    // Read width
    let width = read_wbmp_int(data, &mut offset)
        .ok_or_else(|| CodecError::InvalidData("Invalid WBMP width".into()))?;

    // Read height
    let height = read_wbmp_int(data, &mut offset)
        .ok_or_else(|| CodecError::InvalidData("Invalid WBMP height".into()))?;

    // Calculate row size (bits rounded up to bytes)
    let width_usize = dim_from_u32(width);
    let height_usize = dim_from_u32(height);
    let rgba_size = check_decode_budget("WBMP", width_usize, height_usize)?;
    let row_bytes = width_usize.div_ceil(8);
    let expected_size = offset + row_bytes * height_usize;

    if data.len() < expected_size {
        return Err(CodecError::InvalidData("WBMP data too short".into()));
    }

    // Decode pixels (1 = white, 0 = black)
    let mut rgba = vec![0u8; rgba_size];

    for y in 0..height_usize {
        let row_start = offset + y * row_bytes;
        for x in 0..width_usize {
            let byte_idx = x / 8;
            let bit_idx = 7 - (x % 8);
            let bit = (data[row_start + byte_idx] >> bit_idx) & 1;

            let pixel_idx = (y * width_usize + x) * 4;
            let value = if bit == 1 { 255 } else { 0 };
            rgba[pixel_idx] = value; // R
            rgba[pixel_idx + 1] = value; // G
            rgba[pixel_idx + 2] = value; // B
            rgba[pixel_idx + 3] = 255; // A
        }
    }

    let info = crate::ImageInfo::new(
        i32::try_from(width).unwrap_or(i32::MAX),
        i32::try_from(height).unwrap_or(i32::MAX),
        skia_rs_core::ColorType::Rgba8888,
        skia_rs_core::AlphaType::Opaque,
    );

    Image::from_raster_data_owned(info, rgba, width_usize * 4)
        .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
}

/// Encode an image as WBMP.
fn encode_wbmp<W: Write>(image: &Image, writer: &mut W) -> CodecResult<()> {
    // Straight-alpha RGBA, tightly packed, whatever the source layout.
    let source = encode_source(image)?;
    let too_large = || CodecError::EncodingError("image too large for WBMP".into());
    let width = u32::try_from(source.width).map_err(|_| too_large())?;
    let height = u32::try_from(source.height).map_err(|_| too_large())?;

    // Write type (0)
    write_wbmp_int(writer, 0)?;

    // Write fixed header field (0)
    write_wbmp_int(writer, 0)?;

    // Write width
    write_wbmp_int(writer, width)?;

    // Write height
    write_wbmp_int(writer, height)?;

    // Convert to 1-bit (use luminance threshold of 128)
    let row_bytes = source.width.div_ceil(8);
    let mut row_data = vec![0u8; row_bytes];

    for row in source.rgba.chunks_exact(source.width * 4) {
        row_data.fill(0);

        for (x, px) in row.as_chunks::<4>().0.iter().enumerate() {
            // Calculate luminance
            let r = u32::from(px[0]);
            let g = u32::from(px[1]);
            let b = u32::from(px[2]);
            let luminance = (r * 299 + g * 587 + b * 114) / 1000;

            // Set bit if luminance > 128 (white)
            if luminance > 128 {
                row_data[x / 8] |= 1 << (7 - (x % 8));
            }
        }

        writer.write_all(&row_data).map_err(CodecError::Io)?;
    }

    Ok(())
}

/// Get WBMP dimensions without fully decoding.
fn get_wbmp_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    if data.len() < 4 {
        return Err(CodecError::InvalidData("WBMP too short".into()));
    }

    let mut offset = 0;

    // Skip type and header
    let _ = read_wbmp_int(data, &mut offset)
        .ok_or_else(|| CodecError::InvalidData("Invalid WBMP type".into()))?;
    let _ = read_wbmp_int(data, &mut offset)
        .ok_or_else(|| CodecError::InvalidData("Invalid WBMP header".into()))?;

    // Read dimensions
    let width = read_wbmp_int(data, &mut offset)
        .ok_or_else(|| CodecError::InvalidData("Invalid WBMP width".into()))?;
    let height = read_wbmp_int(data, &mut offset)
        .ok_or_else(|| CodecError::InvalidData("Invalid WBMP height".into()))?;

    Ok((
        i32::try_from(width).unwrap_or(i32::MAX),
        i32::try_from(height).unwrap_or(i32::MAX),
    ))
}

// =============================================================================
// AVIF Codec
// =============================================================================

/// AVIF decoder.
///
/// AVIF is a modern image format based on AV1 video codec, offering
/// excellent compression and quality.
pub struct AvifDecoder;

impl AvifDecoder {
    /// Create a new AVIF decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Default for AvifDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageDecoder for AvifDecoder {
    #[cfg(feature = "avif")]
    fn decode<R: Read>(&self, mut reader: R) -> CodecResult<Image> {
        use avif_decode::{Decoder, Image as AvifImage};

        let mut data = Vec::new();
        reader.read_to_end(&mut data).map_err(CodecError::Io)?;

        // `Decoder::from_avif` already runs the AV1 decode, so the size
        // must be bounded before it is called. Two independent headers
        // declare it and both are attacker-controlled: the container's
        // `ispe` box and the AV1 sequence header. The decoder allocates
        // from the latter, so that is the one that actually bounds the
        // work; `ispe` is checked as well because it is the cheap probe
        // and a legitimate file never declares more there.
        let (header_width, header_height) = get_avif_header_dimensions(&data)?;
        check_decode_budget(
            "AVIF",
            dim_from_u32(header_width),
            dim_from_u32(header_height),
        )?;
        let (coded_width, coded_height) = get_avif_coded_dimensions(&data)?;
        check_decode_budget(
            "AVIF",
            dim_from_u32(coded_width),
            dim_from_u32(coded_height),
        )?;

        // The container parser asserts on malformed boxes in builds with
        // debug assertions; keep such a panic from leaving the decoder.
        let avif_image = catch_decoder_panic("AVIF", || {
            let decoder = Decoder::from_avif(&data)
                .map_err(|e| CodecError::DecodingError(format!("AVIF decode error: {e:?}")))?;
            decoder
                .to_image()
                .map_err(|e| CodecError::DecodingError(format!("AVIF decode error: {e:?}")))
        })?;

        // Extract dimensions and pixels based on the image variant
        let (decoded_width, decoded_height, pixels) = match avif_image {
            AvifImage::Rgb8(img) => {
                let w = img.width();
                let h = img.height();
                let rgba: Vec<u8> = img.pixels().flat_map(|p| [p.r, p.g, p.b, 255]).collect();
                (w, h, rgba)
            }
            AvifImage::Rgba8(img) => {
                let w = img.width();
                let h = img.height();
                let rgba: Vec<u8> = img.pixels().flat_map(|p| [p.r, p.g, p.b, p.a]).collect();
                (w, h, rgba)
            }
            AvifImage::Rgb16(img) => {
                let w = img.width();
                let h = img.height();
                // Convert 16-bit to 8-bit
                let rgba: Vec<u8> = img
                    .pixels()
                    .flat_map(|p| [(p.r >> 8) as u8, (p.g >> 8) as u8, (p.b >> 8) as u8, 255])
                    .collect();
                (w, h, rgba)
            }
            AvifImage::Rgba16(img) => {
                let w = img.width();
                let h = img.height();
                // Convert 16-bit to 8-bit
                let rgba: Vec<u8> = img
                    .pixels()
                    .flat_map(|p| {
                        [
                            (p.r >> 8) as u8,
                            (p.g >> 8) as u8,
                            (p.b >> 8) as u8,
                            (p.a >> 8) as u8,
                        ]
                    })
                    .collect();
                (w, h, rgba)
            }
            AvifImage::Gray8(img) => {
                let w = img.width();
                let h = img.height();
                let rgba: Vec<u8> = img
                    .pixels()
                    .flat_map(|g| {
                        let v = g.value();
                        [v, v, v, 255]
                    })
                    .collect();
                (w, h, rgba)
            }
            AvifImage::Gray16(img) => {
                let w = img.width();
                let h = img.height();
                let rgba: Vec<u8> = img
                    .pixels()
                    .flat_map(|g| {
                        let g8 = (g.value() >> 8) as u8;
                        [g8, g8, g8, 255]
                    })
                    .collect();
                (w, h, rgba)
            }
        };

        // The decoder reports its output size as `usize`; `ImageInfo` takes
        // `i32`, so reject anything that does not fit rather than wrapping.
        let width = i32::try_from(decoded_width)
            .map_err(|_| CodecError::InvalidData("AVIF width exceeds i32 range".into()))?;
        let height = i32::try_from(decoded_height)
            .map_err(|_| CodecError::InvalidData("AVIF height exceeds i32 range".into()))?;
        let row_bytes = decoded_width
            .checked_mul(4)
            .ok_or_else(|| CodecError::InvalidData("AVIF row size overflows".into()))?;

        let info = crate::ImageInfo::new(
            width,
            height,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Unpremul,
        );

        Image::from_raster_data_owned(info, pixels, row_bytes)
            .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
    }

    #[cfg(not(feature = "avif"))]
    fn decode<R: Read>(&self, _reader: R) -> CodecResult<Image> {
        Err(CodecError::Unsupported(
            "AVIF decoding requires the 'avif' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Avif
    }
}

/// AVIF encoder.
///
/// Encodes images to AVIF format using the rav1e AV1 encoder.
pub struct AvifEncoder {
    quality: u8,
    speed: u8,
}

impl AvifEncoder {
    /// Create a new AVIF encoder with default settings.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            quality: 80,
            speed: 6, // Balance between speed and quality
        }
    }

    /// Set the quality (0-100, higher is better quality but larger file).
    #[must_use]
    pub fn with_quality(mut self, quality: u8) -> Self {
        self.quality = quality.min(100);
        self
    }

    /// Set the encoding speed (1-10, higher is faster but lower quality).
    #[must_use]
    pub fn with_speed(mut self, speed: u8) -> Self {
        self.speed = speed.clamp(1, 10);
        self
    }
}

impl Default for AvifEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageEncoder for AvifEncoder {
    #[cfg(feature = "avif")]
    fn encode<W: Write>(&self, image: &Image, mut writer: W) -> CodecResult<()> {
        use ravif::RGBA8;
        use ravif::{Encoder, Img};

        // AVIF stores straight alpha; `encode_source` normalizes color
        // type, row padding and premultiplication.
        let source = encode_source(image)?;
        let width = source.width;
        let height = source.height;

        // Convert to RGBA pixels for ravif
        let rgba_pixels: Vec<RGBA8> = source
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| RGBA8::new(c[0], c[1], c[2], c[3]))
            .collect();

        let img = Img::new(rgba_pixels.as_slice(), width, height);

        let encoder = Encoder::new()
            .with_quality(f32::from(self.quality))
            .with_speed(self.speed);

        let result = encoder
            .encode_rgba(img)
            .map_err(|e| CodecError::EncodingError(format!("AVIF encode error: {e:?}")))?;

        writer
            .write_all(&result.avif_file)
            .map_err(CodecError::Io)?;

        Ok(())
    }

    #[cfg(not(feature = "avif"))]
    fn encode<W: Write>(&self, _image: &Image, _writer: W) -> CodecResult<()> {
        Err(CodecError::Unsupported(
            "AVIF encoding requires the 'avif' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Avif
    }
}

/// Largest `ispe` (image spatial extents) declared anywhere in an AVIF
/// container, as `(width, height)`.
///
/// Every AVIF image item must carry an `ispe` property
/// (`size(4) "ispe" version+flags(4) width(4) height(4)`, big-endian). The
/// box is located by scanning for its tag rather than walking the full
/// `meta/iprp/ipco` hierarchy, and the largest extents found are returned.
///
/// This is the *container's* claim only. It does **not** bound what the
/// AV1 decoder allocates: the coded frame size lives in the AV1 sequence
/// header, which a hostile file can set independently of `ispe`. The
/// decode path therefore also checks [`get_avif_coded_dimensions`] before
/// decoding; this probe alone is not a sufficient budget check.
///
/// # Errors
/// Returns [`CodecError::InvalidData`] if no complete `ispe` box is present.
#[cfg_attr(not(any(feature = "avif", test)), allow(dead_code))]
fn get_avif_header_dimensions(data: &[u8]) -> CodecResult<(u32, u32)> {
    let mut best: Option<(u32, u32)> = None;
    for (pos, tag) in data.windows(4).enumerate() {
        if tag != b"ispe" {
            continue;
        }
        let Some(fields) = data.get(pos + 8..pos + 16) else {
            continue;
        };
        let width = u32::from_be_bytes([fields[0], fields[1], fields[2], fields[3]]);
        let height = u32::from_be_bytes([fields[4], fields[5], fields[6], fields[7]]);
        let area = u64::from(width) * u64::from(height);
        if best.is_none_or(|(bw, bh)| area > u64::from(bw) * u64::from(bh)) {
            best = Some((width, height));
        }
    }
    best.ok_or_else(|| CodecError::InvalidData("AVIF has no image extents (ispe) box".into()))
}

/// Largest coded frame size declared by the AV1 sequence headers of an
/// AVIF's primary (color) item and alpha item, as `(width, height)`.
///
/// These are the `max_frame_width` / `max_frame_height` fields the AV1
/// decoder sizes its frame buffers from — no frame of the stream can be
/// larger — read by parsing the container and the first OBUs only, without
/// decoding any pixel data.
///
/// # Errors
/// Returns [`CodecError::DecodingError`] if the container or the sequence
/// header cannot be parsed.
#[cfg(feature = "avif")]
fn get_avif_coded_dimensions(data: &[u8]) -> CodecResult<(u32, u32)> {
    let parse_error =
        |e: avif_parse::Error| CodecError::DecodingError(format!("AVIF parse error: {e}"));
    // `avif-parse` asserts on malformed boxes in builds with debug
    // assertions; such a panic is reported as a parse error.
    catch_decoder_panic("AVIF", || {
        let avif = avif_parse::read_avif(&mut &*data).map_err(parse_error)?;
        let color = avif.primary_item_metadata().map_err(parse_error)?;
        let mut width = color.max_frame_width.get();
        let mut height = color.max_frame_height.get();
        if let Some(alpha) = avif.alpha_item_metadata().map_err(parse_error)? {
            width = width.max(alpha.max_frame_width.get());
            height = height.max(alpha.max_frame_height.get());
        }
        Ok((width, height))
    })
}

/// Get AVIF dimensions from the container headers, without decoding.
///
/// Like the other format probes this reads header fields only — the `ispe`
/// (image spatial extents) box and the AV1 sequence header's maximum frame
/// size — so it costs nothing however large an image the file declares; it
/// performs no AV1 decode and allocates nothing sized from the declared
/// dimensions. The value is the larger of the two claims per axis, an upper
/// bound on what [`AvifDecoder`] produces; the decoder applies the decode
/// budget to both when the image is actually decoded.
#[cfg(feature = "avif")]
fn get_avif_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    let (mut width, mut height) = get_avif_header_dimensions(data)?;
    // The decoder produces frames of the size the AV1 sequence header
    // declares, which the container's `ispe` need not agree with: report
    // the larger of the two, so that the probe never understates what a
    // decode yields. (A file whose sequence header cannot be read does not
    // decode at all; the container's claim is reported for it.)
    if let Ok((coded_width, coded_height)) = get_avif_coded_dimensions(data) {
        width = width.max(coded_width);
        height = height.max(coded_height);
    }
    Ok((
        i32::try_from(width).unwrap_or(i32::MAX),
        i32::try_from(height).unwrap_or(i32::MAX),
    ))
}

#[cfg(not(feature = "avif"))]
fn get_avif_dimensions(_data: &[u8]) -> CodecResult<(i32, i32)> {
    Err(CodecError::Unsupported(
        "AVIF support requires the 'avif' feature".into(),
    ))
}

// =============================================================================
// RAW Codec
// =============================================================================

/// Bayer color-filter-array pattern layout for a RAW sensor image.
///
/// The four variants cover the four phase offsets of the 2x2 Bayer
/// mosaic. Pattern names read top-left → top-right → bottom-left →
/// bottom-right. `Rggb` is by far the most common.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayerPattern {
    /// Red, Green, Green, Blue (top-left order).
    Rggb,
    /// Blue, Green, Green, Red.
    Bggr,
    /// Green, Red, Blue, Green.
    Grbg,
    /// Green, Blue, Red, Green.
    Gbrg,
}

/// Pick the channel (R=0, G=1, B=2) at position (x, y) given the
/// pattern's 2x2 top-left orientation.
#[inline]
fn bayer_channel_at(pattern: BayerPattern, x: usize, y: usize) -> u8 {
    let (r, g0, g1, b) = match pattern {
        BayerPattern::Rggb => (0u8, 1u8, 1u8, 2u8),
        BayerPattern::Bggr => (2, 1, 1, 0),
        BayerPattern::Grbg => (1, 0, 2, 1),
        BayerPattern::Gbrg => (1, 2, 0, 1),
    };
    match (x % 2, y % 2) {
        (0, 0) => r,
        (1, 0) => g0,
        (0, 1) => g1,
        (1, 1) => b,
        _ => unreachable!(),
    }
}

/// Convert a pixel coordinate to `isize` for demosaic neighbor lookups,
/// saturating (never panicking) on the practically unreachable case of a
/// coordinate beyond `isize::MAX` — a buffer that large could not exist.
#[inline]
fn bayer_to_isize(v: usize) -> isize {
    isize::try_from(v).unwrap_or(isize::MAX)
}

/// Fetch a sample at `(x, y)`, clamping out-of-range coordinates to the
/// nearest edge pixel.
#[inline]
fn bayer_clamp_fetch(raw: &[u16], x: isize, y: isize, w: usize, h: usize) -> u32 {
    let max_x = bayer_to_isize(w) - 1;
    let max_y = bayer_to_isize(h) - 1;
    let cx = usize::try_from(x.clamp(0, max_x)).unwrap_or(0);
    let cy = usize::try_from(y.clamp(0, max_y)).unwrap_or(0);
    u32::from(raw[cy * w + cx])
}

/// Bilinear demosaic a 16-bit Bayer-pattern single-channel sensor image
/// into an 8-bit RGB buffer.
///
/// Each output pixel holds the sensor's directly-sampled channel at its
/// Bayer position, plus bilinearly-interpolated values for the two
/// missing channels:
///
/// - R/B pixels: green is the 4-neighbor cross average (N/S/E/W); the
///   other-color channel is the 4-neighbor diagonal average (NW/NE/SW/SE).
/// - G pixels: the two missing channels come from the two direct
///   neighbors that carry them — one pair horizontal, one pair vertical
///   (which axis carries which channel depends on the row parity).
///
/// This is a baseline demosaic — far less sophisticated than
/// Malvar-He-Cutler, VNG, or AHD — but correct for uniform patches, well
/// behaved at edges of the frame (clamped neighborhood), and produces a
/// predictable linear-light RGB image. Proprietary RAW file parsing
/// (CR2, NEF, ARW) is outside the scope of this helper; feed already-
/// parsed sensor samples in.
///
/// The output is 8-bit per channel: the high byte of each 16-bit
/// intermediate value. Input values are treated as linear (no white
/// balance or color matrix applied). `width * height` must equal
/// `raw.len()`.
///
/// Returns an empty vector if the input length does not match
/// `width * height` — this keeps the helper safe to call without
/// propagating `Result` through every RAW pipeline.
#[must_use]
#[allow(
    clippy::many_single_char_names,
    reason = "r/g/b/c/v name Bayer color-plane samples; matches the RGB/channel-index \
    convention used throughout the demosaic literature and is clearer than verbose aliases"
)]
pub fn demosaic_bayer(raw: &[u16], width: usize, height: usize, pattern: BayerPattern) -> Vec<u8> {
    // Checked: the dimensions are the caller's, and a product that
    // overflows can never equal the sample count.
    let Some(out_len) = width
        .checked_mul(height)
        .filter(|&samples| samples != 0 && samples == raw.len())
        .and_then(|samples| samples.checked_mul(3))
    else {
        return Vec::new();
    };

    let mut out = vec![0u8; out_len];

    for y in 0..height {
        let yi = bayer_to_isize(y);
        for x in 0..width {
            let xi = bayer_to_isize(x);
            let c = bayer_channel_at(pattern, x, y);
            let v = u32::from(raw[y * width + x]);

            // Cross = direct N/S/E/W neighbors; diag = NW/NE/SW/SE.
            let cross = (bayer_clamp_fetch(raw, xi - 1, yi, width, height)
                + bayer_clamp_fetch(raw, xi + 1, yi, width, height)
                + bayer_clamp_fetch(raw, xi, yi - 1, width, height)
                + bayer_clamp_fetch(raw, xi, yi + 1, width, height))
                / 4;
            let diag = (bayer_clamp_fetch(raw, xi - 1, yi - 1, width, height)
                + bayer_clamp_fetch(raw, xi + 1, yi - 1, width, height)
                + bayer_clamp_fetch(raw, xi - 1, yi + 1, width, height)
                + bayer_clamp_fetch(raw, xi + 1, yi + 1, width, height))
                / 4;
            let horiz = u32::midpoint(
                bayer_clamp_fetch(raw, xi - 1, yi, width, height),
                bayer_clamp_fetch(raw, xi + 1, yi, width, height),
            );
            let vert = u32::midpoint(
                bayer_clamp_fetch(raw, xi, yi - 1, width, height),
                bayer_clamp_fetch(raw, xi, yi + 1, width, height),
            );

            // Determine the green-axis layout: which of the two G
            // neighbor directions carries R vs B. The horizontal and
            // vertical neighbors of a green pixel lie one step in each
            // axis, which always lands at a pixel of the opposite
            // Bayer parity — use pattern phase math (x ^ 1, y ^ 1)
            // directly so this is independent of image bounds (the
            // clamp-to-edge happens inside horiz/vert via clamp_fetch).
            let (r, g, b) = if c == 1 {
                let horiz_ch = bayer_channel_at(pattern, x ^ 1, y);
                let vert_ch = bayer_channel_at(pattern, x, y ^ 1);
                let mut r = 0u32;
                let mut b = 0u32;
                if horiz_ch == 0 {
                    r = horiz;
                } else if horiz_ch == 2 {
                    b = horiz;
                }
                if vert_ch == 0 {
                    r = vert;
                } else if vert_ch == 2 {
                    b = vert;
                }
                (r, v, b)
            } else if c == 0 {
                // Red pixel: G = cross, B = diag, R = direct.
                (v, cross, diag)
            } else {
                // Blue pixel: G = cross, R = diag, B = direct.
                (diag, cross, v)
            };

            // High byte of 16-bit intermediate; u32 arithmetic saturates
            // to 65535 in practice because no neighbor can exceed u16.
            let idx = (y * width + x) * 3;
            out[idx] = u8::try_from(r.min(0xFFFF) >> 8).unwrap_or(0xFF);
            out[idx + 1] = u8::try_from(g.min(0xFFFF) >> 8).unwrap_or(0xFF);
            out[idx + 2] = u8::try_from(b.min(0xFFFF) >> 8).unwrap_or(0xFF);
        }
    }

    out
}

/// Convenience: [`demosaic_bayer`] with the most common [`BayerPattern::Rggb`]
/// pattern.
#[inline]
#[must_use]
pub fn demosaic_bayer_rggb(raw: &[u16], width: usize, height: usize) -> Vec<u8> {
    demosaic_bayer(raw, width, height, BayerPattern::Rggb)
}

/// Camera RAW decoder.
///
/// Decodes camera RAW formats from various manufacturers including
/// Canon, Nikon, Sony, Fuji, and many others.
///
/// The underlying `rawloader` parser panics on many malformed files; those
/// panics are caught here and reported as [`CodecError::DecodingError`].
/// That requires unwinding: in a build with `panic = "abort"` a malformed
/// RAW file aborts the process, so such builds must not decode untrusted
/// RAW data.
pub struct RawDecoder;

impl RawDecoder {
    /// Create a new RAW decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Default for RawDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ImageDecoder for RawDecoder {
    #[cfg(feature = "raw")]
    fn decode<R: Read>(&self, mut reader: R) -> CodecResult<Image> {
        use std::io::Cursor;

        let mut data = Vec::new();
        reader.read_to_end(&mut data).map_err(CodecError::Io)?;

        // Bound the header-declared sensor size before the real decode:
        // `rawloader::decode` allocates `width * height` samples straight
        // from the file's header. `decode_dummy` runs the same header
        // parsing but skips the pixel allocation and decode.
        let (probe_width, probe_height) = probe_raw_dimensions(&data)?;
        check_decode_budget("RAW", probe_width, probe_height)?;

        let raw_image = catch_decoder_panic("RAW", || {
            let mut cursor = Cursor::new(&data);
            rawloader::decode(&mut cursor)
                .map_err(|e| CodecError::DecodingError(format!("RAW decode error: {e:?}")))
        })?;

        // The real decode re-reads the header; check what it produced too
        // before the demosaic stage allocates its buffers from it.
        check_decode_budget("RAW", raw_image.width, raw_image.height)?;

        // Get dimensions. The budget check above bounds both well inside
        // `i32`, so these conversions only fail if that invariant is broken.
        let width = i32::try_from(raw_image.width)
            .map_err(|_| CodecError::InvalidData("RAW width exceeds i32 range".into()))?;
        let height = i32::try_from(raw_image.height)
            .map_err(|_| CodecError::InvalidData("RAW height exceeds i32 range".into()))?;
        let row_bytes = raw_image
            .width
            .checked_mul(4)
            .ok_or_else(|| CodecError::InvalidData("RAW row size overflows".into()))?;

        // Convert RAW data to RGB
        // RAW images are typically in a Bayer pattern, we need to demosaic
        let pixels = catch_decoder_panic("RAW", || demosaic_raw(&raw_image))?;

        let info = crate::ImageInfo::new(
            width,
            height,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Opaque,
        );

        Image::from_raster_data_owned(info, pixels, row_bytes)
            .ok_or_else(|| CodecError::DecodingError("Failed to create image".into()))
    }

    #[cfg(not(feature = "raw"))]
    fn decode<R: Read>(&self, _reader: R) -> CodecResult<Image> {
        Err(CodecError::Unsupported(
            "RAW decoding requires the 'raw' feature".into(),
        ))
    }

    fn format(&self) -> ImageFormat {
        ImageFormat::Raw
    }
}

/// Try to detect one of the four canonical Bayer patterns from the
/// `rawloader::CFA` layout. Returns `None` for non-Bayer CFAs such as
/// X-Trans or monochrome.
///
/// The whole color filter array must be a single 2x2 tile. Looking at the
/// top-left 2x2 samples alone is not enough: Fujifilm's 6x6 X-Trans layout
/// can start with `G B / R G`, which would otherwise be mistaken for
/// [`BayerPattern::Gbrg`] and demosaiced with the wrong colors.
#[cfg(feature = "raw")]
fn detect_bayer_pattern(cfa: &rawloader::CFA) -> Option<BayerPattern> {
    if cfa.width != 2 || cfa.height != 2 {
        return None;
    }
    // rawloader::CFA::color_at(row, col) returns 0=R, 1=G, 2=B.
    let tl = cfa.color_at(0, 0);
    let tr = cfa.color_at(0, 1);
    let bl = cfa.color_at(1, 0);
    let br = cfa.color_at(1, 1);
    match (tl, tr, bl, br) {
        (0, 1, 1, 2) => Some(BayerPattern::Rggb),
        (2, 1, 1, 0) => Some(BayerPattern::Bggr),
        (1, 0, 2, 1) => Some(BayerPattern::Grbg),
        (1, 2, 0, 1) => Some(BayerPattern::Gbrg),
        _ => None,
    }
}

/// Demosaic a RAW image to RGBA.
///
/// For Bayer-pattern sensors this routes through the generic
/// [`demosaic_bayer`] helper after black-level subtraction and white-
/// level normalization to 16-bit range. For non-Bayer CFAs (X-Trans,
/// etc.) it falls back to the legacy per-channel neighbor-average path
/// so unusual sensors still decode rather than erroring.
#[cfg(feature = "raw")]
fn demosaic_raw(raw: &rawloader::RawImage) -> CodecResult<Vec<u8>> {
    // Color indices reported by `rawloader::CFA::color_at`.
    const RED: usize = 0;
    const GREEN: usize = 1;
    const BLUE: usize = 2;

    let width = raw.width;
    let height = raw.height;

    let data = raw_samples(raw)?;

    if raw.cpp == 3 {
        return Ok(linear_raw_to_rgba(raw, data));
    }

    if let Some(pattern) = detect_bayer_pattern(&raw.cfa) {
        // Fast path: bilinear demosaic via the public helper. Produces
        // an RGB buffer we expand to RGBA with opaque alpha. Normalize
        // each sample into the 0..65535 range first so the demosaic
        // helper sees a consistent scale regardless of the sensor's
        // native bit depth.
        let black = f32::from(raw.blacklevels[0]);
        let white = f32::from(raw.whitelevels[0]);
        let range = if white > black {
            white - black
        } else {
            65535.0
        };
        let normalized: Vec<u16> = data
            .iter()
            // `floor` keeps the truncating conversion: the helper rounds.
            .map(|&v| {
                skia_rs_core::cast::f32_to_u16_sat(
                    ((f32::from(v) - black) / range * 65535.0).floor(),
                )
            })
            .collect();
        let rgb = demosaic_bayer(&normalized, width, height, pattern);
        if rgb.len() != width * height * 3 {
            return Err(CodecError::DecodingError(
                "Bayer demosaic produced unexpected buffer size".into(),
            ));
        }
        let mut output = vec![0u8; width * height * 4];
        for i in 0..(width * height) {
            output[i * 4] = rgb[i * 3];
            output[i * 4 + 1] = rgb[i * 3 + 1];
            output[i * 4 + 2] = rgb[i * 3 + 2];
            output[i * 4 + 3] = 255;
        }
        return Ok(output);
    }

    // Fallback: unknown CFA layout. Sample direct channel + 3x3
    // neighbor average for the two missing channels — this is the
    // legacy path that predates the bilinear helper.
    let mut output = vec![0u8; width * height * 4];

    // Simple demosaicing - convert to grayscale for simplicity
    // A full implementation would do proper Bayer demosaicing
    let cfa = &raw.cfa;
    let black = f32::from(raw.blacklevels[0]);
    let white = f32::from(raw.whitelevels[0]);
    let range = if white > black {
        white - black
    } else {
        65535.0
    };
    let samples = RawCfaSamples {
        data,
        width,
        height,
        cfa,
        black,
        range,
    };

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let out_idx = idx * 4;

            // Get color index at this position (returns 0, 1, or 2)
            let color = cfa.color_at(y, x);

            // Get raw value normalized to 0-255
            let raw_val = f32::from(data[idx]);
            // `floor` keeps the truncating conversion: the helper rounds.
            let normalized =
                skia_rs_core::cast::f32_to_u8_sat(((raw_val - black) / range * 255.0).floor());

            // Simple nearest-neighbor for demo purposes
            match color {
                RED => {
                    output[out_idx] = normalized;
                    output[out_idx + 1] = samples.neighbor_avg(x, y, GREEN);
                    output[out_idx + 2] = samples.neighbor_avg(x, y, BLUE);
                }
                GREEN => {
                    output[out_idx] = samples.neighbor_avg(x, y, RED);
                    output[out_idx + 1] = normalized;
                    output[out_idx + 2] = samples.neighbor_avg(x, y, BLUE);
                }
                BLUE => {
                    output[out_idx] = samples.neighbor_avg(x, y, RED);
                    output[out_idx + 1] = samples.neighbor_avg(x, y, GREEN);
                    output[out_idx + 2] = normalized;
                }
                _ => {
                    // Unknown CFA pattern, just use grayscale
                    output[out_idx] = normalized;
                    output[out_idx + 1] = normalized;
                    output[out_idx + 2] = normalized;
                }
            }
            output[out_idx + 3] = 255; // Alpha
        }
    }

    Ok(output)
}

/// The integer samples of `raw`, checked to hold `cpp` (one or three)
/// samples per pixel.
#[cfg(feature = "raw")]
fn raw_samples(raw: &rawloader::RawImage) -> CodecResult<&[u16]> {
    let data = match &raw.data {
        rawloader::RawImageData::Integer(d) => d,
        rawloader::RawImageData::Float(_) => {
            return Err(CodecError::Unsupported(
                "Float RAW data not yet supported".into(),
            ));
        }
    };

    // One sample per pixel is a color filter array mosaic; three is RGB
    // already (a linear DNG, `PhotometricInterpretation` LinearRaw, such as
    // ProRAW), which needs no demosaic.
    if raw.cpp != 1 && raw.cpp != 3 {
        return Err(CodecError::Unsupported(format!(
            "RAW images with {} samples per pixel are not supported",
            raw.cpp
        )));
    }

    // The loops below index `cpp` samples per pixel; a decoder that hands
    // back fewer samples than its header declared must not panic.
    if raw
        .width
        .checked_mul(raw.height)
        .and_then(|n| n.checked_mul(raw.cpp))
        != Some(data.len())
        || data.is_empty()
    {
        return Err(CodecError::InvalidData(
            "RAW sample count does not match the sensor dimensions".into(),
        ));
    }
    Ok(data)
}

/// RGBA from the RGB samples of a linear RAW image (three per pixel),
/// each channel scaled from its black..white range to 0..255 as the mosaic
/// paths of [`demosaic_raw`] do.
#[cfg(feature = "raw")]
fn linear_raw_to_rgba(raw: &rawloader::RawImage, data: &[u16]) -> Vec<u8> {
    let mut output = Vec::with_capacity(data.len() / 3 * 4);
    for rgb in data.as_chunks::<3>().0 {
        for (c, &v) in rgb.iter().enumerate() {
            let black = f32::from(raw.blacklevels[c]);
            let white = f32::from(raw.whitelevels[c]);
            let range = if white > black {
                white - black
            } else {
                65535.0
            };
            // `floor` keeps the truncating conversion: the helper rounds.
            output.push(skia_rs_core::cast::f32_to_u8_sat(
                ((f32::from(v) - black) / range * 255.0).floor(),
            ));
        }
        output.push(255);
    }
    output
}

/// The sensor samples and normalization parameters shared by every
/// neighborhood lookup of the legacy (non-Bayer) RAW demosaic path.
#[cfg(feature = "raw")]
struct RawCfaSamples<'a> {
    /// Sensor samples in row-major order, `width * height` long.
    data: &'a [u16],
    /// Sensor width in samples.
    width: usize,
    /// Sensor height in samples.
    height: usize,
    /// Color filter array layout of the sensor.
    cfa: &'a rawloader::CFA,
    /// Black level subtracted from every sample.
    black: f32,
    /// White level minus black level.
    range: f32,
}

#[cfg(feature = "raw")]
impl RawCfaSamples<'_> {
    /// Average, scaled to 0-255, of the samples of color index
    /// `target_color` in the 3x3 neighborhood of `(x, y)`, clipped to the
    /// image. Returns mid-gray when the neighborhood holds no such sample.
    fn neighbor_avg(&self, x: usize, y: usize, target_color: usize) -> u8 {
        let mut sum = 0.0;
        // At most nine neighbors, so the count converts to `f32` losslessly.
        let mut count = 0u8;

        // Check the 3x3 neighborhood, rows first, clipped to the image.
        let last_x = (x + 1).min(self.width.saturating_sub(1));
        let last_y = (y + 1).min(self.height.saturating_sub(1));
        for ny in y.saturating_sub(1)..=last_y {
            for nx in x.saturating_sub(1)..=last_x {
                if self.cfa.color_at(ny, nx) == target_color {
                    let raw_val = f32::from(self.data[ny * self.width + nx]);
                    sum = ((raw_val - self.black) / self.range).mul_add(255.0, sum);
                    count += 1;
                }
            }
        }

        if count > 0 {
            // `floor` keeps the truncating conversion: the helper rounds.
            skia_rs_core::cast::f32_to_u8_sat((sum / f32::from(count)).floor())
        } else {
            128 // Fallback if no neighbors found
        }
    }
}

/// Read a RAW file's sensor dimensions from its headers without
/// allocating or decoding the pixel data (`rawloader`'s "dummy" decode).
#[cfg(feature = "raw")]
fn probe_raw_dimensions(data: &[u8]) -> CodecResult<(usize, usize)> {
    catch_decoder_panic("RAW", || {
        let mut cursor = std::io::Cursor::new(data);
        let raw = rawloader::decode_dummy(&mut cursor)
            .map_err(|e| CodecError::DecodingError(format!("RAW decode error: {e:?}")))?;
        Ok((raw.width, raw.height))
    })
}

/// Get RAW dimensions from data.
#[cfg(feature = "raw")]
fn get_raw_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    let (width, height) = probe_raw_dimensions(data)?;
    Ok((
        i32::try_from(width).unwrap_or(i32::MAX),
        i32::try_from(height).unwrap_or(i32::MAX),
    ))
}

#[cfg(not(feature = "raw"))]
fn get_raw_dimensions(_data: &[u8]) -> CodecResult<(i32, i32)> {
    Err(CodecError::Unsupported(
        "RAW support requires the 'raw' feature".into(),
    ))
}

// =============================================================================
// Utility Functions
// =============================================================================

/// Decode an image from bytes, auto-detecting the format.
///
/// # Errors
/// Returns [`CodecError::Unsupported`] if the format cannot be detected
/// from `data`, or the detected format's decoder error otherwise.
pub fn decode_image(data: &[u8]) -> CodecResult<Image> {
    let format = ImageFormat::from_magic(data);

    match format {
        ImageFormat::Png => PngDecoder::new().decode_bytes(data),
        ImageFormat::Jpeg => JpegDecoder::new().decode_bytes(data),
        ImageFormat::Gif => GifDecoder::new().decode_bytes(data),
        ImageFormat::WebP => WebpDecoder::new().decode_bytes(data),
        ImageFormat::Bmp => BmpDecoder::new().decode_bytes(data),
        ImageFormat::Ico => IcoDecoder::new().decode_bytes(data),
        ImageFormat::Wbmp => WbmpDecoder::new().decode_bytes(data),
        ImageFormat::Avif => AvifDecoder::new().decode_bytes(data),
        ImageFormat::Raw => RawDecoder::new().decode_bytes(data),
        ImageFormat::Unknown => Err(CodecError::Unsupported(format!(
            "Format {format:?} not supported"
        ))),
    }
}

/// Get the image dimensions without fully decoding.
///
/// # Errors
/// Returns [`CodecError::Unsupported`] if the format cannot be detected
/// or has no dimension probe, or the detected format's probe error
/// otherwise.
pub fn get_image_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    let format = ImageFormat::from_magic(data);

    match format {
        ImageFormat::Png => get_png_dimensions(data),
        ImageFormat::Jpeg => get_jpeg_dimensions(data),
        ImageFormat::Gif => get_gif_dimensions(data),
        ImageFormat::WebP => get_webp_dimensions(data),
        ImageFormat::Bmp => get_bmp_dimensions(data),
        ImageFormat::Ico => get_ico_dimensions(data),
        ImageFormat::Wbmp => get_wbmp_dimensions(data),
        ImageFormat::Avif => get_avif_dimensions(data),
        ImageFormat::Raw => get_raw_dimensions(data),
        ImageFormat::Unknown => Err(CodecError::Unsupported(format!(
            "Format {format:?} not supported"
        ))),
    }
}

/// Read the logical-screen size from a GIF header (`"GIF8?a"` followed by
/// little-endian u16 width and height).
fn get_gif_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    let Some(header) = data.get(6..10) else {
        return Err(CodecError::InvalidData("GIF too short".into()));
    };
    let width = u16::from_le_bytes([header[0], header[1]]);
    let height = u16::from_le_bytes([header[2], header[3]]);
    Ok((i32::from(width), i32::from(height)))
}

/// Read the canvas size from a WebP container without decoding.
///
/// Handles the three first-chunk layouts of a RIFF/WEBP file:
/// - `VP8X` (extended): 24-bit `canvas width - 1` / `canvas height - 1`.
/// - `VP8L` (lossless): signature byte `0x2F`, then 14-bit `width - 1` and
///   14-bit `height - 1` packed little-endian.
/// - `VP8 ` (lossy): 3-byte frame tag, start code `9D 01 2A`, then 14-bit
///   width and 14-bit height (the top two bits of each u16 are scale bits).
fn get_webp_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    let truncated = || CodecError::InvalidData("WebP header truncated".into());
    if data.len() < 16 || !data.starts_with(b"RIFF") || &data[8..12] != b"WEBP" {
        return Err(CodecError::InvalidData("Invalid WebP signature".into()));
    }
    let (width, height) = match &data[12..16] {
        b"VP8X" => {
            let b = data.get(24..30).ok_or_else(truncated)?;
            (
                u32::from_le_bytes([b[0], b[1], b[2], 0]) + 1,
                u32::from_le_bytes([b[3], b[4], b[5], 0]) + 1,
            )
        }
        b"VP8L" => {
            let b = data.get(20..25).ok_or_else(truncated)?;
            if b[0] != 0x2F {
                return Err(CodecError::InvalidData(
                    "Invalid WebP lossless signature".into(),
                ));
            }
            let bits = u32::from_le_bytes([b[1], b[2], b[3], b[4]]);
            ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
        }
        b"VP8 " => {
            let b = data.get(23..30).ok_or_else(truncated)?;
            if b[..3] != [0x9D, 0x01, 0x2A] {
                return Err(CodecError::InvalidData(
                    "Invalid WebP lossy start code".into(),
                ));
            }
            (
                u32::from(u16::from_le_bytes([b[3], b[4]]) & 0x3FFF),
                u32::from(u16::from_le_bytes([b[5], b[6]]) & 0x3FFF),
            )
        }
        _ => {
            return Err(CodecError::InvalidData(
                "Unrecognized WebP bitstream chunk".into(),
            ));
        }
    };
    Ok((
        i32::try_from(width).unwrap_or(i32::MAX),
        i32::try_from(height).unwrap_or(i32::MAX),
    ))
}

fn get_png_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    // PNG IHDR chunk starts at byte 8, width at offset 16, height at offset 20
    if data.len() < 24 {
        return Err(CodecError::InvalidData("PNG too short".into()));
    }

    let width = i32::try_from(u32::from_be_bytes([data[16], data[17], data[18], data[19]]))
        .map_err(|_| CodecError::InvalidData("PNG width exceeds i32 range".into()))?;
    let height = i32::try_from(u32::from_be_bytes([data[20], data[21], data[22], data[23]]))
        .map_err(|_| CodecError::InvalidData("PNG height exceeds i32 range".into()))?;

    Ok((width, height))
}

/// Returns true if `marker` is a Start-Of-Frame marker that carries frame
/// dimensions. SOF markers span C0-CF *except* C4 (DHT), C8 (JPG), and CC
/// (DAC), which are not frame headers.
const fn is_jpeg_sof_marker(marker: u8) -> bool {
    matches!(marker,
        0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF)
}

fn get_jpeg_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    // Walk the marker stream looking for any SOF header. Each marker is
    // `0xFF` followed by a marker byte; multiple `0xFF` fill bytes may
    // precede the marker byte.
    let mut i = 2;
    while i + 1 < data.len() {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        // Consume any run of 0xFF fill bytes.
        let mut marker = data[i + 1];
        let mut j = i + 1;
        while marker == 0xFF && j + 1 < data.len() {
            j += 1;
            marker = data[j];
        }

        // Standalone markers have no length payload: TEM (0x01) and
        // SOI/EOI/RST0-7 (0xD0-0xD9). Also skip padding 0x00.
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD9).contains(&marker) {
            i = j + 1;
            continue;
        }

        // All remaining markers carry a 2-byte big-endian segment length
        // (which includes the length field itself).
        if j + 3 >= data.len() {
            break;
        }
        let len = u16::from_be_bytes([data[j + 1], data[j + 2]]) as usize;

        if is_jpeg_sof_marker(marker) {
            // Layout from the marker byte at `j`: length(2) at j+1..j+3,
            // then the SOF payload precision(1) height(2) width(2).
            if j + 7 < data.len() {
                let height = i32::from(u16::from_be_bytes([data[j + 4], data[j + 5]]));
                let width = i32::from(u16::from_be_bytes([data[j + 6], data[j + 7]]));
                return Ok((width, height));
            }
            break;
        }

        if len < 2 {
            break;
        }
        i = j + 1 + len;
    }

    Err(CodecError::InvalidData(
        "Could not find JPEG dimensions".into(),
    ))
}

fn get_bmp_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    if data.len() < 26 {
        return Err(CodecError::InvalidData("BMP too short".into()));
    }

    let width = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    // Height is signed (negative = top-down). Use `unsigned_abs` so
    // `i32::MIN` does not panic (`.abs()` would overflow); its magnitude
    // (2^31) doesn't fit back in `i32`, so saturate to `i32::MAX` rather
    // than wrapping back to a negative value.
    let height_abs = i32::from_le_bytes([data[22], data[23], data[24], data[25]]).unsigned_abs();
    let height = i32::try_from(height_abs).unwrap_or(i32::MAX);

    Ok((width, height))
}

fn get_ico_dimensions(data: &[u8]) -> CodecResult<(i32, i32)> {
    // The directory's one-byte width/height fields are only a hint (and
    // cannot express more than 256): what the decoder produces is the
    // embedded image, so its own header is what is read here. The directory
    // may announce any size for an embedded image of any other size.
    let image_data = ico_best_image(data)?;
    if ico_image_is_png(image_data) {
        return get_png_dimensions(image_data);
    }
    let (width, height) = ico_bmp_dimensions(image_data)?;
    let dimension = |v: usize| {
        i32::try_from(v).map_err(|_| CodecError::InvalidData("Invalid ICO BMP dimensions".into()))
    };
    Ok((dimension(width)?, dimension(height)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_detection() {
        // PNG magic bytes
        let png = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        assert_eq!(ImageFormat::from_magic(&png), ImageFormat::Png);

        // JPEG magic bytes (need at least 8 bytes for magic detection)
        let jpeg = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46];
        assert_eq!(ImageFormat::from_magic(&jpeg), ImageFormat::Jpeg);

        // GIF magic bytes (need at least 8 bytes)
        let gif = b"GIF89a\x00\x00";
        assert_eq!(ImageFormat::from_magic(gif), ImageFormat::Gif);

        // WebP magic bytes
        let webp = b"RIFF\x00\x00\x00\x00WEBP";
        assert_eq!(ImageFormat::from_magic(webp), ImageFormat::WebP);

        // BMP magic bytes
        let bmp = b"BM\x00\x00\x00\x00\x00\x00";
        assert_eq!(ImageFormat::from_magic(bmp), ImageFormat::Bmp);

        // ICO magic bytes
        let ico = [0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x10, 0x10];
        assert_eq!(ImageFormat::from_magic(&ico), ImageFormat::Ico);

        // Unknown
        let unknown = [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(ImageFormat::from_magic(&unknown), ImageFormat::Unknown);
    }

    #[test]
    fn test_format_extensions() {
        assert_eq!(ImageFormat::Png.extension(), "png");
        assert_eq!(ImageFormat::Jpeg.extension(), "jpg");
        assert_eq!(ImageFormat::Gif.extension(), "gif");
        assert_eq!(ImageFormat::Bmp.extension(), "bmp");
        assert_eq!(ImageFormat::Ico.extension(), "ico");
    }

    #[test]
    fn test_format_mime_types() {
        assert_eq!(ImageFormat::Png.mime_type(), "image/png");
        assert_eq!(ImageFormat::Jpeg.mime_type(), "image/jpeg");
        assert_eq!(ImageFormat::Bmp.mime_type(), "image/bmp");
        assert_eq!(ImageFormat::Ico.mime_type(), "image/x-icon");
    }

    #[test]
    fn test_encoder_quality() {
        let q = EncoderQuality::new(75);
        assert_eq!(q.value(), 75);

        let q_over = EncoderQuality::new(150);
        assert_eq!(q_over.value(), 100);
    }

    #[test]
    fn test_bmp_encode_decode_roundtrip() {
        // 2x2 with a distinct color per pixel, so channel order, row order
        // (BMP is bottom-up) and stride mistakes all change the result.
        let pixels = vec![
            255, 0, 0, 255, // Red
            0, 255, 0, 255, // Green
            0, 0, 255, 255, // Blue
            255, 255, 0, 255, // Yellow
        ];
        let image = rgba_image(2, 2, pixels.clone(), skia_rs_core::AlphaType::Unpremul);

        let bmp_bytes = BmpEncoder::new().encode_bytes(&image).unwrap();
        assert_eq!(ImageFormat::from_magic(&bmp_bytes), ImageFormat::Bmp);

        // The declared file size must match what was written.
        let declared = u32::from_le_bytes([bmp_bytes[2], bmp_bytes[3], bmp_bytes[4], bmp_bytes[5]]);
        assert_eq!(usize::try_from(declared).unwrap(), bmp_bytes.len());

        let round_tripped = BmpDecoder::new().decode_bytes(&bmp_bytes).unwrap();
        assert_eq!(round_tripped.dimensions(), (2, 2));
        assert_eq!(round_tripped.peek_pixels().unwrap(), &pixels[..]);
    }

    #[test]
    fn test_bmp_dimensions() {
        // Create a simple BMP header for a 100x50 image
        let mut bmp = vec![0u8; 54];
        bmp[0] = b'B';
        bmp[1] = b'M';
        // Width at offset 18-21
        bmp[18..22].copy_from_slice(&100i32.to_le_bytes());
        // Height at offset 22-25
        bmp[22..26].copy_from_slice(&50i32.to_le_bytes());

        let dims = get_bmp_dimensions(&bmp).unwrap();
        assert_eq!(dims, (100, 50));
    }

    /// Build a small checkerboard Image for round-trip tests.
    fn test_checkerboard(w: i32, h: i32) -> Image {
        let info = crate::ImageInfo::new(
            w,
            h,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Unpremul,
        );
        let w_usize = usize::try_from(w).unwrap();
        let h_usize = usize::try_from(h).unwrap();
        let row_bytes = w_usize * 4;
        let mut pixels = vec![0u8; h_usize * row_bytes];
        for y in 0..h_usize {
            for x in 0..w_usize {
                let off = y * row_bytes + x * 4;
                let on = ((x + y) & 1) == 0;
                pixels[off] = if on { 255 } else { 0 };
                pixels[off + 1] = if on { 0 } else { 255 };
                pixels[off + 2] = 0;
                pixels[off + 3] = 255;
            }
        }
        Image::from_raster_data_owned(info, pixels, row_bytes).unwrap()
    }

    #[cfg(feature = "png")]
    #[test]
    fn test_png_encode_decode_roundtrip() {
        let image = test_checkerboard(4, 4);
        let encoded = PngEncoder::new().encode_bytes(&image).unwrap();
        assert_eq!(ImageFormat::from_magic(&encoded), ImageFormat::Png);

        let decoded = PngDecoder::new().decode_bytes(&encoded).unwrap();
        assert_eq!(decoded.dimensions(), (4, 4));

        // PNG is lossless; pixel values should survive exactly. Alpha
        // interpretation may differ, so compare RGB channels per pixel.
        let src_pixels = image.peek_pixels().unwrap();
        let dst_pixels = decoded.peek_pixels().unwrap();
        for y in 0..4 {
            for x in 0..4 {
                let src_off = (y * 4 + x) * 4;
                let dst_off = (y * 4 + x) * 4;
                assert_eq!(
                    src_pixels[src_off..src_off + 3],
                    dst_pixels[dst_off..dst_off + 3],
                    "pixel mismatch at ({x}, {y})"
                );
            }
        }
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn test_jpeg_encode_decode_roundtrip() {
        // JPEG is lossy, so use a solid color (no high-frequency content)
        // and require every decoded pixel to land close to it. This catches
        // channel-order and stride bugs that a dimensions-only check misses.
        let mut pixels = Vec::new();
        for _ in 0..16 * 16 {
            pixels.extend_from_slice(&[200, 100, 50, 255]);
        }
        let image = rgba_image(16, 16, pixels, skia_rs_core::AlphaType::Opaque);
        let encoded = JpegEncoder::new().encode_bytes(&image).unwrap();
        assert_eq!(ImageFormat::from_magic(&encoded), ImageFormat::Jpeg);

        let decoded = JpegDecoder::new().decode_bytes(&encoded).unwrap();
        assert_eq!(decoded.dimensions(), (16, 16));
        assert!(decoded.is_opaque());
        for px in decoded.peek_pixels().unwrap().as_chunks::<4>().0 {
            assert!(px[0].abs_diff(200) <= 8, "red {}", px[0]);
            assert!(px[1].abs_diff(100) <= 8, "green {}", px[1]);
            assert!(px[2].abs_diff(50) <= 8, "blue {}", px[2]);
            assert_eq!(px[3], 255);
        }
    }

    #[cfg(feature = "webp")]
    #[test]
    fn test_webp_encode_decode_roundtrip() {
        let image = test_checkerboard(8, 8);
        let encoded = WebpEncoder::lossless().encode_bytes(&image).unwrap();
        assert_eq!(ImageFormat::from_magic(&encoded), ImageFormat::WebP);
        assert_eq!(get_image_dimensions(&encoded).unwrap(), (8, 8));

        let decoded = WebpDecoder::new().decode_bytes(&encoded).unwrap();
        assert_eq!(decoded.dimensions(), (8, 8));
        // Lossless: pixel values must survive exactly.
        assert_eq!(decoded.peek_pixels().unwrap(), image.peek_pixels().unwrap());
    }

    #[cfg(feature = "webp")]
    #[test]
    fn test_webp_lossy_roundtrip_dimensions() {
        let image = test_checkerboard(16, 16);
        let encoded = WebpEncoder::new().encode_bytes(&image).unwrap();
        assert_eq!(ImageFormat::from_magic(&encoded), ImageFormat::WebP);

        let decoded = WebpDecoder::new().decode_bytes(&encoded).unwrap();
        assert_eq!(decoded.dimensions(), (16, 16));
    }

    /// WebP caps each dimension at 16383; a wider image must be reported
    /// as an encoding error, not panic inside the `webp` crate's
    /// `unwrap` of libwebp's `VP8_ENC_ERROR_BAD_DIMENSION`.
    #[cfg(feature = "webp")]
    #[test]
    fn test_webp_encode_rejects_oversized_dimension() {
        for encoder in [WebpEncoder::new(), WebpEncoder::lossless()] {
            let wide = rgba_image(
                16_384,
                1,
                vec![0; 16_384 * 4],
                skia_rs_core::AlphaType::Unpremul,
            );
            let err = encoder.encode_bytes(&wide).unwrap_err();
            assert!(matches!(err, CodecError::EncodingError(_)), "got {err}");
            let tall = rgba_image(
                1,
                16_384,
                vec![0; 16_384 * 4],
                skia_rs_core::AlphaType::Unpremul,
            );
            assert!(encoder.encode_bytes(&tall).is_err());
            // The format maximum itself still encodes.
            let max = rgba_image(
                16_383,
                1,
                vec![0; 16_383 * 4],
                skia_rs_core::AlphaType::Unpremul,
            );
            assert!(encoder.encode_bytes(&max).is_ok());
        }
    }

    #[test]
    fn test_wbmp_encode_decode_roundtrip() {
        // WBMP is 1-bit: the checkerboard's red texels (luma 76) threshold
        // to black and its green texels (luma 149) to white. A 5-wide image
        // also exercises the partial final byte of each bit row.
        let image = test_checkerboard(5, 3);
        let mut buf = Vec::new();
        WbmpEncoder::new().encode(&image, &mut buf).unwrap();
        let decoded = WbmpDecoder::new().decode_bytes(&buf).unwrap();
        assert_eq!(decoded.dimensions(), (5, 3));
        let px = decoded.peek_pixels().unwrap();
        for y in 0..3usize {
            for x in 0..5usize {
                let expected = if (x + y) & 1 == 0 { 0 } else { 255 };
                let off = (y * 5 + x) * 4;
                assert_eq!(
                    &px[off..off + 4],
                    &[expected, expected, expected, 255],
                    "pixel ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn test_demosaic_bayer_uniform_saturated() {
        // All-white Bayer input → every output pixel should be close to
        // white in all three channels after bilinear interpolation.
        let raw = vec![0xFFFFu16; 4 * 4];
        let rgb = demosaic_bayer_rggb(&raw, 4, 4);
        assert_eq!(rgb.len(), 4 * 4 * 3);
        for (i, chunk) in rgb.as_chunks::<3>().0.iter().enumerate() {
            assert!(chunk[0] > 200, "r too dim at pixel {}: {}", i, chunk[0]);
            assert!(chunk[1] > 200, "g too dim at pixel {}: {}", i, chunk[1]);
            assert!(chunk[2] > 200, "b too dim at pixel {}: {}", i, chunk[2]);
        }
    }

    #[test]
    fn test_demosaic_bayer_zero_input() {
        // All-black Bayer input should produce an all-black RGB buffer.
        let raw = vec![0u16; 4 * 4];
        let rgb = demosaic_bayer_rggb(&raw, 4, 4);
        assert!(rgb.iter().all(|&v| v == 0), "zero input should be black");
    }

    #[test]
    fn test_demosaic_bayer_preserves_direct_channel() {
        // RGGB layout on a 6x6 canvas: (even, even)=R, (odd, even)=G,
        // (even, odd)=G, (odd, odd)=B. Put 0xFF00 at every R position,
        // 0 elsewhere. Pick an interior R pixel (2, 2) so clamp-to-edge
        // artifacts at the border do not pollute the assertion.
        let w = 6;
        let h = 6;
        let mut raw = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                if x % 2 == 0 && y % 2 == 0 {
                    raw[y * w + x] = 0xFF00;
                }
            }
        }
        let rgb = demosaic_bayer_rggb(&raw, w, h);

        // Interior R pixel at (2, 2).
        let off = (2 * w + 2) * 3;
        // Direct R sample survives: 0xFF00 >> 8 = 0xFF.
        assert_eq!(rgb[off], 0xFF);
        // At an R pixel, G comes from the four N/S/E/W neighbors — all
        // G positions, which are zero.
        assert_eq!(rgb[off + 1], 0);
        // B comes from the four diagonal neighbors — all B positions,
        // also zero.
        assert_eq!(rgb[off + 2], 0);

        // An interior G pixel at (3, 2): its direct sample is 0 (G
        // positions hold 0). Horizontal neighbors (2, 2) and (4, 2) are
        // R-positions with 0xFF00, vertical neighbors (3, 1) and (3, 3)
        // are B positions with 0. So R should be ~0xFF and B should be 0.
        let goff = (2 * w + 3) * 3;
        assert!(rgb[goff] > 0xF0, "G pixel R should be close to 0xFF");
        assert_eq!(rgb[goff + 1], 0);
        assert_eq!(rgb[goff + 2], 0);
    }

    #[test]
    fn test_demosaic_bayer_overflowing_dimensions_return_empty() {
        // `width * height` overflows `usize`: no panic, no output.
        let raw = [0u16; 4];
        for width in [usize::MAX, usize::MAX / 2 + 1] {
            let rgb = demosaic_bayer(&raw, width, 2, BayerPattern::Rggb);
            assert_eq!(rgb, [] as [u8; 0]);
        }
    }

    #[test]
    fn test_demosaic_bayer_mismatched_length_returns_empty() {
        // Mismatched size is a pre-condition violation; return empty
        // rather than panicking.
        let raw = vec![0u16; 10];
        let rgb = demosaic_bayer_rggb(&raw, 4, 4);
        assert_eq!(rgb, [] as [u8; 0]);
    }

    #[cfg(feature = "gif")]
    #[test]
    fn test_gif_decode_animated_returns_multiple_frames() {
        // Build a minimal 2-frame GIF in memory using the gif encoder.
        let mut buf: Vec<u8> = Vec::new();
        {
            use gif::{Encoder, Frame, Repeat};
            let palette = [0, 0, 0, 255, 255, 255]; // black, white
            let mut encoder = Encoder::new(&mut buf, 2, 2, &palette).unwrap();
            encoder.set_repeat(Repeat::Infinite).unwrap();

            // Frame 0: all-black, 50ms.
            let f0 = Frame {
                width: 2,
                height: 2,
                buffer: std::borrow::Cow::Borrowed(&[0u8; 4]),
                delay: 5, // 5 * 10ms = 50ms
                ..Frame::default()
            };
            encoder.write_frame(&f0).unwrap();

            // Frame 1: all-white, 100ms.
            let f1 = Frame {
                width: 2,
                height: 2,
                buffer: std::borrow::Cow::Borrowed(&[1u8; 4]),
                delay: 10,
                ..Frame::default()
            };
            encoder.write_frame(&f1).unwrap();
        }

        let animated = GifDecoder::new().decode_animated(&buf).unwrap();
        assert_eq!(animated.frame_count(), 2);
        assert_eq!(animated.loop_count, crate::LoopCount::Infinite);
        assert_eq!(animated.frames[0].delay.as_millis(), 50);
        assert_eq!(animated.frames[1].delay.as_millis(), 100);
        assert_eq!(animated.total_duration().as_millis(), 150);
    }

    #[cfg(feature = "png")]
    #[test]
    fn test_png_without_iccp_chunk_has_no_color_space() {
        // PngEncoder does not emit an iCCP chunk, so a round-tripped
        // image must have `color_space == None`.
        let image = test_checkerboard(4, 4);
        let encoded = PngEncoder::new().encode_bytes(&image).unwrap();
        let decoded = PngDecoder::new().decode_bytes(&encoded).unwrap();
        assert!(decoded.color_space().is_none());
    }

    #[cfg(feature = "png")]
    #[test]
    fn test_png_with_iccp_chunk_populates_color_space() {
        // Build a valid ICC profile (sRGB, 128-byte header with "acsp"
        // signature) and inject it via the png crate's encoder.
        let mut icc = vec![0u8; 128];
        // Signature at bytes 36..40.
        icc[36..40].copy_from_slice(b"acsp");
        // Profile class 'mntr' (display) at bytes 12..16.
        icc[12..16].copy_from_slice(b"mntr");
        // Color space 'RGB ' at bytes 16..20.
        icc[16..20].copy_from_slice(b"RGB ");
        // PCS 'XYZ ' at bytes 20..24.
        icc[20..24].copy_from_slice(b"XYZ ");

        // Encode a 2x2 PNG with the synthetic iCCP profile. The png
        // crate's encoder does not expose a setter for the iCCP chunk,
        // but the underlying `Info` struct carries a public
        // `icc_profile` field that the encoder writes through. Build an
        // `Info` with the profile attached and hand it to `with_info`.
        let mut out: Vec<u8> = Vec::new();
        {
            let mut info = png::Info::with_size(2, 2);
            info.color_type = png::ColorType::Rgba;
            info.bit_depth = png::BitDepth::Eight;
            info.icc_profile = Some(std::borrow::Cow::Owned(icc));
            let encoder = png::Encoder::with_info(&mut out, info).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[0u8; 16]).unwrap();
        }

        let decoded = PngDecoder::new().decode_bytes(&out).unwrap();
        // IccProfile::from_bytes falls back to sRGB when the tag table
        // is unparseable (our synthetic profile has no tags), so the
        // ColorSpace itself is present and equals sRGB. The salient
        // check is that `color_space.is_some()` — i.e. the codec did
        // read the chunk and route it through the parser.
        assert!(
            decoded.color_space().is_some(),
            "iCCP chunk should populate ImageInfo.color_space"
        );
    }

    // ---- PNG palette / bit-depth decode (EXPAND | STRIP_16) --------------

    /// Encode a paletted PNG-8 fixture in memory: a 2x2 image whose four
    /// pixels index four distinct palette colors. With the default
    /// `IDENTITY` transform the decoder would hand back raw indices
    /// (single-channel); EXPAND must turn these into RGB.
    #[cfg(feature = "png")]
    #[test]
    fn test_png_palette8_decodes_to_rgb() {
        let palette = vec![
            255, 0, 0, // 0 red
            0, 255, 0, // 1 green
            0, 0, 255, // 2 blue
            255, 255, 0, // 3 yellow
        ];
        let mut out: Vec<u8> = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, 2, 2);
            encoder.set_color(png::ColorType::Indexed);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.set_palette(palette);
            let mut w = encoder.write_header().unwrap();
            // Indices: (0,0)=0 (1,0)=1 / (0,1)=2 (1,1)=3
            w.write_image_data(&[0, 1, 2, 3]).unwrap();
        }

        let decoded = PngDecoder::new().decode_bytes(&out).unwrap();
        assert_eq!(decoded.dimensions(), (2, 2));
        let px = decoded.peek_pixels().unwrap();
        assert_eq!(&px[0..4], &[255, 0, 0, 255], "index 0 -> red");
        assert_eq!(&px[4..8], &[0, 255, 0, 255], "index 1 -> green");
        assert_eq!(&px[8..12], &[0, 0, 255, 255], "index 2 -> blue");
        assert_eq!(&px[12..16], &[255, 255, 0, 255], "index 3 -> yellow");
    }

    /// A 16-bit-per-channel RGB PNG must decode via `STRIP_16` to the high
    /// byte of each sample. Without the transform, the `png` crate yields a
    /// 6-byte-per-pixel buffer our RGBA8 path cannot interpret.
    #[cfg(feature = "png")]
    #[test]
    fn test_png_rgb16_strips_to_high_byte() {
        let mut out: Vec<u8> = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, 1, 1);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Sixteen);
            let mut w = encoder.write_header().unwrap();
            // One pixel, big-endian 16-bit R=0x1234 G=0x5678 B=0x9ABC.
            w.write_image_data(&[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC])
                .unwrap();
        }

        let decoded = PngDecoder::new().decode_bytes(&out).unwrap();
        let px = decoded.peek_pixels().unwrap();
        // STRIP_16 keeps the most-significant byte of each channel.
        assert_eq!(&px[0..4], &[0x12, 0x56, 0x9A, 255]);
    }

    /// A 4-bit grayscale PNG must expand to 8-bit gray. The `png` crate
    /// scales sub-8-bit samples by `255 / (2^depth - 1)` (= 17 for 4-bit),
    /// so index 0 -> 0, 15 -> 255, 8 -> 136.
    #[cfg(feature = "png")]
    #[test]
    fn test_png_gray4_expands_to_8bit() {
        let mut out: Vec<u8> = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, 2, 1);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Four);
            let mut w = encoder.write_header().unwrap();
            // Two 4-bit samples packed into one byte: 0x0F -> (0, 15).
            w.write_image_data(&[0x0F]).unwrap();
        }

        let decoded = PngDecoder::new().decode_bytes(&out).unwrap();
        assert_eq!(decoded.dimensions(), (2, 1));
        let px = decoded.peek_pixels().unwrap();
        assert_eq!(&px[0..4], &[0, 0, 0, 255], "gray 0 -> black");
        assert_eq!(&px[4..8], &[255, 255, 255, 255], "gray 15 -> white");
    }

    // ---- Encoder unpremultiplication ------------------------------------

    /// Encoders must store straight (unpremultiplied) alpha. A premultiplied
    /// source (50% red stored as r==a==128) must round-trip through PNG back
    /// to unpremultiplied red (255, 0, 0, 128).
    #[cfg(feature = "png")]
    #[test]
    fn test_png_encode_unpremultiplies() {
        // Premultiplied 50% red: r = premul(255, a=128) = 128.
        let info = crate::ImageInfo::new(
            1,
            1,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        let image = Image::from_raster_data_owned(info, vec![128, 0, 0, 128], 4).unwrap();

        let encoded = PngEncoder::new().encode_bytes(&image).unwrap();
        let decoded = PngDecoder::new().decode_bytes(&encoded).unwrap();
        let px = decoded.peek_pixels().unwrap();
        // Unpremultiplying 128 with alpha 128 restores ~255.
        assert!(
            px[0] >= 253,
            "R should unpremultiply back to ~255, got {}",
            px[0]
        );
        assert_eq!(px[3], 128, "alpha preserved");
    }

    /// Differential check for the shared premul rounding landed in core:
    /// premul(200, a=130) must round to 102 (`SkMulDiv255Round`), not truncate
    /// to 101.
    #[test]
    fn test_premul_rounding_matches_skia() {
        let mut px = vec![200u8, 200, 200, 130];
        skia_rs_core::premultiply_in_place(&mut px);
        assert_eq!(px[0], 102, "premul(200, 130) rounds to 102");
    }

    // ---- BMP 32-bit alpha / bitfields -----------------------------------

    /// Build a standalone 32-bit `BI_RGB` BMP by hand (BITMAPINFOHEADER). The
    /// stored 4th byte is 0 (padding), but `SkBmpCodec` treats standalone
    /// 32-bit `BI_RGB` as opaque (kBGRX), so decoded alpha must be 255.
    #[test]
    fn test_bmp_32bit_bi_rgb_is_opaque() {
        let mut bmp = build_bmp_header(1, 1, 32, 0);
        // One pixel: B=10 G=20 R=30 X=0.
        bmp.extend_from_slice(&[10, 20, 30, 0]);

        let decoded = decode_bmp(&bmp).unwrap();
        let px = decoded.peek_pixels().unwrap();
        assert_eq!(
            &px[0..4],
            &[30, 20, 10, 255],
            "BI_RGB 4th byte ignored -> opaque"
        );
    }

    /// A 32-bit `BI_BITFIELDS` BMP with explicit RGBA masks must honor them.
    #[test]
    fn test_bmp_32bit_bitfields_applies_masks() {
        // Masks: R=0x00FF0000 G=0x0000FF00 B=0x000000FF A=0xFF000000.
        // Header size 56 (V3) so an alpha mask is recognized. The 16 mask
        // bytes fill the header out to the pixel offset (14 + 56 = 70).
        let mut bmp = build_bmp_header_ex(1, 1, 32, 3, 56);
        bmp.extend_from_slice(&0x00FF_0000_u32.to_le_bytes()); // red mask @54
        bmp.extend_from_slice(&0x0000_FF00_u32.to_le_bytes()); // green mask @58
        bmp.extend_from_slice(&0x0000_00FF_u32.to_le_bytes()); // blue mask @62
        bmp.extend_from_slice(&0xFF00_0000_u32.to_le_bytes()); // alpha mask @66
        // Pixel value 0xAABBCCDD (little-endian bytes DD CC BB AA):
        //   A=0xAA R=0xBB G=0xCC B=0xDD
        bmp.extend_from_slice(&[0xDD, 0xCC, 0xBB, 0xAA]);
        let decoded = decode_bmp(&bmp).unwrap();
        let px = decoded.peek_pixels().unwrap();
        assert_eq!(px[0], 0xBB, "red from mask");
        assert_eq!(px[1], 0xCC, "green from mask");
        assert_eq!(px[2], 0xDD, "blue from mask");
        assert_eq!(px[3], 0xAA, "alpha from mask");
    }

    /// A BMP whose pixel array is shorter than width*height*stride is
    /// truncated and must be reported, not silently zero-filled.
    #[test]
    fn test_bmp_truncated_reports_error() {
        let mut bmp = build_bmp_header(4, 4, 24, 0);
        // Only supply a few bytes instead of 4 rows * padded stride.
        bmp.extend_from_slice(&[0u8; 8]);
        assert!(decode_bmp(&bmp).is_err(), "truncated BMP must error");
    }

    /// Absurd / non-positive dimensions must be rejected before allocation.
    #[test]
    fn test_bmp_absurd_dimensions_rejected() {
        // width = i32::MAX, height = i32::MAX would overflow the allocation.
        let mut bmp = build_bmp_header(i32::MAX, i32::MAX, 32, 0);
        bmp.extend_from_slice(&[0u8; 16]);
        assert!(decode_bmp(&bmp).is_err(), "huge BMP dims must error");

        let zero = build_bmp_header(0, 1, 32, 0);
        assert!(decode_bmp(&zero).is_err(), "zero width must error");
    }

    /// `get_bmp_dimensions` must not panic on a top-down BMP whose height is
    /// `i32::MIN` (`.abs()` would overflow), and must not silently wrap the
    /// magnitude back to a negative value either (`2^31` doesn't fit in
    /// `i32`, so it saturates to `i32::MAX`).
    #[test]
    fn test_bmp_dimensions_i32_min_height() {
        let mut bmp = vec![0u8; 54];
        bmp[0] = b'B';
        bmp[1] = b'M';
        bmp[18..22].copy_from_slice(&100i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&i32::MIN.to_le_bytes());
        let (w, h) = get_bmp_dimensions(&bmp).unwrap();
        assert_eq!(w, 100);
        assert_eq!(h, i32::MAX);
    }

    /// Helper: build a minimal BITMAPFILEHEADER + BITMAPINFOHEADER for a
    /// standalone BMP with the given dims/bpp/compression. Pixel data is
    /// appended by the caller. Uses a 40-byte core header.
    fn build_bmp_header(width: i32, height: i32, bpp: u16, compression: u32) -> Vec<u8> {
        build_bmp_header_ex(width, height, bpp, compression, 40)
    }

    fn build_bmp_header_ex(
        width: i32,
        height: i32,
        bpp: u16,
        compression: u32,
        header_size: u32,
    ) -> Vec<u8> {
        let mut bmp = Vec::new();
        let pixel_offset = 14 + header_size;
        // BITMAPFILEHEADER
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&0u32.to_le_bytes()); // file size (unused)
        bmp.extend_from_slice(&0u32.to_le_bytes()); // reserved
        bmp.extend_from_slice(&pixel_offset.to_le_bytes()); // pixel data offset
        // BITMAPINFOHEADER (always write 40 core bytes)
        bmp.extend_from_slice(&header_size.to_le_bytes());
        bmp.extend_from_slice(&width.to_le_bytes());
        bmp.extend_from_slice(&height.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes()); // planes
        bmp.extend_from_slice(&bpp.to_le_bytes());
        bmp.extend_from_slice(&compression.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes()); // image size
        bmp.extend_from_slice(&0u32.to_le_bytes()); // x ppm
        bmp.extend_from_slice(&0u32.to_le_bytes()); // y ppm
        bmp.extend_from_slice(&0u32.to_le_bytes()); // colors used
        bmp.extend_from_slice(&0u32.to_le_bytes()); // important colors
        // Pad the header out to `header_size` (for V3/V4 the extra bytes hold
        // the channel masks, which the caller appends).
        bmp
    }

    // ---- BMP header validation / opacity --------------------------------

    /// Regression: `pixel_offset` was only checked against the end of the
    /// file, so an offset pointing into the headers decoded header bytes as
    /// pixels.
    #[test]
    fn test_bmp_pixel_offset_inside_headers_is_rejected() {
        let mut bmp = build_bmp_header(1, 1, 32, 0);
        bmp.extend_from_slice(&[10, 20, 30, 0]);
        assert!(decode_bmp(&bmp).is_ok());
        for bad in [0u32, 14, 53] {
            bmp[10..14].copy_from_slice(&bad.to_le_bytes());
            let err = decode_bmp(&bmp).unwrap_err();
            assert!(matches!(err, CodecError::InvalidData(_)), "{bad}: {err}");
        }

        // BI_BITFIELDS after a 40-byte header: the masks occupy 54..66.
        let mut bmp = build_bmp_header(1, 1, 32, 3);
        for mask in [0x00FF_0000_u32, 0x0000_FF00, 0x0000_00FF] {
            bmp.extend_from_slice(&mask.to_le_bytes());
        }
        bmp.extend_from_slice(&[1, 2, 3, 4]);
        bmp[10..14].copy_from_slice(&66u32.to_le_bytes());
        let decoded = decode_bmp(&bmp).unwrap();
        assert_eq!(decoded.peek_pixels().unwrap(), &[3, 2, 1, 255]);
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        assert!(
            decode_bmp(&bmp).is_err(),
            "pixels may not overlap the masks"
        );
    }

    /// BMP layouts without an alpha channel are reported `Opaque` (they
    /// used to be `Unpremul`, so `is_opaque()` was false for every BMP);
    /// only a non-zero alpha mask makes the image `Unpremul`.
    #[test]
    fn test_bmp_alpha_type_reflects_layout() {
        let mut bgr = build_bmp_header(1, 1, 24, 0);
        bgr.extend_from_slice(&[1, 2, 3, 0]);
        let decoded = decode_bmp(&bgr).unwrap();
        assert_eq!(decoded.alpha_type(), skia_rs_core::AlphaType::Opaque);
        assert_eq!(decoded.peek_pixels().unwrap(), &[3, 2, 1, 255]);

        let mut padded = build_bmp_header(1, 1, 32, 0);
        padded.extend_from_slice(&[1, 2, 3, 0]);
        assert!(decode_bmp(&padded).unwrap().is_opaque());

        let mut packed = build_bmp_header(1, 1, 16, 0);
        packed.extend_from_slice(&[0xFF, 0x7F, 0, 0]);
        let decoded = decode_bmp(&packed).unwrap();
        assert!(decoded.is_opaque());
        assert_eq!(decoded.peek_pixels().unwrap(), &[255, 255, 255, 255]);

        // The encoder's V4 header has an alpha mask: stays Unpremul.
        let image = rgba_image(1, 1, vec![9, 8, 7, 6], skia_rs_core::AlphaType::Unpremul);
        let bmp = BmpEncoder::new().encode_bytes(&image).unwrap();
        let decoded = decode_bmp(&bmp).unwrap();
        assert_eq!(decoded.alpha_type(), skia_rs_core::AlphaType::Unpremul);
        assert_eq!(decoded.peek_pixels().unwrap(), &[9, 8, 7, 6]);
    }

    #[test]
    fn test_bmp_colors_used_above_256_reads_256_colors() {
        // A full 256-entry palette with a bogus biClrUsed, as Skia decodes.
        for colors_used in [300u32, 0x4000_0001, u32::MAX] {
            let mut bmp = build_bmp_header(2, 1, 8, 0);
            bmp[46..50].copy_from_slice(&colors_used.to_le_bytes());
            bmp[10..14].copy_from_slice(&(54u32 + 1024).to_le_bytes());
            let mut palette = vec![0u8; 1024];
            palette[4..8].copy_from_slice(&[30, 20, 10, 0]); // palette[1]
            bmp.extend_from_slice(&palette);
            bmp.extend_from_slice(&[1, 1, 0, 0]);
            let decoded = decode_bmp(&bmp).unwrap();
            assert_eq!(
                decoded.peek_pixels().unwrap(),
                &[10, 20, 30, 255, 10, 20, 30, 255],
                "biClrUsed {colors_used:#x}"
            );
        }
        // A palette that would run into the pixels is still refused.
        let mut bmp = build_bmp_header(2, 1, 8, 0);
        bmp[46..50].copy_from_slice(&0x4000_0001u32.to_le_bytes());
        bmp[10..14].copy_from_slice(&(54u32 + 4).to_le_bytes());
        bmp.extend_from_slice(&[0, 0, 0, 0, 1, 1, 0, 0]);
        assert!(decode_bmp(&bmp).is_err());
    }

    /// Regression: an 8-bit pixel indexing past the declared palette was
    /// left as transparent black (0,0,0,0) in an otherwise opaque image.
    #[test]
    fn test_bmp_out_of_range_palette_index_is_opaque_black() {
        // Two-entry palette (colors used = 2), 2x1 image: index 1, index 9.
        let mut bmp = build_bmp_header(2, 1, 8, 0);
        bmp[46..50].copy_from_slice(&2u32.to_le_bytes());
        bmp[10..14].copy_from_slice(&(54u32 + 8).to_le_bytes());
        bmp.extend_from_slice(&[0, 0, 0, 0]); // palette[0] = black
        bmp.extend_from_slice(&[30, 20, 10, 0]); // palette[1] = B, G, R
        bmp.extend_from_slice(&[1, 9, 0, 0]); // one padded row
        let decoded = decode_bmp(&bmp).unwrap();
        assert!(decoded.is_opaque());
        assert_eq!(
            decoded.peek_pixels().unwrap(),
            &[10, 20, 30, 255, 0, 0, 0, 255]
        );
    }

    /// An AVIF whose container (`ispe`) claims a tiny image while the AV1
    /// sequence header codes a huge one must be rejected from the coded
    /// size, before the AV1 decoder allocates frame buffers for it.
    #[cfg(feature = "avif")]
    #[test]
    fn test_avif_budget_uses_av1_coded_size_not_only_ispe() {
        // Encode a real 8x8 AVIF, then check the coded-size probe agrees
        // with the container and that decoding still works.
        let image = test_checkerboard(8, 8);
        let avif = AvifEncoder::new().encode_bytes(&image).unwrap();
        assert_eq!(get_avif_header_dimensions(&avif).unwrap(), (8, 8));
        // The encoder may round the coded size up to its block size.
        let (coded_width, coded_height) = get_avif_coded_dimensions(&avif).unwrap();
        assert!((8..=16).contains(&coded_width), "{coded_width}");
        assert!((8..=16).contains(&coded_height), "{coded_height}");
        assert_eq!(
            AvifDecoder::new().decode_bytes(&avif).unwrap().dimensions(),
            (8, 8)
        );

        // The gate itself: a file with a valid `ispe` but no parseable
        // AV1 item fails in the coded-size probe (a parse error) and never
        // reaches the AV1 decoder.
        let mut data = b"\x00\x00\x00\x1Cftypavif\x00\x00\x00\x00avifmif1miaf".to_vec();
        data.extend_from_slice(&20u32.to_be_bytes());
        data.extend_from_slice(b"ispe");
        data.extend_from_slice(&[0, 0, 0, 0]);
        data.extend_from_slice(&1u32.to_be_bytes());
        data.extend_from_slice(&1u32.to_be_bytes());
        assert_eq!(get_avif_header_dimensions(&data).unwrap(), (1, 1));
        assert!(get_avif_coded_dimensions(&data).is_err());
        let err = AvifDecoder::new().decode_bytes(&data).unwrap_err();
        assert!(
            matches!(err, CodecError::DecodingError(ref m) if m.contains("AVIF parse error")),
            "got {err}"
        );
    }

    // ---- Malformed ICO robustness ---------------------------------------

    /// A truncated ICO directory (claims one image, but the entry is cut
    /// off) must error, not panic with an out-of-bounds read.
    #[test]
    fn test_ico_truncated_directory_errors() {
        // reserved=0, type=1, count=1, then only 4 of the 16 entry bytes.
        let data = vec![0, 0, 1, 0, 1, 0, 16, 16, 0, 0];
        assert!(decode_ico(&data).is_err());
    }

    /// An ICO-embedded BMP whose header claims huge (per-dimension in-range)
    /// dimensions but supplies no pixel data must error *before* allocating
    /// the output buffer — width*height*4 for 16M x 8M would be ~0.5 PB.
    #[test]
    fn test_ico_bmp_absurd_dims_rejected_before_alloc() {
        // BITMAPINFOHEADER (40 bytes), no pixel data.
        let mut bmp = vec![0u8; 40];
        bmp[0..4].copy_from_slice(&40u32.to_le_bytes()); // header size
        bmp[4..8].copy_from_slice(&((1i32 << 24) - 2).to_le_bytes()); // width
        // Stored height counts color+mask, so this decodes to height/2.
        bmp[8..12].copy_from_slice(&((1i32 << 24) - 2).to_le_bytes()); // height
        bmp[14..16].copy_from_slice(&32u16.to_le_bytes()); // bpp
        assert!(
            decode_ico_bmp(&bmp).is_err(),
            "absurd ICO BMP dims with no data must error, not allocate"
        );
    }

    /// An ICO entry whose image offset/size point past the buffer must
    /// error.
    #[test]
    fn test_ico_bad_offset_errors() {
        let mut data = vec![0u8; 6 + 16];
        data[2] = 1; // type
        data[4] = 1; // count
        data[6] = 16; // width
        data[7] = 16; // height
        // image_size at +8, image_offset at +12 point way past the buffer.
        data[6 + 8..6 + 12].copy_from_slice(&1000u32.to_le_bytes());
        data[6 + 12..6 + 16].copy_from_slice(&1000u32.to_le_bytes());
        assert!(decode_ico(&data).is_err());
    }

    // ---- WBMP multibyte sniffing ----------------------------------------

    /// WBMP sniffing must accept multibyte width/height integers (dimensions
    /// larger than 127), not just single-byte ones.
    #[test]
    fn test_wbmp_sniff_multibyte_dimensions() {
        // type=0, fix=0, width=200 (multibyte: 0x81 0x48), height=200.
        let data = [0u8, 0, 0x81, 0x48, 0x81, 0x48, 0, 0];
        assert_eq!(ImageFormat::from_magic(&data), ImageFormat::Wbmp);
    }

    // ---- JPEG SOF / RST marker scan -------------------------------------

    /// `get_jpeg_dimensions` must skip standalone RST markers (no length
    /// payload) and read dimensions from a progressive SOF2 header.
    #[test]
    fn test_jpeg_dimensions_sof2_after_rst() {
        // SOI, RST0 (standalone), then SOF2 with height=0x0064 width=0x00C8.
        let data = [
            0xFF, 0xD8, // SOI
            0xFF, 0xD0, // RST0 (standalone, no length)
            0xFF, 0xC2, // SOF2
            0x00, 0x11, // length = 17
            0x08, // precision
            0x00, 0x64, // height = 100
            0x00, 0xC8, // width = 200
            0x03, // component count (padding for the scan)
            0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let (w, h) = get_jpeg_dimensions(&data).unwrap();
        assert_eq!((w, h), (200, 100));
    }

    // ---- GIF canvas compositing -----------------------------------------

    /// A GIF whose first frame is smaller than the logical screen and is
    /// placed at an offset must decode to the *canvas* size, compositing the
    /// frame at its left/top over a transparent background.
    #[cfg(feature = "gif")]
    #[test]
    fn test_gif_decode_composites_first_frame_on_canvas() {
        let mut buf: Vec<u8> = Vec::new();
        {
            use gif::{Encoder, Frame, Repeat};
            // 4x4 logical screen; global palette black/white.
            let palette = [0, 0, 0, 255, 255, 255];
            let mut encoder = Encoder::new(&mut buf, 4, 4, &palette).unwrap();
            encoder.set_repeat(Repeat::Infinite).unwrap();
            // A 2x2 opaque-white frame placed at (1,1).
            let f = Frame {
                width: 2,
                height: 2,
                left: 1,
                top: 1,
                buffer: std::borrow::Cow::Borrowed(&[1u8; 4]),
                ..Frame::default()
            };
            encoder.write_frame(&f).unwrap();
        }

        let decoded = GifDecoder::new().decode_bytes(&buf).unwrap();
        assert_eq!(decoded.dimensions(), (4, 4), "decodes to logical screen");
        let px = decoded.peek_pixels().unwrap();
        // Pixel (0,0) is outside the frame -> transparent.
        assert_eq!(&px[0..4], &[0, 0, 0, 0], "corner is transparent");
        // Pixel (1,1) is the frame's top-left -> white opaque.
        let off = (4 + 1) * 4;
        assert_eq!(
            &px[off..off + 4],
            &[255, 255, 255, 255],
            "frame composited at offset"
        );
    }

    /// `decode_animated` must report the logical-screen canvas dimensions.
    #[cfg(feature = "gif")]
    #[test]
    fn test_gif_animated_carries_canvas_dimensions() {
        let mut buf: Vec<u8> = Vec::new();
        {
            use gif::{Encoder, Frame};
            let palette = [0, 0, 0, 255, 255, 255];
            let mut encoder = Encoder::new(&mut buf, 6, 5, &palette).unwrap();
            let f = Frame {
                width: 2,
                height: 2,
                buffer: std::borrow::Cow::Borrowed(&[0u8; 4]),
                ..Frame::default()
            };
            encoder.write_frame(&f).unwrap();
        }
        let anim = GifDecoder::new().decode_animated(&buf).unwrap();
        assert_eq!(anim.canvas_dimensions(), (6, 5));
    }

    /// A GIF declaring an absurd logical-screen size (65535x65535, the max
    /// representable in the format's u16 header fields) must be rejected
    /// with an error rather than attempting a ~17GB canvas allocation,
    /// which would abort the process instead of returning `Err`.
    #[cfg(feature = "gif")]
    #[test]
    fn test_gif_decode_rejects_oversized_canvas() {
        let mut buf: Vec<u8> = Vec::new();
        {
            use gif::{Encoder, Frame};
            let palette = [0, 0, 0, 255, 255, 255];
            // Logical screen at the format's maximum (u16::MAX x u16::MAX)
            // would require ~17GB for an RGBA canvas; a tiny 1x1 frame keeps
            // the encoded file itself small.
            let mut encoder = Encoder::new(&mut buf, u16::MAX, u16::MAX, &palette).unwrap();
            let f = Frame {
                width: 1,
                height: 1,
                buffer: std::borrow::Cow::Borrowed(&[0u8]),
                ..Frame::default()
            };
            encoder.write_frame(&f).unwrap();
        }

        let result = GifDecoder::new().decode_bytes(&buf);
        assert!(
            result.is_err(),
            "oversized GIF canvas must be rejected, not allocated"
        );
    }

    // ---- Shared test helpers --------------------------------------------

    /// Build an RGBA8888 image from tightly packed pixels.
    fn rgba_image(w: i32, h: i32, pixels: Vec<u8>, alpha: skia_rs_core::AlphaType) -> Image {
        let info = crate::ImageInfo::new(w, h, skia_rs_core::ColorType::Rgba8888, alpha);
        let row_bytes = usize::try_from(w).unwrap() * 4;
        Image::from_raster_data_owned(info, pixels, row_bytes).unwrap()
    }

    /// Bitwise CRC-32 (IEEE), as required by PNG chunks.
    #[cfg(feature = "png")]
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    /// A PNG consisting of only the signature, an 8-bit RGBA IHDR chunk
    /// declaring `width` x `height`, and an empty IDAT chunk — no pixel
    /// data at all.
    #[cfg(feature = "png")]
    fn png_header_only(width: u32, height: u32) -> Vec<u8> {
        let mut chunk = b"IHDR".to_vec();
        chunk.extend_from_slice(&width.to_be_bytes());
        chunk.extend_from_slice(&height.to_be_bytes());
        chunk.extend_from_slice(&[8, 6, 0, 0, 0]); // depth, RGBA, deflate, filter, no interlace
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(&chunk);
        png.extend_from_slice(&crc32(&chunk).to_be_bytes());
        // Empty IDAT: the decoder's header pass ends at the first IDAT.
        png.extend_from_slice(&0u32.to_be_bytes());
        png.extend_from_slice(b"IDAT");
        png.extend_from_slice(&crc32(b"IDAT").to_be_bytes());
        png
    }

    // ---- Shared decode budget -------------------------------------------

    #[test]
    fn test_decode_budget_limits() {
        assert_eq!(check_decode_budget("T", 2, 3).unwrap(), 24);
        assert!(check_decode_budget("T", 0, 3).is_err(), "zero width");
        assert!(check_decode_budget("T", 3, 0).is_err(), "zero height");
        assert!(
            check_decode_budget("T", MAX_DIM + 1, 1).is_err(),
            "per-dimension cap"
        );
        // 8192 x 8192 x 4 is exactly the byte budget; one more row is over.
        assert_eq!(
            check_decode_budget("T", 8192, 8192).unwrap(),
            MAX_CANVAS_BYTES
        );
        assert!(check_decode_budget("T", 8192, 8193).is_err(), "byte budget");
        assert!(
            check_decode_budget("T", usize::MAX, usize::MAX).is_err(),
            "overflowing product"
        );
    }

    /// A header-only PNG declaring a huge image must be rejected by the
    /// budget check (`InvalidData`) *before* the output buffer is allocated,
    /// not by a later "unexpected end of data" after a multi-GB allocation.
    #[cfg(feature = "png")]
    #[test]
    fn test_png_oversized_header_rejected_before_alloc() {
        for (w, h) in [(20_000, 20_000), (16_000, 2_000_000_000)] {
            let err = PngDecoder::new()
                .decode_bytes(&png_header_only(w, h))
                .unwrap_err();
            assert!(
                matches!(err, CodecError::InvalidData(_)),
                "{w}x{h}: expected budget rejection, got {err}"
            );
        }
    }

    /// A JPEG whose SOF header declares 65535x65535 must be rejected by the
    /// budget check before the decoder allocates coefficient planes for it.
    #[cfg(feature = "jpeg")]
    #[test]
    fn test_jpeg_oversized_header_rejected_before_alloc() {
        let data = [
            0xFF, 0xD8, // SOI
            0xFF, 0xC2, // SOF2 (progressive)
            0x00, 0x11, // length = 17
            0x08, // precision
            0xFF, 0xFF, // height = 65535
            0xFF, 0xFF, // width = 65535
            0x03, // three components
            0x01, 0x11, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, //
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, // SOS
        ];
        let err = JpegDecoder::new().decode_bytes(&data).unwrap_err();
        assert!(
            matches!(err, CodecError::InvalidData(_)),
            "expected budget rejection, got {err}"
        );
    }

    /// A valid GIF whose RGBA frame (3600x3600x4 = 51.8 MB) is above the
    /// `gif` crate's default 50 MB per-frame limit but well within our own
    /// decode budget must decode, through both entry points.
    #[cfg(feature = "gif")]
    #[test]
    fn test_gif_frame_above_crate_default_memory_limit_decodes() {
        const SIDE: u16 = 3600;
        let mut buf: Vec<u8> = Vec::new();
        {
            use gif::{Encoder, Frame};
            let palette = [0, 0, 0, 255, 255, 255];
            let mut encoder = Encoder::new(&mut buf, SIDE, SIDE, &palette).unwrap();
            let frame = Frame {
                width: SIDE,
                height: SIDE,
                buffer: std::borrow::Cow::Owned(vec![1u8; usize::from(SIDE).pow(2)]),
                ..Frame::default()
            };
            encoder.write_frame(&frame).unwrap();
        }

        let image = GifDecoder::new().decode_bytes(&buf).unwrap();
        assert_eq!(image.dimensions(), (i32::from(SIDE), i32::from(SIDE)));
        let animated = GifDecoder::new().decode_animated(&buf).unwrap();
        assert_eq!(animated.frame_count(), 1);
        assert_eq!(
            &animated.frames[0].image.peek_pixels().unwrap()[0..4],
            &[255, 255, 255, 255]
        );
    }

    /// The cumulative size of an animation's frames is bounded, not just
    /// each frame: two 2x2 RGBA frames need 32 bytes in total.
    #[cfg(feature = "gif")]
    #[test]
    fn test_gif_animated_enforces_cumulative_budget() {
        let mut buf: Vec<u8> = Vec::new();
        {
            use gif::{Encoder, Frame};
            let palette = [0, 0, 0, 255, 255, 255];
            let mut encoder = Encoder::new(&mut buf, 2, 2, &palette).unwrap();
            for index in [0u8, 1u8] {
                let frame = Frame {
                    width: 2,
                    height: 2,
                    buffer: std::borrow::Cow::Owned(vec![index; 4]),
                    ..Frame::default()
                };
                encoder.write_frame(&frame).unwrap();
            }
        }

        let ok = GifDecoder::decode_animated_with_budget(&buf, 32).unwrap();
        assert_eq!(ok.frame_count(), 2);
        // Second frame is white: the frames really were decoded.
        assert_eq!(
            &ok.frames[1].image.peek_pixels().unwrap()[0..4],
            &[255, 255, 255, 255]
        );

        let err = GifDecoder::decode_animated_with_budget(&buf, 31).unwrap_err();
        assert!(
            matches!(err, CodecError::InvalidData(_)),
            "expected budget rejection, got {err}"
        );
        // The public entry point applies the default budget and succeeds.
        assert_eq!(
            GifDecoder::new()
                .decode_animated(&buf)
                .unwrap()
                .frame_count(),
            2
        );
    }

    /// `get_avif_header_dimensions` reports the largest `ispe` extents so
    /// the AVIF decoder can apply the budget before running the AV1 decode.
    #[test]
    fn test_avif_header_dimensions_from_ispe() {
        let mut data = b"\x00\x00\x00\x1Cftypavif\x00\x00\x00\x00avifmif1miaf".to_vec();
        for (w, h) in [(64u32, 48u32), (70_000, 70_000), (8, 8)] {
            data.extend_from_slice(&20u32.to_be_bytes());
            data.extend_from_slice(b"ispe");
            data.extend_from_slice(&[0, 0, 0, 0]); // version + flags
            data.extend_from_slice(&w.to_be_bytes());
            data.extend_from_slice(&h.to_be_bytes());
        }
        let (w, h) = get_avif_header_dimensions(&data).unwrap();
        assert_eq!((w, h), (70_000, 70_000));
        assert!(check_decode_budget("AVIF", dim_from_u32(w), dim_from_u32(h)).is_err());

        // No ispe box, or one cut off mid-field, is invalid.
        assert!(get_avif_header_dimensions(b"\x00\x00\x00\x1Cftypavif").is_err());
        assert!(get_avif_header_dimensions(b"....ispe\x00\x00\x00\x00\x00\x00").is_err());
    }

    /// An AVIF whose `ispe` box declares a huge image is rejected by the
    /// budget before the AV1 decoder runs.
    #[cfg(feature = "avif")]
    #[test]
    fn test_avif_oversized_header_rejected_before_decode() {
        let mut data = b"\x00\x00\x00\x1Cftypavif\x00\x00\x00\x00avifmif1miaf".to_vec();
        data.extend_from_slice(&20u32.to_be_bytes());
        data.extend_from_slice(b"ispe");
        data.extend_from_slice(&[0, 0, 0, 0]);
        data.extend_from_slice(&70_000u32.to_be_bytes());
        data.extend_from_slice(&70_000u32.to_be_bytes());
        let err = AvifDecoder::new().decode_bytes(&data).unwrap_err();
        assert!(matches!(err, CodecError::InvalidData(_)), "got {err}");
    }

    /// A WebP whose container declares the format maximum (16384x16384,
    /// 1 GiB of RGBA) is rejected by the budget before libwebp allocates.
    #[cfg(feature = "webp")]
    #[test]
    fn test_webp_oversized_header_rejected_before_alloc() {
        let data = webp_vp8x_header(16_384, 16_384);
        let err = WebpDecoder::new().decode_bytes(&data).unwrap_err();
        assert!(matches!(err, CodecError::InvalidData(_)), "got {err}");
    }

    // ---- Dimension probes -----------------------------------------------

    /// Minimal RIFF/WEBP container whose first chunk is an extended (`VP8X`)
    /// header declaring the given canvas size.
    fn webp_vp8x_header(width: u32, height: u32) -> Vec<u8> {
        let mut data = b"RIFF\x16\x00\x00\x00WEBPVP8X\x0A\x00\x00\x00".to_vec();
        data.extend_from_slice(&[0, 0, 0, 0]); // flags + reserved
        data.extend_from_slice(&(width - 1).to_le_bytes()[..3]);
        data.extend_from_slice(&(height - 1).to_le_bytes()[..3]);
        data
    }

    #[test]
    fn test_webp_dimensions_all_chunk_layouts() {
        // Extended.
        let extended = webp_vp8x_header(300, 200);
        assert_eq!(ImageFormat::from_magic(&extended), ImageFormat::WebP);
        assert_eq!(get_image_dimensions(&extended).unwrap(), (300, 200));

        // Lossless: 0x2F, then 14-bit (w-1 = 0x12B) and 14-bit (h-1 = 0xC7),
        // little-endian.
        let mut lossless = b"RIFF\x11\x00\x00\x00WEBPVP8L\x05\x00\x00\x00\x2F".to_vec();
        lossless.extend_from_slice(&(0x012B_u32 | (0x00C7_u32 << 14)).to_le_bytes());
        assert_eq!(get_image_dimensions(&lossless).unwrap(), (300, 200));

        // Lossy: 3-byte frame tag, start code, then 14-bit width (0x12C) /
        // height (0xC8); the scale bits are set to prove they are masked.
        let mut lossy = b"RIFF\x16\x00\x00\x00WEBPVP8 \x0A\x00\x00\x00".to_vec();
        lossy.extend_from_slice(&[0, 0, 0, 0x9D, 0x01, 0x2A]);
        lossy.extend_from_slice(&(0x012C_u16 | 0x4000).to_le_bytes());
        lossy.extend_from_slice(&(0x00C8_u16 | 0x8000).to_le_bytes());
        assert_eq!(get_image_dimensions(&lossy).unwrap(), (300, 200));

        // Truncated and malformed headers error instead of panicking.
        assert!(get_image_dimensions(&extended[..26]).is_err());
        assert!(get_image_dimensions(&lossy[..28]).is_err());
        lossy[24] = 0; // corrupt the start code
        assert!(get_image_dimensions(&lossy).is_err());
    }

    #[test]
    fn test_gif_dimensions_from_header() {
        // "GIF89a", then little-endian logical-screen width 6 / height 5.
        let gif = b"GIF89a\x06\x00\x05\x00\x00\x00\x00";
        assert_eq!(ImageFormat::from_magic(gif), ImageFormat::Gif);
        assert_eq!(get_image_dimensions(gif).unwrap(), (6, 5));
        // 8 bytes is enough to sniff but not to hold both dimensions.
        assert!(get_image_dimensions(b"GIF89a\x06\x00").is_err());
    }

    /// `mif1` is the generic HEIF major brand (HEIC uses it too); it only
    /// identifies AVIF when `avif`/`avis` is among the compatible brands.
    #[test]
    fn test_ftyp_mif1_is_avif_only_with_avif_compatible_brand() {
        let heic = b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00mif1heic";
        assert_eq!(ImageFormat::from_magic(heic), ImageFormat::Unknown);

        let avif_compat = b"\x00\x00\x00\x1Cftypmif1\x00\x00\x00\x00mif1avifmiaf";
        assert_eq!(ImageFormat::from_magic(avif_compat), ImageFormat::Avif);

        // The compatible-brand list is bounded by the declared box length:
        // an "avif" tag that lies outside the ftyp box does not count.
        let outside = b"\x00\x00\x00\x14ftypmif1\x00\x00\x00\x00heicavif";
        assert_eq!(ImageFormat::from_magic(outside), ImageFormat::Unknown);

        let still_major = b"\x00\x00\x00\x14ftypavif\x00\x00\x00\x00mif1";
        assert_eq!(ImageFormat::from_magic(still_major), ImageFormat::Avif);
        let sequence_major = b"\x00\x00\x00\x14ftypavis\x00\x00\x00\x00mif1";
        assert_eq!(ImageFormat::from_magic(sequence_major), ImageFormat::Avif);
    }

    /// PNG color types without an alpha channel decode as `Opaque`; ones
    /// with alpha stay `Unpremul`.
    #[cfg(feature = "png")]
    #[test]
    fn test_png_alpha_type_reflects_color_type() {
        let encode = |color: png::ColorType, data: &[u8]| {
            let mut out: Vec<u8> = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut out, 1, 1);
                encoder.set_color(color);
                encoder.set_depth(png::BitDepth::Eight);
                let mut w = encoder.write_header().unwrap();
                w.write_image_data(data).unwrap();
            }
            PngDecoder::new().decode_bytes(&out).unwrap()
        };

        let rgb = encode(png::ColorType::Rgb, &[1, 2, 3]);
        assert_eq!(rgb.alpha_type(), skia_rs_core::AlphaType::Opaque);
        assert!(rgb.is_opaque());
        assert_eq!(rgb.peek_pixels().unwrap(), &[1, 2, 3, 255]);

        let gray = encode(png::ColorType::Grayscale, &[9]);
        assert_eq!(gray.alpha_type(), skia_rs_core::AlphaType::Opaque);

        let rgba = encode(png::ColorType::Rgba, &[1, 2, 3, 4]);
        assert_eq!(rgba.alpha_type(), skia_rs_core::AlphaType::Unpremul);
        let gray_alpha = encode(png::ColorType::GrayscaleAlpha, &[9, 4]);
        assert_eq!(gray_alpha.alpha_type(), skia_rs_core::AlphaType::Unpremul);
    }

    // ---- BMP bitfield masks ---------------------------------------------

    /// A full-width `0xFFFF_FFFF` channel mask used to make the scale
    /// divisor zero (`(1 << 32) - 1` wraps), panicking on a hostile file.
    #[test]
    fn test_bmp_bitfields_full_width_mask_does_not_panic() {
        for bpp in [32u16, 16u16] {
            let mut bmp = build_bmp_header_ex(1, 1, bpp, 3, 56);
            bmp.extend_from_slice(&0xFFFF_FFFF_u32.to_le_bytes()); // red mask
            bmp.extend_from_slice(&0u32.to_le_bytes()); // green mask
            bmp.extend_from_slice(&0u32.to_le_bytes()); // blue mask
            bmp.extend_from_slice(&0u32.to_le_bytes()); // alpha mask
            // One pixel (padded to a 4-byte row): top bit set.
            bmp.extend_from_slice(&[0x00, 0x80, 0x00, 0x80]);
            let decoded = decode_bmp(&bmp).unwrap();
            let px = decoded.peek_pixels().unwrap();
            assert_eq!(px[3], 255, "{bpp}bpp: no alpha mask -> opaque");
            assert_eq!(&px[1..3], &[0, 0], "{bpp}bpp: empty masks read zero");
            if bpp == 32 {
                // 0x8000_8000 / 0xFFFF_FFFF scales to 128.
                assert_eq!(px[0], 128);
            }
        }
    }

    #[test]
    fn test_bitfield_sample_scaling() {
        // Ordinary contiguous masks scale to the full 8-bit range.
        assert_eq!(BitfieldMasks::sample(0x7C00, 0x7C00), 255);
        assert_eq!(BitfieldMasks::sample(0x0000, 0x7C00), 0);
        assert_eq!(BitfieldMasks::sample(0x4000, 0x7C00), 132); // 16/31
        // Wider than 24 bits: `raw * 255` no longer overflows.
        assert_eq!(BitfieldMasks::sample(0xFFFF_FFFF, 0xFFFF_FFFE), 255);
        assert_eq!(BitfieldMasks::sample(0xFFFF_FFFF, 0xFFFF_FFFF), 255);
        // Non-contiguous masks stay in range.
        assert_eq!(BitfieldMasks::sample(0b101, 0b101), 255);
        assert_eq!(BitfieldMasks::sample(0xAB, 0), 0);
    }

    // ---- Encoders: color type, stride, alpha ----------------------------

    /// BMP must round-trip the alpha channel (V4 header + alpha mask); the
    /// old 40-byte `BI_RGB` header made every reader treat it as opaque.
    #[test]
    fn test_bmp_roundtrips_alpha() {
        let pixels = vec![
            255, 0, 0, 128, // half-transparent red
            0, 0, 255, 0, // fully transparent blue
            10, 20, 30, 255, // opaque
        ];
        let image = rgba_image(3, 1, pixels.clone(), skia_rs_core::AlphaType::Unpremul);
        let bmp = BmpEncoder::new().encode_bytes(&image).unwrap();
        let decoded = decode_bmp(&bmp).unwrap();
        assert_eq!(decoded.peek_pixels().unwrap(), &pixels[..]);
        assert_eq!(get_image_dimensions(&bmp).unwrap(), (3, 1));

        // A premultiplied source is stored as straight alpha.
        let premul = rgba_image(1, 1, vec![128, 0, 0, 128], skia_rs_core::AlphaType::Premul);
        let bmp = BmpEncoder::new().encode_bytes(&premul).unwrap();
        let decoded = decode_bmp(&bmp).unwrap();
        let px = decoded.peek_pixels().unwrap();
        assert!(
            px[0] >= 253,
            "R unpremultiplies back to ~255, got {}",
            px[0]
        );
        assert_eq!(&px[1..4], &[0, 0, 128]);
    }

    /// Encoders must not index a non-32-bit image as if it were RGBA: a
    /// 2x2 `Gray8` image has 4 bytes of pixels, not 16.
    #[test]
    fn test_encoders_convert_gray8_and_alpha8() {
        let info = crate::ImageInfo::new(
            2,
            2,
            skia_rs_core::ColorType::Gray8,
            skia_rs_core::AlphaType::Opaque,
        );
        let gray = Image::from_raster_data_owned(info, vec![0, 255, 64, 200], 2).unwrap();
        let expected: Vec<u8> = [0u8, 255, 64, 200]
            .iter()
            .flat_map(|&g| [g, g, g, 255])
            .collect();

        let bmp = BmpEncoder::new().encode_bytes(&gray).unwrap();
        assert_eq!(
            decode_bmp(&bmp).unwrap().peek_pixels().unwrap(),
            &expected[..]
        );

        let mut wbmp = Vec::new();
        WbmpEncoder::new().encode(&gray, &mut wbmp).unwrap();
        let decoded = decode_wbmp(&wbmp).unwrap();
        let bits: Vec<u8> = decoded
            .peek_pixels()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[0])
            .collect();
        assert_eq!(bits, [0, 255, 0, 255], "threshold at luma 128");

        #[cfg(feature = "png")]
        {
            let png = PngEncoder::new().encode_bytes(&gray).unwrap();
            let decoded = PngDecoder::new().decode_bytes(&png).unwrap();
            assert_eq!(decoded.peek_pixels().unwrap(), &expected[..]);
        }
        #[cfg(feature = "jpeg")]
        {
            let jpeg = JpegEncoder::new().encode_bytes(&gray).unwrap();
            assert_eq!(
                JpegDecoder::new().decode_bytes(&jpeg).unwrap().dimensions(),
                (2, 2)
            );
        }

        // Alpha8 converts to black with the coverage as alpha.
        let info = crate::ImageInfo::new(
            2,
            1,
            skia_rs_core::ColorType::Alpha8,
            skia_rs_core::AlphaType::Unpremul,
        );
        let alpha = Image::from_raster_data_owned(info, vec![255, 77], 2).unwrap();
        let bmp = BmpEncoder::new().encode_bytes(&alpha).unwrap();
        assert_eq!(
            decode_bmp(&bmp).unwrap().peek_pixels().unwrap(),
            &[0, 0, 0, 255, 0, 0, 0, 77]
        );
    }

    /// A BGRA source must come out with red and blue the right way round.
    #[test]
    fn test_encoders_convert_bgra() {
        let info = crate::ImageInfo::new(
            2,
            1,
            skia_rs_core::ColorType::Bgra8888,
            skia_rs_core::AlphaType::Unpremul,
        );
        // Stored B, G, R, A: pure red, then pure blue at half alpha.
        let bgra =
            Image::from_raster_data_owned(info, vec![0, 0, 255, 255, 255, 0, 0, 128], 8).unwrap();
        let expected = [255, 0, 0, 255, 0, 0, 255, 128];

        let bmp = BmpEncoder::new().encode_bytes(&bgra).unwrap();
        assert_eq!(decode_bmp(&bmp).unwrap().peek_pixels().unwrap(), &expected);

        #[cfg(feature = "png")]
        {
            let png = PngEncoder::new().encode_bytes(&bgra).unwrap();
            let decoded = PngDecoder::new().decode_bytes(&png).unwrap();
            assert_eq!(decoded.peek_pixels().unwrap(), &expected);
        }

        // WBMP thresholds luma, so pick a color whose luma crosses the
        // threshold only when red and blue are read the right way round.
        let info = crate::ImageInfo::new(
            2,
            1,
            skia_rs_core::ColorType::Bgra8888,
            skia_rs_core::AlphaType::Opaque,
        );
        // B, G, R, A: orange-red (R=255, G=110, B=0) has luma 140 -> white;
        // with R/B swapped its luma is 93 -> black.
        let bgra =
            Image::from_raster_data_owned(info, vec![0, 110, 255, 255, 0, 0, 0, 255], 8).unwrap();
        let mut wbmp = Vec::new();
        WbmpEncoder::new().encode(&bgra, &mut wbmp).unwrap();
        let decoded = decode_wbmp(&wbmp).unwrap();
        let px = decoded.peek_pixels().unwrap();
        assert_eq!((px[0], px[4]), (255, 0));
    }

    /// Images whose rows are padded (`row_bytes > width * 4`) must encode
    /// the pixels, not the padding.
    #[test]
    fn test_encoders_honor_padded_row_bytes() {
        let info = crate::ImageInfo::new(
            3,
            2,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Unpremul,
        );
        let tight: Vec<u8> = vec![
            255, 255, 255, 255, 0, 0, 0, 255, 255, 0, 0, 255, // row 0
            0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 255, 255, // row 1
        ];
        // Same pixels with 4 bytes of garbage after each row.
        let mut padded = Vec::new();
        for row in tight.as_chunks::<12>().0 {
            padded.extend_from_slice(row);
            padded.extend_from_slice(&[0xEE, 0x77, 0xEE, 0x77]);
        }
        let image = Image::from_raster_data_owned(info, padded, 16).unwrap();

        let bmp = BmpEncoder::new().encode_bytes(&image).unwrap();
        assert_eq!(decode_bmp(&bmp).unwrap().peek_pixels().unwrap(), &tight[..]);

        #[cfg(feature = "png")]
        {
            let png = PngEncoder::new().encode_bytes(&image).unwrap();
            let decoded = PngDecoder::new().decode_bytes(&png).unwrap();
            assert_eq!(decoded.peek_pixels().unwrap(), &tight[..]);
        }

        let mut wbmp = Vec::new();
        WbmpEncoder::new().encode(&image, &mut wbmp).unwrap();
        let decoded = decode_wbmp(&wbmp).unwrap();
        let bits: Vec<u8> = decoded
            .peek_pixels()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[0])
            .collect();
        // white, black, red(black) / black, white, blue(black)
        assert_eq!(bits, [255, 0, 0, 0, 255, 0]);
    }
    // ---- Final-review regressions ----------------------------------------

    /// Format detection has no minimum length: a 1x1 WBMP is five bytes.
    #[test]
    fn test_format_detection_short_inputs() {
        let wbmp = [0u8, 0, 1, 1, 0x80];
        assert_eq!(ImageFormat::from_magic(&wbmp), ImageFormat::Wbmp);
        assert_eq!(decode_image(&wbmp).unwrap().dimensions(), (1, 1));
        assert_eq!(get_image_dimensions(&wbmp).unwrap(), (1, 1));
        assert_eq!(ImageFormat::from_magic(b"BM"), ImageFormat::Bmp);
        assert_eq!(ImageFormat::from_magic(b"GIF89a"), ImageFormat::Gif);
        assert_eq!(
            ImageFormat::from_magic(&[0xFF, 0xD8, 0xFF]),
            ImageFormat::Jpeg
        );
        for short in [&[][..], &[0], &[0, 0], &[0, 0, 1], &[0x89, b'P']] {
            assert_eq!(ImageFormat::from_magic(short), ImageFormat::Unknown);
        }
    }

    /// TIFF-based and vendor RAW containers are detected as `Raw`, so
    /// `decode_image` routes them to the RAW decoder.
    #[test]
    fn test_format_detection_raw_containers() {
        for sig in [
            &b"II*\0\x08\0\0\0"[..],
            b"MM\0*\0\0\0\x08",
            b"IIRO\x08\0\0\0",
            b"IIU\0\x18\0\0\0",
            b"FUJIFILMCCD-RAW 0201",
            b"FOVb\0\0\x02\0",
        ] {
            assert_eq!(ImageFormat::from_magic(sig), ImageFormat::Raw, "{sig:?}");
            // Without real sensor data the decode fails cleanly.
            assert!(decode_image(sig).is_err());
            assert!(get_image_dimensions(sig).is_err());
        }
    }

    /// The packed layouts the core converter does not read (`Rgb888x`,
    /// `Argb4444`, `Rgba1010102`) are still encodable.
    #[cfg(feature = "png")]
    #[test]
    fn test_encoders_convert_packed_color_types() {
        use skia_rs_core::{AlphaType, ColorType};
        let decode = |image: &Image| {
            let png = PngEncoder::new().encode_bytes(image).unwrap();
            PngDecoder::new()
                .decode_bytes(&png)
                .unwrap()
                .peek_pixels()
                .unwrap()
                .to_vec()
        };

        // Rgb888x: the fourth byte is padding and must come out as 255. One
        // padding byte per row checks the stride is honoured.
        let info = crate::ImageInfo::new(2, 2, ColorType::Rgb888x, AlphaType::Opaque);
        let px = [
            10, 20, 30, 7, 40, 50, 60, 9, 0xEE, 70, 80, 90, 1, 100, 110, 120, 3, 0xEE,
        ];
        let image = Image::from_raster_data(&info, &px, 9).unwrap();
        assert_eq!(
            decode(&image),
            [
                10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255
            ]
        );

        // Argb4444, unpremultiplied: rrrr gggg bbbb aaaa, little-endian.
        let info = crate::ImageInfo::new(2, 1, ColorType::Argb4444, AlphaType::Unpremul);
        let mut px = Vec::new();
        px.extend_from_slice(&0xF08F_u16.to_le_bytes());
        px.extend_from_slice(&0x3C5A_u16.to_le_bytes());
        let image = Image::from_raster_data(&info, &px, 4).unwrap();
        assert_eq!(decode(&image), [255, 0, 136, 255, 51, 204, 85, 170]);

        // Argb4444, premultiplied: half-alpha red stored as (8, 0, 0, 8)
        // encodes as straight (255, 0, 0, 136).
        let info = crate::ImageInfo::new(1, 1, ColorType::Argb4444, AlphaType::Premul);
        let image = Image::from_raster_data(&info, &0x8008_u16.to_le_bytes(), 2).unwrap();
        assert_eq!(decode(&image), [255, 0, 0, 136]);

        // Rgba1010102: R bits 0..10, G 10..20, B 20..30, A 30..32.
        let info = crate::ImageInfo::new(1, 1, ColorType::Rgba1010102, AlphaType::Unpremul);
        let v: u32 = 1023 | (512 << 20) | (3 << 30); // G lane (bits 10..20) is zero
        let image = Image::from_raster_data(&info, &v.to_le_bytes(), 4).unwrap();
        assert_eq!(decode(&image), [255, 0, 128, 255]);
    }

    /// The dimension probe reads the container header only. A file that
    /// declares an enormous image and carries no decodable AV1 data still
    /// reports its declared size: proof that nothing is decoded (the old
    /// probe ran the full AV1 decode with no budget).
    #[cfg(feature = "avif")]
    #[test]
    fn test_avif_dimension_probe_does_not_decode() {
        let mut data = b"\x00\x00\x00\x1Cftypavif\x00\x00\x00\x00avifmif1miaf".to_vec();
        data.extend_from_slice(&20u32.to_be_bytes());
        data.extend_from_slice(b"ispe");
        data.extend_from_slice(&[0, 0, 0, 0]);
        data.extend_from_slice(&60_000u32.to_be_bytes());
        data.extend_from_slice(&50_000u32.to_be_bytes());
        assert_eq!(ImageFormat::from_magic(&data), ImageFormat::Avif);
        assert_eq!(get_image_dimensions(&data).unwrap(), (60_000, 50_000));
        // Decoding the same file is refused by the budget.
        let err = decode_image(&data).unwrap_err();
        assert!(matches!(err, CodecError::InvalidData(_)), "got {err}");

        // A real file probes to its real size.
        let avif = AvifEncoder::new()
            .with_speed(10)
            .encode_bytes(&test_checkerboard(8, 8))
            .unwrap();
        assert_eq!(get_image_dimensions(&avif).unwrap(), (8, 8));
    }

    /// Mutated AVIF files must come back as errors (or images), never as a
    /// panic: `avif-parse` asserts on malformed boxes when debug assertions
    /// are enabled, as they are in this test build.
    #[cfg(feature = "avif")]
    #[test]
    fn test_avif_malformed_input_never_panics() {
        let seed = AvifEncoder::new()
            .with_speed(10)
            .encode_bytes(&test_checkerboard(8, 8))
            .unwrap();
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state % u64::try_from(n.max(1)).unwrap()).unwrap()
        };
        // Silence the caught panics' default stderr reports.
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let mut failures = 0usize;
        for round in 0..1500 {
            let mut data = seed.clone();
            let at = next(data.len());
            match round % 3 {
                0 => data[at] = u8::try_from(next(256)).unwrap(),
                1 => {
                    let value = [0u32, u32::MAX, 0x7FFF_FFFF, 65_536, 8][next(5)];
                    if at + 4 <= data.len() {
                        data[at..at + 4].copy_from_slice(&value.to_be_bytes());
                    }
                }
                _ => data.truncate(at.max(8)),
            }
            let outcome = std::panic::catch_unwind(|| {
                let _ = AvifDecoder::new().decode_bytes(&data);
                let _ = get_image_dimensions(&data);
            });
            if outcome.is_err() {
                failures += 1;
            }
        }
        std::panic::set_hook(hook);
        assert_eq!(failures, 0, "AVIF decoder let a panic escape");
    }

    /// `rawloader` panics on many malformed files; the decoder reports an
    /// error instead of relying on that crate's own handling.
    #[cfg(feature = "raw")]
    #[test]
    fn test_raw_malformed_input_never_panics() {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let mut failures = 0usize;
        for round in 0..400usize {
            let mut data = if round % 2 == 0 {
                b"II*\0\x08\0\0\0".to_vec()
            } else {
                b"MM\0*\0\0\0\x08".to_vec()
            };
            for i in 0..(16 + round) {
                data.push([0u8, 1, 2, 3, 4, 8, 0xFF, 0x11][(i * 7 + round * 3) % 8]);
            }
            let outcome = std::panic::catch_unwind(|| {
                assert!(RawDecoder::new().decode_bytes(&data).is_err());
                assert!(get_image_dimensions(&data).is_err());
            });
            if outcome.is_err() {
                failures += 1;
            }
        }
        std::panic::set_hook(hook);
        assert_eq!(failures, 0);
    }

    /// Only a CFA that is one 2x2 tile is Bayer. X-Trans is 6x6 and one of
    /// its phases starts `G B / R G`, the top-left corner of `GBRG`.
    #[cfg(feature = "raw")]
    #[test]
    fn test_detect_bayer_requires_whole_2x2_tile() {
        let bayer = |name: &str| detect_bayer_pattern(&rawloader::CFA::new(name));
        assert_eq!(bayer("RGGB"), Some(BayerPattern::Rggb));
        assert_eq!(bayer("BGGR"), Some(BayerPattern::Bggr));
        assert_eq!(bayer("GRBG"), Some(BayerPattern::Grbg));
        assert_eq!(bayer("GBRG"), Some(BayerPattern::Gbrg));
        let xtrans = rawloader::CFA::new("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG");
        assert_eq!((xtrans.width, xtrans.height), (6, 6));
        assert_eq!(
            (xtrans.color_at(0, 0), xtrans.color_at(0, 1)),
            (1, 2),
            "this phase starts like GBRG"
        );
        assert_eq!(detect_bayer_pattern(&xtrans), None);
        assert_eq!(bayer(""), None, "monochrome");
    }

    /// A linear DNG (`PhotometricInterpretation` `LinearRaw`: `ProRAW` and
    /// other demosaiced DNGs) comes from `rawloader` as three samples per
    /// pixel (`cpp == 3`, no CFA). It is RGB already, not a mosaic; it used
    /// to be rejected because its sample count is `3 * width * height`.
    #[cfg(feature = "raw")]
    #[test]
    fn test_linear_raw_rgb_is_mapped_without_demosaic() {
        let raw = rawloader::RawImage {
            make: String::new(),
            model: String::new(),
            clean_make: String::new(),
            clean_model: String::new(),
            width: 2,
            height: 1,
            cpp: 3,
            wb_coeffs: [f32::NAN; 4],
            whitelevels: [1100; 4],
            blacklevels: [100; 4],
            xyz_to_cam: [[0.0; 3]; 4],
            cfa: rawloader::CFA::new(""),
            crops: [0; 4],
            blackareas: Vec::new(),
            orientation: rawloader::Orientation::Normal,
            // (red, mid-green, black) then (white, black, over-white).
            data: rawloader::RawImageData::Integer(vec![1100, 600, 100, 1100, 0, 4000]),
        };
        assert_eq!(
            demosaic_raw(&raw).unwrap(),
            vec![255, 127, 0, 255, 255, 0, 255, 255]
        );

        // A sample count that is not `cpp * width * height` is still an
        // error, as is an unsupported sample layout.
        let mut short = raw.clone();
        short.data = rawloader::RawImageData::Integer(vec![0; 5]);
        assert!(demosaic_raw(&short).is_err());
        let mut two = raw;
        two.cpp = 2;
        two.data = rawloader::RawImageData::Integer(vec![0; 4]);
        assert!(demosaic_raw(&two).is_err());
    }

    /// An ICO wrapping `image` whose directory entry announces `w` x `h`.
    #[cfg(feature = "png")]
    fn ico_announcing(w: u8, h: u8, image: &[u8]) -> Vec<u8> {
        let mut ico = vec![0, 0, 1, 0, 1, 0, w, h, 0, 0, 1, 0, 32, 0];
        ico.extend_from_slice(&u32::try_from(image.len()).unwrap().to_le_bytes());
        ico.extend_from_slice(&22u32.to_le_bytes());
        ico.extend_from_slice(image);
        ico
    }

    /// The ICO dimension probe reads the embedded image's own header: the
    /// directory's size bytes are only a hint, and a file announcing 1x1
    /// used to probe as 1x1 while decoding to any size (which let callers
    /// that budget by the probe decode without bound).
    #[cfg(feature = "png")]
    #[test]
    fn test_ico_dimension_probe_agrees_with_decode() {
        let png = PngEncoder::new()
            .encode_bytes(&test_checkerboard(300, 20))
            .unwrap();
        let ico = ico_announcing(1, 1, &png);
        assert_eq!(ImageFormat::from_magic(&ico), ImageFormat::Ico);
        let decoded = decode_image(&ico).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (300, 20));
        assert_eq!(get_image_dimensions(&ico).unwrap(), (300, 20));

        // An embedded BMP: 3x2, stored with the doubled height.
        let mut bmp = Vec::new();
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&3i32.to_le_bytes());
        bmp.extend_from_slice(&4i32.to_le_bytes());
        bmp.extend_from_slice(&[1, 0, 32, 0]);
        bmp.extend_from_slice(&[0; 24]);
        bmp.extend_from_slice(&[0x80; 3 * 2 * 4]);
        bmp.extend_from_slice(&[0; 8]);
        let ico = ico_announcing(200, 100, &bmp);
        let decoded = decode_image(&ico).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (3, 2));
        assert_eq!(get_image_dimensions(&ico).unwrap(), (3, 2));

        // What does not decode does not probe either.
        assert!(get_image_dimensions(&ico_announcing(1, 1, &bmp[..20])).is_err());
        assert!(get_image_dimensions(&ico[..30]).is_err());
    }

    /// An opaque image is written as an RGB PNG and so decodes as opaque
    /// again (it used to come back `Unpremul`); one with alpha keeps it.
    #[cfg(feature = "png")]
    #[test]
    fn test_png_round_trip_keeps_opaqueness() {
        let pixels = vec![10, 20, 30, 255, 40, 50, 60, 255];
        let opaque = rgba_image(2, 1, pixels.clone(), skia_rs_core::AlphaType::Opaque);
        let png = PngEncoder::new().encode_bytes(&opaque).unwrap();
        let decoded = decode_image(&png).unwrap();
        assert_eq!(decoded.alpha_type(), skia_rs_core::AlphaType::Opaque);
        assert!(decoded.is_opaque());
        assert_eq!(decoded.peek_pixels().unwrap(), pixels.as_slice());

        let translucent = vec![10, 20, 30, 128, 40, 50, 60, 255];
        let image = rgba_image(2, 1, translucent.clone(), skia_rs_core::AlphaType::Unpremul);
        let png = PngEncoder::new().encode_bytes(&image).unwrap();
        let decoded = decode_image(&png).unwrap();
        assert_eq!(decoded.alpha_type(), skia_rs_core::AlphaType::Unpremul);
        assert_eq!(decoded.peek_pixels().unwrap(), translucent.as_slice());
    }

    /// The AVIF probe never reports less than the AV1 sequence header
    /// declares, which is what a decode produces.
    #[cfg(feature = "avif")]
    #[test]
    fn test_avif_dimension_probe_covers_the_coded_size() {
        let mut avif = AvifEncoder::new()
            .with_speed(10)
            .encode_bytes(&test_checkerboard(16, 8))
            .unwrap();
        // Shrink the container's claim (`ispe`) to 1x1; the coded frames
        // are still 16x8.
        let pos = avif.windows(4).position(|w| w == b"ispe").unwrap();
        avif[pos + 8..pos + 12].copy_from_slice(&1u32.to_be_bytes());
        avif[pos + 12..pos + 16].copy_from_slice(&1u32.to_be_bytes());
        let (width, height) = get_image_dimensions(&avif).unwrap();
        assert!(width >= 16 && height >= 8, "{width}x{height}");
        if let Ok(decoded) = decode_image(&avif) {
            assert!(decoded.width() <= width && decoded.height() <= height);
        }
    }
}
