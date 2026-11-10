//! Lazy/deferred images.
//!
//! Lazy images defer pixel generation until the pixels are actually needed.
//! This is useful for:
//! - Delaying expensive decode operations
//! - Memory-efficient image handling
//! - Procedural image generation
//!
//! Corresponds to Skia's lazy image generation via `SkImageGenerator`.

use crate::{GeneratorError, GeneratorResult, Image, ImageGenerator, ImageInfo};
use skia_rs_core::{AlphaType, ColorSpace, ColorType, Rect};
use std::sync::Arc;

/// The state of a lazy image's pixel data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LazyImageState {
    /// Pixels have not been generated yet.
    NotGenerated,
    /// Pixels are currently being generated.
    Generating,
    /// Pixels have been generated and cached.
    Generated,
    /// Generation failed.
    Failed,
}

/// A lazy/deferred image.
///
/// `LazyImage` wraps an `ImageGenerator` and defers pixel generation
/// until explicitly requested. The generated pixels are then cached
/// for future access.
///
/// # Memory Behavior
///
/// - Before `ensure_pixels_generated()`: Only stores the generator
/// - After `ensure_pixels_generated()`: Stores generated pixel data
/// - `discard_pixels()`: Returns to the not-generated state
///
/// This allows memory-efficient handling of images that may not be
/// immediately displayed.
///
/// # Thread Safety
///
/// `LazyImage` is thread-safe. Pixel generation is synchronized,
/// ensuring only one thread generates pixels while others wait.
///
/// # Example
///
/// ```ignore
/// use skia_rs_codec::{LazyImage, EncodedImageGenerator};
///
/// // Create a lazy image from encoded data
/// let data = std::fs::read("image.png").unwrap();
/// let generator = EncodedImageGenerator::new(data).unwrap();
/// let lazy_image = LazyImage::from_generator(Box::new(generator));
///
/// // Pixels are not decoded yet
/// assert!(!lazy_image.is_generated());
///
/// // Generate pixels on demand
/// lazy_image.ensure_pixels_generated().unwrap();
/// assert!(lazy_image.is_generated());
///
/// // Access the pixels
/// let pixels = lazy_image.peek_pixels().unwrap();
/// ```
pub struct LazyImage {
    inner: Arc<LazyImageInner>,
}

struct LazyImageInner {
    generator: Box<dyn ImageGenerator>,
    /// Generation state and the cached pixels guarded together under one
    /// mutex, with a condvar so late arrivals block on the generating thread
    /// instead of racing or erroring.
    gen_state: parking_lot::Mutex<GenState>,
    cv: parking_lot::Condvar,
}

struct GenState {
    state: LazyImageState,
    cached: Option<CachedPixels>,
    /// The thread currently running the generator (set exactly while
    /// `state == Generating`), used to detect re-entrant generation.
    generating_thread: Option<std::thread::ThreadId>,
}

struct CachedPixels {
    pixels: Vec<u8>,
    row_bytes: usize,
}

impl Clone for LazyImage {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl std::fmt::Debug for LazyImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyImage")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("color_type", &self.color_type())
            .field("state", &self.state())
            .finish()
    }
}

impl LazyImage {
    /// Create a lazy image from an image generator.
    #[must_use]
    pub fn from_generator(generator: Box<dyn ImageGenerator>) -> Self {
        Self {
            inner: Arc::new(LazyImageInner {
                generator,
                gen_state: parking_lot::Mutex::new(GenState {
                    state: LazyImageState::NotGenerated,
                    cached: None,
                    generating_thread: None,
                }),
                cv: parking_lot::Condvar::new(),
            }),
        }
    }

    /// Create a lazy image from encoded data.
    #[must_use]
    pub fn from_encoded(data: Vec<u8>) -> Option<Self> {
        let generator = crate::EncodedImageGenerator::new(data)?;
        Some(Self::from_generator(Box::new(generator)))
    }

    /// Create a lazy image from shared encoded data.
    #[must_use]
    pub fn from_encoded_shared(data: Arc<[u8]>) -> Option<Self> {
        let generator = crate::EncodedImageGenerator::from_shared(data)?;
        Some(Self::from_generator(Box::new(generator)))
    }

    /// Get the image width.
    #[inline]
    #[must_use]
    pub fn width(&self) -> i32 {
        self.inner.generator.width()
    }

    /// Get the image height.
    #[inline]
    #[must_use]
    pub fn height(&self) -> i32 {
        self.inner.generator.height()
    }

    /// Get the image dimensions as (width, height).
    #[inline]
    #[must_use]
    pub fn dimensions(&self) -> (i32, i32) {
        (self.width(), self.height())
    }

    /// Get the image bounds as a rectangle.
    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Rect {
        Rect::from_xywh(
            0.0,
            0.0,
            skia_rs_core::cast::scalar_from_i32(self.width()),
            skia_rs_core::cast::scalar_from_i32(self.height()),
        )
    }

    /// Get the image info.
    #[inline]
    #[must_use]
    pub fn info(&self) -> &ImageInfo {
        self.inner.generator.info()
    }

    /// Get the color type.
    #[inline]
    #[must_use]
    pub fn color_type(&self) -> ColorType {
        self.info().color_type
    }

    /// Get the alpha type.
    #[inline]
    #[must_use]
    pub fn alpha_type(&self) -> AlphaType {
        self.info().alpha_type
    }

    /// Get the color space.
    #[inline]
    #[must_use]
    pub fn color_space(&self) -> Option<&ColorSpace> {
        self.info().color_space()
    }

    /// Returns true if the image is opaque.
    #[inline]
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        self.info().is_opaque()
    }

    /// Get the unique ID.
    #[inline]
    #[must_use]
    pub fn unique_id(&self) -> u32 {
        self.inner.generator.unique_id()
    }

    /// Get the current state of pixel generation.
    #[must_use]
    pub fn state(&self) -> LazyImageState {
        self.inner.gen_state.lock().state
    }

    /// Check if pixels have been generated.
    #[inline]
    #[must_use]
    pub fn is_generated(&self) -> bool {
        self.state() == LazyImageState::Generated
    }

    /// Check if generation has failed.
    #[inline]
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.state() == LazyImageState::Failed
    }

    /// Get a reference to the original encoded data, if available.
    #[must_use]
    pub fn ref_encoded_data(&self) -> Option<Arc<[u8]>> {
        self.inner.generator.ref_encoded_data()
    }

    /// Ensure pixels are generated.
    ///
    /// If pixels have already been generated, this is a no-op. If another
    /// thread is currently generating, this **blocks** on a condition
    /// variable until that thread publishes its result, then returns it —
    /// concurrent callers never see a spurious "generation in progress"
    /// error. If generation fails, the failure is cached and returned on
    /// subsequent calls until [`discard_pixels`](Self::discard_pixels)
    /// clears it.
    ///
    /// # Errors
    /// Returns the generator's error if pixel generation fails (including
    /// the cached failure from a previous call), and an error — not a
    /// deadlock — if the generator re-enters this image while it is
    /// generating.
    pub fn ensure_pixels_generated(&self) -> GeneratorResult<()> {
        self.lock_generated().map(drop)
    }

    /// Ensure pixels are generated and return the state lock **still
    /// held**, with `state == Generated` and `cached` populated.
    ///
    /// Readers use this instead of `ensure_pixels_generated()` followed by a
    /// second `lock()`: releasing the lock in between would let another
    /// clone's `discard_pixels()` empty the cache, making a read fail even
    /// though generation succeeded.
    fn lock_generated(&self) -> GeneratorResult<parking_lot::MutexGuard<'_, GenState>> {
        let mut guard = self.inner.gen_state.lock();
        loop {
            match guard.state {
                LazyImageState::Generated => return Ok(guard),
                LazyImageState::Failed => {
                    return Err(GeneratorError::GenerateFailed(
                        "Previous generation failed".into(),
                    ));
                }
                LazyImageState::Generating => {
                    // The generator itself asked for this image's pixels
                    // (directly or through a clone). Waiting would park
                    // this thread on a condvar only it can signal.
                    if guard.generating_thread == Some(std::thread::current().id()) {
                        return Err(GeneratorError::GenerateFailed(
                            "re-entrant pixel generation from the image's own generator".into(),
                        ));
                    }
                    // Another thread is decoding; wait for it to finish and
                    // re-check the state it published.
                    self.inner.cv.wait(&mut guard);
                }
                LazyImageState::NotGenerated => {
                    // Claim the generation slot, then release the lock so
                    // the (potentially expensive) decode does not block
                    // waiters from parking on the condvar.
                    guard.state = LazyImageState::Generating;
                    guard.generating_thread = Some(std::thread::current().id());
                    drop(guard);

                    // Everything between claiming the slot and publishing
                    // the result runs under `catch_unwind` — including the
                    // generator's `info()` and the buffer allocation, not
                    // just `get_pixels`. parking_lot mutexes do not poison,
                    // so a panic that escaped with the state still at
                    // `Generating` would leave condvar waiters blocked
                    // forever. Catch the unwind, publish `Failed` + notify,
                    // then resume the panic.
                    let result =
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            self.generate_pixels()
                        })) {
                            Ok(result) => result,
                            Err(payload) => {
                                let mut guard = self.inner.gen_state.lock();
                                guard.state = LazyImageState::Failed;
                                guard.generating_thread = None;
                                drop(guard);
                                self.inner.cv.notify_all();
                                std::panic::resume_unwind(payload);
                            }
                        };

                    guard = self.inner.gen_state.lock();
                    guard.generating_thread = None;
                    match result {
                        Ok(cached) => {
                            guard.cached = Some(cached);
                            guard.state = LazyImageState::Generated;
                            // Wake every waiter so they observe Generated.
                            self.inner.cv.notify_all();
                            return Ok(guard);
                        }
                        Err(e) => {
                            guard.state = LazyImageState::Failed;
                            drop(guard);
                            // Wake every waiter so they observe Failed.
                            self.inner.cv.notify_all();
                            return Err(e);
                        }
                    }
                }
            }
        }
    }

    /// Run the generator into a freshly allocated buffer.
    ///
    /// The allocation is fallible: a generator advertising absurd
    /// dimensions yields an error rather than a capacity-overflow panic or
    /// an allocator abort.
    fn generate_pixels(&self) -> GeneratorResult<CachedPixels> {
        let info = self.inner.generator.info();
        let row_bytes = info.min_row_bytes();
        let size = info.compute_byte_size(row_bytes);
        let mut pixels = crate::image::try_zeroed_vec(size).ok_or_else(|| {
            GeneratorError::GenerateFailed(format!("cannot allocate {size} bytes of pixels"))
        })?;
        self.inner
            .generator
            .get_pixels(info, &mut pixels, row_bytes)?;
        Ok(CachedPixels { pixels, row_bytes })
    }

    /// Discard cached pixels to free memory.
    ///
    /// After calling this, `is_generated()` returns false and the next
    /// `ensure_pixels_generated()` call will regenerate the pixels. A
    /// cached *failure* is discarded as well, so a generator that failed
    /// transiently gets another attempt. A generation that is in progress
    /// (on any thread) is left alone.
    pub fn discard_pixels(&self) {
        let mut guard = self.inner.gen_state.lock();
        if matches!(
            guard.state,
            LazyImageState::Generated | LazyImageState::Failed
        ) {
            guard.cached = None;
            guard.state = LazyImageState::NotGenerated;
        }
    }

    /// Get direct access to the already-generated pixel data.
    ///
    /// Returns `Some(pixmap)` only when pixels have **already** been
    /// generated; it never triggers a decode (that would be a surprising
    /// side effect for a "peek"). Call [`ensure_pixels_generated`] first if
    /// you need the pixels produced.
    ///
    /// [`ensure_pixels_generated`]: LazyImage::ensure_pixels_generated
    ///
    /// # Locking
    ///
    /// The returned [`PeekedPixels`] guard holds the image's internal lock
    /// for as long as it is alive, so the pixels cannot be discarded or
    /// regenerated out from under the borrow — not even through another
    /// clone of this `LazyImage` on another thread (such a call blocks
    /// until the guard drops). Consequently, do **not** call
    /// [`discard_pixels`], [`ensure_pixels_generated`], or any other
    /// `LazyImage` method from the same thread while holding the guard;
    /// that would self-deadlock. Copy what you need and drop the guard.
    ///
    /// [`discard_pixels`]: LazyImage::discard_pixels
    #[must_use]
    pub fn peek_pixels(&self) -> Option<PeekedPixels<'_>> {
        let guard = self.inner.gen_state.lock();
        if guard.state != LazyImageState::Generated || guard.cached.is_none() {
            return None;
        }
        Some(PeekedPixels { guard })
    }

    /// Read pixels into a provided buffer.
    ///
    /// Returns `false` (copying nothing) if generation fails or if the
    /// destination is too small to hold every row — no silent partial copy.
    pub fn read_pixels(&self, dst: &mut [u8], dst_row_bytes: usize) -> bool {
        // Ensure generated, keeping the lock so a concurrent
        // `discard_pixels` cannot empty the cache before we read it.
        let Ok(guard) = self.lock_generated() else {
            return false;
        };
        let Some(ref cached) = guard.cached else {
            return false;
        };
        let info = self.info();
        let bytes_per_pixel = info.bytes_per_pixel();
        let width = usize::try_from(info.width).unwrap_or(0);
        let height = usize::try_from(info.height).unwrap_or(0);
        let copy_len = width * bytes_per_pixel;

        // Validate that the whole image fits in both buffers before copying
        // anything, so a too-small destination reports failure rather than a
        // partially-filled buffer.
        if height == 0 {
            return true;
        }
        // `dst_row_bytes` is caller-supplied and may be a hostile
        // near-`usize::MAX` value; use checked arithmetic so a wrapping
        // multiply can't slip a too-small destination past this precheck.
        let Some(last_dst) = (height - 1)
            .checked_mul(dst_row_bytes)
            .and_then(|v| v.checked_add(copy_len))
        else {
            return false;
        };
        let Some(last_src) = (height - 1)
            .checked_mul(cached.row_bytes)
            .and_then(|v| v.checked_add(copy_len))
        else {
            return false;
        };
        if last_dst > dst.len() || last_src > cached.pixels.len() {
            return false;
        }

        for y in 0..height {
            let src_offset = y * cached.row_bytes;
            let dst_offset = y * dst_row_bytes;
            dst[dst_offset..dst_offset + copy_len]
                .copy_from_slice(&cached.pixels[src_offset..src_offset + copy_len]);
        }
        drop(guard);
        true
    }

    /// Convert to an immutable `Image`.
    ///
    /// This generates pixels if needed and creates a copy.
    #[must_use]
    pub fn to_image(&self) -> Option<Image> {
        // Ensure pixels are generated, keeping the lock so a concurrent
        // `discard_pixels` cannot empty the cache before we copy it.
        let guard = self.lock_generated().ok()?;
        let image = guard.cached.as_ref().and_then(|cached| {
            Image::from_raster_data(self.info(), &cached.pixels, cached.row_bytes)
        });
        drop(guard);
        image
    }

    /// Make a subset of this lazy image.
    ///
    /// Returns a new lazy image that will generate only the subset.
    #[must_use]
    pub fn make_subset(&self, subset: &Rect) -> Option<Self> {
        // Generate full image first, then take subset
        let image = self.to_image()?;
        let subset_image = image.make_subset(subset)?;

        // Wrap in a pre-generated lazy image
        Some(Self::from_image(subset_image))
    }

    /// Create a lazy image from an already-decoded image.
    ///
    /// This is useful for wrapping existing images in the lazy interface.
    #[must_use]
    pub fn from_image(image: Image) -> Self {
        let generator = RasterImageGenerator::new(image);
        Self::from_generator(Box::new(generator))
    }
}

/// A borrowed view of a [`LazyImage`]'s generated pixels.
///
/// Returned by [`LazyImage::peek_pixels`]. Dereferences to `&[u8]`. The
/// guard holds the image's internal lock, which is what makes the borrow
/// sound: `discard_pixels` (from this or any clone, on any thread) cannot
/// free the buffer while a `PeekedPixels` is alive — it blocks until the
/// guard is dropped. Do not call other `LazyImage` methods on the same
/// thread while holding the guard (self-deadlock).
pub struct PeekedPixels<'a> {
    guard: parking_lot::MutexGuard<'a, GenState>,
}

impl PeekedPixels<'_> {
    /// The row stride, in bytes, of the pixel buffer.
    ///
    /// # Panics
    /// Never in practice: [`LazyImage::peek_pixels`] only constructs this
    /// guard when `cached` is `Some`, and the lock stays held for the
    /// guard's lifetime, so `cached` cannot become `None` first.
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        self.guard.cached.as_ref().expect("cached pixels").row_bytes
    }
}

impl std::ops::Deref for PeekedPixels<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.guard.cached.as_ref().expect("cached pixels").pixels
    }
}

/// A generator that wraps an existing raster image.
struct RasterImageGenerator {
    image: Image,
    /// Drawn from the *generator* ID counter. The wrapped image's own ID
    /// comes from a separate counter that also starts at 1, so reusing it
    /// here would collide with other generators' IDs.
    unique_id: u32,
}

impl RasterImageGenerator {
    fn new(image: Image) -> Self {
        Self {
            image,
            unique_id: crate::next_generator_id(),
        }
    }
}

impl ImageGenerator for RasterImageGenerator {
    fn info(&self) -> &ImageInfo {
        self.image.info()
    }

    fn unique_id(&self) -> u32 {
        self.unique_id
    }

    fn on_get_pixels(&self, pixels: &mut [u8], row_bytes: usize) -> GeneratorResult<()> {
        let info = self.info();
        let bytes_per_pixel = info.bytes_per_pixel();
        let width = usize::try_from(info.width).unwrap_or(0);
        let height = usize::try_from(info.height).unwrap_or(0);

        let Some(src_pixels) = self.image.peek_pixels() else {
            return Err(GeneratorError::GenerateFailed(
                "Failed to access image pixels".into(),
            ));
        };
        let src_row_bytes = self.image.row_bytes();

        for y in 0..height {
            let src_offset = y * src_row_bytes;
            let dst_offset = y * row_bytes;
            let copy_len = width * bytes_per_pixel;

            pixels[dst_offset..dst_offset + copy_len]
                .copy_from_slice(&src_pixels[src_offset..src_offset + copy_len]);
        }
        Ok(())
    }
}

/// A lazy image reference (shared ownership).
pub type LazyImageRef = Arc<LazyImage>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SolidColorGenerator;

    #[test]
    fn test_lazy_image_creation() {
        let generator = SolidColorGenerator::new(100, 100, [255, 0, 0, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        assert_eq!(lazy.dimensions(), (100, 100));
        assert!(!lazy.is_generated());
    }

    #[test]
    fn test_lazy_image_generation() {
        let generator = SolidColorGenerator::new(10, 10, [128, 64, 32, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        assert_eq!(lazy.state(), LazyImageState::NotGenerated);

        lazy.ensure_pixels_generated().unwrap();

        assert_eq!(lazy.state(), LazyImageState::Generated);
        assert!(lazy.is_generated());
    }

    #[test]
    fn test_lazy_image_read_pixels() {
        let generator = SolidColorGenerator::new(10, 10, [255, 128, 64, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        let mut pixels = vec![0u8; 10 * 10 * 4];
        assert!(lazy.read_pixels(&mut pixels, 10 * 4));

        // Verify first pixel color
        assert_eq!(pixels[0], 255); // R
        assert_eq!(pixels[1], 128); // G
        assert_eq!(pixels[2], 64); // B
        assert_eq!(pixels[3], 255); // A
    }

    #[test]
    fn test_lazy_image_discard() {
        let generator = SolidColorGenerator::new(10, 10, [255, 0, 0, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        lazy.ensure_pixels_generated().unwrap();
        assert!(lazy.is_generated());

        lazy.discard_pixels();
        assert!(!lazy.is_generated());

        // Can regenerate
        lazy.ensure_pixels_generated().unwrap();
        assert!(lazy.is_generated());
    }

    #[test]
    fn test_lazy_image_to_image() {
        let generator = SolidColorGenerator::new(50, 50, [0, 255, 0, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        let image = lazy.to_image().unwrap();
        assert_eq!(image.dimensions(), (50, 50));
    }

    #[test]
    fn test_lazy_image_from_image() {
        let info = ImageInfo::new(20, 20, ColorType::Rgba8888, AlphaType::Premul);
        let pixels = vec![100u8; 20 * 20 * 4];
        let image = Image::from_raster_data(&info, &pixels, 20 * 4).unwrap();

        let lazy = LazyImage::from_image(image);
        assert_eq!(lazy.dimensions(), (20, 20));

        // Already has pixel data via generator
        lazy.ensure_pixels_generated().unwrap();
        assert!(lazy.is_generated());
    }

    #[test]
    fn test_lazy_image_thread_safety() {
        use std::thread;

        let generator = SolidColorGenerator::new(10, 10, [255, 0, 0, 255]);
        let lazy = Arc::new(LazyImage::from_generator(Box::new(generator)));

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let lazy = Arc::clone(&lazy);
                thread::spawn(move || {
                    lazy.ensure_pixels_generated().unwrap();
                    assert!(lazy.is_generated());
                })
            })
            .collect();

        for handle in handles {
            handle.join().unwrap();
        }
    }

    /// A generator that sleeps during decode and counts how many times its
    /// pixel-producing path actually ran. Used to prove waiters block on the
    /// generating thread instead of racing into a second decode or erroring.
    struct CountingSlowGenerator {
        info: ImageInfo,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ImageGenerator for CountingSlowGenerator {
        fn info(&self) -> &ImageInfo {
            &self.info
        }
        fn on_get_pixels(&self, pixels: &mut [u8], _row_bytes: usize) -> GeneratorResult<()> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(50));
            for b in pixels.iter_mut() {
                *b = 77;
            }
            Ok(())
        }
    }

    /// Concurrent `ensure_pixels_generated` calls must all succeed while the
    /// generator's decode runs exactly once — late arrivals block on the
    /// generating thread rather than erroring with "generation in progress".
    #[test]
    fn test_concurrent_generation_blocks_and_runs_once() {
        use std::thread;

        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let generator = CountingSlowGenerator {
            info: ImageInfo::new(8, 8, ColorType::Rgba8888, AlphaType::Premul),
            calls: Arc::clone(&calls),
        };
        let lazy = Arc::new(LazyImage::from_generator(Box::new(generator)));

        let handles: Vec<_> = (0..6)
            .map(|_| {
                let lazy = Arc::clone(&lazy);
                thread::spawn(move || {
                    // Every caller must observe success, never an error.
                    lazy.ensure_pixels_generated()
                        .expect("waiters must not error");
                    assert!(lazy.is_generated());
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "decode must run exactly once despite concurrent callers"
        );
    }

    /// `peek_pixels` returns `None` before generation (no decode side
    /// effect) and `Some` after the pixels exist.
    #[test]
    fn test_peek_pixels_only_after_generation() {
        let generator = SolidColorGenerator::new(3, 3, [9, 8, 7, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        // Peeking must not trigger a decode.
        assert!(lazy.peek_pixels().is_none());
        assert_eq!(lazy.state(), LazyImageState::NotGenerated);

        lazy.ensure_pixels_generated().unwrap();
        let px = lazy
            .peek_pixels()
            .expect("pixels available after generation");
        assert_eq!(&px[0..4], &[9, 8, 7, 255]);
        drop(px);
    }

    /// The `PeekedPixels` guard holds the internal lock, so a concurrent
    /// `discard_pixels` through a *clone* blocks until the guard drops —
    /// the peeked bytes can never dangle.
    #[test]
    fn test_peek_pixels_guard_blocks_concurrent_discard() {
        use std::thread;

        let generator = SolidColorGenerator::new(2, 2, [5, 6, 7, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));
        lazy.ensure_pixels_generated().unwrap();

        let px = lazy.peek_pixels().expect("generated");
        let clone = lazy.clone();
        let discarder = thread::spawn(move || {
            // Must block until the guard below is dropped.
            clone.discard_pixels();
        });

        // Give the discarder ample time to run; the buffer must still be
        // intact because the guard holds the lock.
        thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(&px[0..4], &[5, 6, 7, 255], "pixels valid while guard held");
        drop(px);

        discarder.join().unwrap();
        assert!(!lazy.is_generated(), "discard proceeded after guard drop");
    }

    /// A generator that panics during decode.
    struct PanickingGenerator {
        info: ImageInfo,
    }

    impl ImageGenerator for PanickingGenerator {
        fn info(&self) -> &ImageInfo {
            &self.info
        }
        fn on_get_pixels(&self, _pixels: &mut [u8], _row_bytes: usize) -> GeneratorResult<()> {
            panic!("generator blew up");
        }
    }

    /// If the generator panics mid-decode, the state must flip to `Failed`
    /// and condvar waiters must be woken — never left blocking forever on a
    /// state stuck at `Generating` (`parking_lot` does not poison).
    #[test]
    fn test_generator_panic_fails_waiters_instead_of_hanging() {
        use std::thread;

        let generator = PanickingGenerator {
            info: ImageInfo::new(2, 2, ColorType::Rgba8888, AlphaType::Premul),
        };
        let lazy = Arc::new(LazyImage::from_generator(Box::new(generator)));

        // First caller panics (the unwind guard re-raises the panic after
        // publishing Failed).
        let l1 = Arc::clone(&lazy);
        let panicker = thread::spawn(move || {
            let _ = l1.ensure_pixels_generated();
        });
        assert!(panicker.join().is_err(), "generator panic propagates");

        // Late caller must observe Failed and get an Err — not hang.
        assert_eq!(lazy.state(), LazyImageState::Failed);
        assert!(lazy.ensure_pixels_generated().is_err());
        assert!(lazy.peek_pixels().is_none());
    }

    /// A generator that asks its own `LazyImage` for pixels mid-decode.
    struct ReentrantGenerator {
        info: ImageInfo,
        owner: Arc<std::sync::Mutex<Option<LazyImage>>>,
        inner_errors: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ImageGenerator for ReentrantGenerator {
        fn info(&self) -> &ImageInfo {
            &self.info
        }
        fn on_get_pixels(&self, pixels: &mut [u8], _row_bytes: usize) -> GeneratorResult<()> {
            let owner = self.owner.lock().unwrap().clone();
            if let Some(lazy) = owner {
                let mut scratch = [0u8; 16];
                let failures = usize::from(lazy.ensure_pixels_generated().is_err())
                    + usize::from(lazy.to_image().is_none())
                    + usize::from(!lazy.read_pixels(&mut scratch, 8));
                self.inner_errors
                    .fetch_add(failures, std::sync::atomic::Ordering::SeqCst);
            }
            pixels.fill(42);
            Ok(())
        }
    }

    /// Regression: a generator re-entering its own image waited on the
    /// condvar that only it could signal — a permanent self-deadlock. The
    /// inner calls now fail and the outer generation completes.
    #[test]
    fn test_reentrant_generation_errors_instead_of_deadlocking() {
        let owner = Arc::new(std::sync::Mutex::new(None));
        let inner_errors = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let lazy = LazyImage::from_generator(Box::new(ReentrantGenerator {
            info: ImageInfo::new(2, 2, ColorType::Rgba8888, AlphaType::Premul),
            owner: Arc::clone(&owner),
            inner_errors: Arc::clone(&inner_errors),
        }));
        *owner.lock().unwrap() = Some(lazy.clone());

        lazy.ensure_pixels_generated()
            .expect("outer generation succeeds");
        assert_eq!(
            inner_errors.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "all three re-entrant calls must fail"
        );
        assert_eq!(lazy.state(), LazyImageState::Generated);
        assert_eq!(&lazy.peek_pixels().unwrap()[..], &[42u8; 16]);

        // Break the test's reference cycle.
        *owner.lock().unwrap() = None;
    }

    /// A generator that fails until told to succeed.
    struct FlakyGenerator {
        info: ImageInfo,
        healthy: Arc<std::sync::atomic::AtomicBool>,
    }

    impl ImageGenerator for FlakyGenerator {
        fn info(&self) -> &ImageInfo {
            &self.info
        }
        fn on_get_pixels(&self, pixels: &mut [u8], _row_bytes: usize) -> GeneratorResult<()> {
            if self.healthy.load(std::sync::atomic::Ordering::SeqCst) {
                pixels.fill(7);
                Ok(())
            } else {
                Err(GeneratorError::IoError("not yet".into()))
            }
        }
    }

    /// Regression: `Failed` was permanent — `discard_pixels` only reset a
    /// `Generated` image, so a transient failure could never be retried.
    #[test]
    fn test_discard_pixels_clears_cached_failure() {
        let healthy = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let lazy = LazyImage::from_generator(Box::new(FlakyGenerator {
            info: ImageInfo::new(1, 1, ColorType::Rgba8888, AlphaType::Premul),
            healthy: Arc::clone(&healthy),
        }));

        assert!(lazy.ensure_pixels_generated().is_err());
        assert_eq!(lazy.state(), LazyImageState::Failed);
        healthy.store(true, std::sync::atomic::Ordering::SeqCst);
        // Still the cached failure: the generator is not re-run.
        assert!(lazy.ensure_pixels_generated().is_err());

        lazy.discard_pixels();
        assert_eq!(lazy.state(), LazyImageState::NotGenerated);
        lazy.ensure_pixels_generated().expect("retry succeeds");
        assert_eq!(&lazy.peek_pixels().unwrap()[..], &[7, 7, 7, 7]);
    }

    /// `read_pixels` must report failure (no partial copy) when the
    /// destination cannot hold the whole image.
    #[test]
    fn test_read_pixels_rejects_small_destination() {
        let generator = SolidColorGenerator::new(4, 4, [1, 2, 3, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        let mut too_small = vec![0u8; 4 * 4 * 4 - 1];
        assert!(!lazy.read_pixels(&mut too_small, 4 * 4));
        // Nothing should have been written.
        assert!(too_small.iter().all(|&b| b == 0));

        let mut ok = vec![0u8; 4 * 4 * 4];
        assert!(lazy.read_pixels(&mut ok, 4 * 4));
    }

    /// A hostile near-`usize::MAX` `dst_row_bytes` must not wrap the
    /// destination-fits precheck's multiply; `read_pixels` must return
    /// `false` instead of panicking (overflow) or copying out of bounds.
    #[test]
    fn test_read_pixels_rejects_overflowing_row_bytes() {
        let generator = SolidColorGenerator::new(4, 4, [1, 2, 3, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        let mut dst = vec![0u8; 4 * 4 * 4];
        assert!(!lazy.read_pixels(&mut dst, usize::MAX - 1));
    }

    /// A generator advertising an unallocatable size must produce an error
    /// and leave the image in `Failed` — not panic out of the generation
    /// slot with the state stuck at `Generating`, which blocked every later
    /// caller on the condvar forever.
    #[test]
    fn test_unallocatable_generator_fails_instead_of_hanging() {
        let generator = SolidColorGenerator::new(i32::MAX, i32::MAX, [1, 2, 3, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));

        assert!(lazy.ensure_pixels_generated().is_err());
        assert_eq!(lazy.state(), LazyImageState::Failed);
        // Later callers return promptly with the cached failure.
        assert!(lazy.ensure_pixels_generated().is_err());
        assert!(lazy.to_image().is_none());
        let mut dst = [0u8; 4];
        assert!(!lazy.read_pixels(&mut dst, 4));
    }

    /// A generator whose `info()` panics once generation has been claimed.
    struct PanickingInfoGenerator {
        info: ImageInfo,
        armed: std::sync::atomic::AtomicBool,
    }

    impl ImageGenerator for PanickingInfoGenerator {
        fn info(&self) -> &ImageInfo {
            assert!(
                !self.armed.load(std::sync::atomic::Ordering::SeqCst),
                "info blew up"
            );
            &self.info
        }
        fn on_get_pixels(&self, _pixels: &mut [u8], _row_bytes: usize) -> GeneratorResult<()> {
            Ok(())
        }
    }

    /// A panic anywhere inside the generation slot — here in `info()`,
    /// before `get_pixels` is reached — must still publish `Failed`.
    #[test]
    fn test_panic_before_get_pixels_does_not_strand_generating_state() {
        let lazy = Arc::new(LazyImage::from_generator(Box::new(
            PanickingInfoGenerator {
                info: ImageInfo::new(2, 2, ColorType::Rgba8888, AlphaType::Premul),
                armed: std::sync::atomic::AtomicBool::new(true),
            },
        )));

        let l1 = Arc::clone(&lazy);
        let panicker = std::thread::spawn(move || {
            let _ = l1.ensure_pixels_generated();
        });
        assert!(panicker.join().is_err(), "generator panic propagates");

        // Not stuck at `Generating`: this returns instead of blocking.
        assert_eq!(lazy.inner.gen_state.lock().state, LazyImageState::Failed);
    }

    /// Lazy images wrapping a raster image draw their ID from the generator
    /// counter. Reusing the wrapped image's own ID (a different counter,
    /// also starting at 1) aliased unrelated lazy images.
    #[test]
    fn test_from_image_unique_id_uses_generator_counter() {
        let info = ImageInfo::new(1, 1, ColorType::Rgba8888, AlphaType::Premul);
        let image = Image::from_raster_data(&info, &[0, 0, 0, 255], 4).unwrap();

        let a = LazyImage::from_image(image.clone());
        let b = LazyImage::from_image(image);
        let solid =
            LazyImage::from_generator(Box::new(SolidColorGenerator::new(1, 1, [0, 0, 0, 255])));

        // Stable per lazy image, distinct across lazy images.
        assert_eq!(a.unique_id(), a.unique_id());
        assert_ne!(a.unique_id(), b.unique_id());
        assert_ne!(a.unique_id(), solid.unique_id());
        assert_ne!(b.unique_id(), solid.unique_id());
    }

    /// `to_image` / `read_pixels` must not observe the cache being emptied
    /// by a concurrent `discard_pixels` between "ensure generated" and the
    /// read: they hold the lock across both steps.
    #[test]
    fn test_readers_survive_concurrent_discard() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::thread;

        let generator = SolidColorGenerator::new(2, 2, [4, 5, 6, 255]);
        let lazy = LazyImage::from_generator(Box::new(generator));
        let stop = Arc::new(AtomicBool::new(false));

        let discarder = {
            let lazy = lazy.clone();
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    lazy.discard_pixels();
                }
            })
        };

        let mut dst = [0u8; 16];
        for _ in 0..20_000 {
            let image = lazy.to_image().expect("to_image must not lose the cache");
            assert_eq!(&image.peek_pixels().unwrap()[0..4], &[4, 5, 6, 255]);
            assert!(
                lazy.read_pixels(&mut dst, 8),
                "read_pixels must not lose the cache"
            );
            assert_eq!(&dst[0..4], &[4, 5, 6, 255]);
        }

        stop.store(true, Ordering::Relaxed);
        discarder.join().unwrap();
    }
}
