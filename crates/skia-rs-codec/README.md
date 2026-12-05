# skia-rs-codec

Image encoding and decoding for [skia-rs](https://github.com/quinnjr/skia-rs), a pure Rust implementation of the Skia 2D graphics library.

## Features

- **Image**: Immutable image with pixel access
- **PNG**: Read/write support
- **JPEG**: Read/write support
- **GIF**: Read support (including animation frames)
- **WebP**: Read/write support
- **Format detection**: Automatic format identification

## Feature Flags

| Feature | Default | Description |
|---------|---------|-------------|
| `png`   | ✅ | PNG codec |
| `jpeg`  | ✅ | JPEG codec |
| `gif`   | ✅ | GIF codec |
| `webp`  | ❌ | WebP codec (pulls in `libwebp-sys`) |
| `avif`  | ❌ | AVIF codec (builds libaom: needs CMake and NASM) |
| `raw`   | ❌ | Camera RAW decoding |

## Usage

```rust
use skia_rs_codec::{ImageEncoder, ImageFormat, PngEncoder, decode_image};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read("photo.jpg")?;

    // Detect the format from the leading bytes
    let format = ImageFormat::from_magic(&data);
    println!("Format: {format:?}");

    // Decode; the decoder is chosen from the detected format
    let image = decode_image(&data)?;
    println!("Size: {}x{}", image.width(), image.height());

    // Encode to PNG
    let png_data = PngEncoder::new().encode_bytes(&image)?;
    std::fs::write("photo.png", png_data)?;

    Ok(())
}
```

## License

MIT OR Apache-2.0

See the [main repository](https://github.com/quinnjr/skia-rs) for more information.
