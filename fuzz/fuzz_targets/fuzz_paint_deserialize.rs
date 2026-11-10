#![no_main]

use libfuzzer_sys::fuzz_target;
use skia_rs_paint::Paint;

/// Serialized paints larger than this are skipped.
const MAX_INPUT_LEN: usize = 16 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_LEN {
        return;
    }

    // Deserializing arbitrary bytes must never panic (out-of-bounds reads,
    // length overflows, unbounded recursion in nested shaders/filters).
    let Some(paint) = Paint::deserialize(data) else {
        return;
    };

    // Anything `deserialize` accepted is a valid paint, so the documented
    // accessors must uphold their invariants...
    assert!(paint.stroke_width() >= 0.0);
    assert!(paint.stroke_miter() >= 0.0);

    // ...and `serialize` must produce bytes that `deserialize` accepts back.
    let bytes = paint.serialize();
    let reloaded = Paint::deserialize(&bytes);
    assert!(
        reloaded.is_some(),
        "serialize() output was rejected by deserialize()"
    );
});
