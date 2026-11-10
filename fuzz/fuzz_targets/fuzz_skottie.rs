#![no_main]

use libfuzzer_sys::fuzz_target;
use skia_rs_skottie::Animation;

/// Lottie documents larger than this are skipped.
const MAX_INPUT_LEN: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_LEN {
        return;
    }

    // Loading arbitrary bytes as Lottie JSON must never panic.
    let Ok(mut animation) = Animation::from_bytes(data) else {
        return;
    };

    // Timeline queries and seeking on whatever was loaded (including NaN or
    // inverted in/out points, zero frame rates and empty layer lists) must
    // not panic.
    let _ = animation.duration();
    let _ = animation.total_frames();
    let _ = animation.bounds();
    let _ = animation.layers().len();

    for t in [0.0, 0.5, 1.0, -1.0, 2.0, f32::NAN, f32::INFINITY] {
        animation.seek(t);
        let _ = animation.current_frame();
    }
    animation.seek_frame(0.0);
    animation.seek_time(1.0);
    animation.advance(1.0 / 60.0);
    animation.advance_with_loop(1.0e6, true);
});
