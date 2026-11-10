#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use skia_rs_paint::{RuntimeEffect, Shader, ShaderTarget, UniformData};

/// SkSL sources larger than this are skipped.
const MAX_INPUT_LEN: usize = 4 * 1024;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_LEN {
        return;
    }
    let Ok(source) = std::str::from_utf8(data) else {
        return;
    };

    // Compiling arbitrary source for any effect kind must never panic.
    let _ = RuntimeEffect::make_for_color_filter(source);
    let _ = RuntimeEffect::make_for_blender(source);
    let Ok(effect) = RuntimeEffect::make_for_shader(source) else {
        return;
    };

    // A program that compiled must be introspectable and translatable
    // without panicking (translation itself may legitimately fail).
    let _ = effect.uniforms().len();
    let _ = effect.children().len();
    let _ = effect.compile_to(ShaderTarget::Wgsl);

    // Bounded sample: run the interpreter at a handful of points with
    // zeroed uniforms. Effects that declare children are skipped (there is
    // nothing meaningful to bind). A program that loops forever shows up as
    // a libFuzzer timeout, which is a finding: the interpreter is expected
    // to bound execution.
    if !effect.children().is_empty() {
        return;
    }
    let effect = Arc::new(effect);
    let uniforms = UniformData::from_effect(&effect);
    if let Ok(shader) = effect.make_shader(&uniforms, &[]) {
        for (x, y) in [(0.0, 0.0), (0.5, 0.5), (-1.0, 3.0), (64.0, 64.0)] {
            let _ = shader.sample(x, y);
        }
    }
});
