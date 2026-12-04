//! Evaluation order of side effects in `SkSL` expressions, on every target.
//!
//! The interpreter fixes the order: operands and arguments left to right;
//! a variable that is indexed is read after its index; an assignment
//! evaluates its value, then its target's indices; a compound assignment
//! and `++`/`--` locate the target, read it, then evaluate the value;
//! `out`/`inout` arguments are located (and `inout` ones read) in argument
//! order and copied back after the call.
//!
//! WGSL must mean the same: with the `spirv` feature (which brings in
//! naga) the generated WGSL is parsed and run by a small evaluator of
//! naga's IR below, and compared with the interpreter on a generated corpus
//! that combines every kind of side effect with every kind of operand.
//! GLSL and MSL print expressions as they are, so they must refuse the
//! programs whose result would depend on the order.

use skia_rs_paint::{RuntimeEffect, Shader as _, ShaderTarget, UniformData};
use std::sync::Arc;

/// Helper functions every corpus program declares.
const PRELUDE: &str = "
float bump(inout float a) { a += 1.0; return a * 2.0; }
int idx(inout int k) { k += 1; return k; }
float two(float a, float b) { return a * 10.0 + b; }
float mid(float a, inout float b, float c) { b += 100.0; return a + b * 0.5 + c * 0.25; }
float bump2(inout float a, float b) { a += b; return a; }
void put(out float a, float b) { a = b * 3.0; }
";

/// Float-valued operands with side effects (indices kept in range).
const EFFECTS: &[&str] = &[
    "x++",
    "++x",
    "x--",
    "--x",
    "(x = 4.0)",
    "(x += 2.0)",
    "(x *= 3.0)",
    "(x -= 0.5)",
    "(x /= 2.0)",
    "float(i++)",
    "float(++i)",
    "float(i--)",
    "float(--i)",
    "float(i = 3)",
    "float(i += 2)",
    "float(i *= 2)",
    "v[i++ & 3]",
    "v[++i & 3]",
    "v[--i & 3]",
    "(v[i & 3] = 7.0)",
    "(v[i++ & 3] = 7.0)",
    "(v[i & 3] += x)",
    "(v[i-- & 3] *= x)",
    "(v.y = 5.0)",
    "(v.x += 2.0)",
    "v.z++",
    "--v.w",
    "++v[i & 3]",
    "v[i & 3]--",
    "v[i++ & 3]++",
    "(v.xy = vec2(8.0, 9.0)).x",
    "(v.yx += vec2(1.0, 2.0)).y",
    "(v.zw *= 2.0).y",
    "bump(x)",
    "bump(v[i & 3])",
    "bump(v[i++ & 3])",
    "bump(v.y)",
    "float(idx(i))",
    "v[idx(i) & 3]",
    "(v[idx(i) & 3] = x)",
    "(x = float(i++))",
    "(x += v[i++ & 3])",
    "(i < 2 ? x++ : float(i--))",
    "two(x++, x)",
    "mid(x, x, float(i++))",
];

/// Float-valued operands without side effects.
const READS: &[&str] = &[
    "x",
    "float(i)",
    "v[i & 3]",
    "v.y",
    "v.wz.x",
    "v[1]",
    "(x * x)",
    "two(x, v.x)",
    "2.5",
];

/// Expression contexts with two operand slots, `A` and `B` (both float),
/// evaluated in that order; each yields a `vec2`.
const CONTEXTS: &[&str] = &[
    "vec2(A + B)",
    "vec2(A * B)",
    "vec2(float(A < B))",
    "vec2(A, B)",
    "vec3(A, B, 1.0).xy",
    "vec2(max(A, B))",
    "vec2(mix(A, B, 0.25))",
    "vec2(two(A, B))",
    "vec2(mid(A, x, B))",
    "vec2(mid(A, v[i & 3], B))",
    "vec2(A + two(B, 1.0))",
    "vec2(A + B, x)",
    "vec2((x = A) + B)",
    "vec2((x += A) + B)",
    "vec2((v[i & 3] = A), B)",
    "vec2((v[int(B) & 3] = A))",
    "vec2((v[int(B) & 3] += A))",
    "vec2((v[int(A) & 3] *= B))",
    "vec2(v[int(A) & 3]++, B)",
    "vec2(v[int(A) & 3] + B)",
    "vec2(B + v[int(A) & 3])",
    "vec2(bump2(v[int(A) & 3], B))",
    "vec2(bump2(x, A + B))",
    "vec2(-A, B)",
    "(v.zw = vec2(A, B))",
    "(v.yx += vec2(A, B))",
    "vec2(A > 2.0 ? B : 0.0)",
    "vec2(float(A > 2.0 && B > 3.0))",
    "vec2(float(A > 2.0 || B > 3.0))",
    "vec2(vec2(A, 1.0)[int(B) & 1])",
    "vec2(dot(vec2(A, B), vec2(1.0, 10.0)))",
    "vec2(clamp(A, B, 100.0))",
    "vec2(two(A, bump(x) + B))",
];

/// Statement contexts (evaluated for their effect only).
const STATEMENTS: &[&str] = &[
    "x = A + B",
    "x += A * B",
    "v[int(B) & 3] = A",
    "v[int(A) & 3] += B",
    "v.zw = vec2(A, B)",
    "v.yx -= vec2(A, B)",
    "r = vec2(A, B)",
    "put(v[int(A) & 3], B)",
    "r.x = mid(A, v.y, B)",
    // An `out`/`inout` argument writing the assignment's own target.
    "x = bump2(x, A + B)",
    "x = bump(x) * A + B",
    "v.x = mid(A, v.y, B)",
    "v.y = mid(A, v.y, B)",
    "v[int(A) & 3] = bump(v.w) + B",
    "v.zw = vec2(bump2(v.z, A), B)",
];

/// A corpus program: `body` runs with `x`, `i`, `v` and `r` in scope;
/// `main` returns `(r, x, i)` at `c.x < 0.5` and `v` otherwise.
fn program(body: &str) -> String {
    format!(
        "{PRELUDE}
vec4 main(vec2 c) {{
    float x = 1.5; int i = 1; vec4 v = vec4(1.0, 2.0, 3.0, 4.0); vec2 r = vec2(0.0);
    {body};
    if (c.x < 0.5) {{ return vec4(r, x, float(i)); }}
    return v;
}}"
    )
}

/// The interpreter's results at both probe points.
fn interpret(effect: &Arc<RuntimeEffect>) -> [[f32; 4]; 2] {
    let shader = effect
        .make_shader(&UniformData::from_effect(effect), &[])
        .unwrap();
    [0.0, 1.0].map(|x| {
        let c = shader.sample(x, 0.0);
        [c.r, c.g, c.b, c.a]
    })
}

fn close(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter()
        .zip(&b)
        .all(|(a, b)| (a - b).abs() <= 1e-4 * a.abs().max(1.0))
}

/// What the corpus run saw.
#[derive(Default)]
struct Tally {
    programs: usize,
    c_like_refused: usize,
    failures: Vec<String>,
    /// The MSL of the programs MSL accepted, for [`msl::check_syntax`].
    msl: Vec<String>,
}

/// Check one program: the interpreter agrees with the WGSL (run through
/// naga's IR), and GLSL and MSL either refuse it or are accepted together.
fn check(src: &str, tally: &mut Tally) {
    tally.programs += 1;
    let effect =
        Arc::new(RuntimeEffect::make_for_shader(src).unwrap_or_else(|e| panic!("{src}\n{e}")));
    let expected = interpret(&effect);
    let wgsl = match effect.compile_to(ShaderTarget::Wgsl) {
        Ok(wgsl) => wgsl,
        Err(e) => {
            tally.failures.push(format!("{src}\nWGSL refused: {e}"));
            return;
        }
    };
    #[cfg(feature = "spirv")]
    {
        if let Err(e) = effect.compile_to_spirv() {
            tally.failures.push(format!("{src}\n{wgsl}\nSPIR-V: {e}"));
            return;
        }
        let got = [0.0, 1.0].map(|x| naga_eval::run_main(&wgsl, [x, 0.0]));
        if !close(got[0], expected[0]) || !close(got[1], expected[1]) {
            tally.failures.push(format!(
                "{src}\n{wgsl}\ninterpreter {expected:?}\nWGSL        {got:?}"
            ));
        }
    }
    #[cfg(not(feature = "spirv"))]
    let _ = (wgsl, close, expected);
    let glsl = effect.compile_to(ShaderTarget::GlslEs300);
    let msl = effect.compile_to(ShaderTarget::Msl);
    match (&glsl, &msl) {
        (Ok(_), Ok(msl)) => tally.msl.push(msl.clone()),
        (Err(g), Err(m))
            if g.to_string().contains("split the expression")
                && m.to_string().contains("split the expression") =>
        {
            tally.c_like_refused += 1;
        }
        _ => tally
            .failures
            .push(format!("{src}\nGLSL {glsl:?}\nMSL {msl:?}")),
    }
}

fn finish(tally: &Tally) {
    msl::check_syntax(&tally.msl);
    assert!(
        tally.failures.is_empty(),
        "{} of {} programs disagree; the first ones:\n\n{}",
        tally.failures.len(),
        tally.programs,
        tally
            .failures
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}

/// Every effect in every slot of every context, next to every operand.
#[test]
fn test_side_effects_are_ordered_alike_on_every_target() {
    let operands: Vec<&str> = EFFECTS.iter().chain(READS).copied().collect();
    let mut tally = Tally::default();
    for (k, context) in CONTEXTS.iter().chain(STATEMENTS).enumerate() {
        let statement = k >= CONTEXTS.len();
        for (a_i, a) in operands.iter().enumerate() {
            for (b_i, b) in operands.iter().enumerate() {
                // Two operands without effects show nothing; of the rest,
                // the binary sum gets every pair and the other contexts a
                // spread of them (every operand in each slot).
                let pure = a_i >= EFFECTS.len() && b_i >= EFFECTS.len();
                if pure || (k > 0 && (a_i + 3 * b_i + k) % 7 != 0) {
                    continue;
                }
                let filled = context
                    .replace('A', &format!("({a})"))
                    .replace('B', &format!("({b})"));
                let body = if statement {
                    filled
                } else {
                    format!("r = {filled}")
                };
                check(&program(&body), &mut tally);
            }
        }
    }
    finish(&tally);
    // GLSL and MSL accept the programs whose operands do not interfere.
    assert!(
        tally.c_like_refused < tally.programs,
        "{}",
        tally.c_like_refused
    );
}

/// The reviewer's programs, with the values the interpreter defines.
#[test]
fn test_reported_order_dependent_programs() {
    for (body, expected) in [
        // The value, then the target's index.
        (
            "int i = 0; vec2 v = vec2(0); v[i] = float(++i); return vec4(v, float(i), 1);",
            [0.0, 1.0, 1.0, 1.0],
        ),
        (
            "int i = 0; vec2 v = vec2(0); v[i++] = float(i); return vec4(v, float(i), 1);",
            [0.0, 0.0, 1.0, 1.0],
        ),
        // Left operand before right.
        (
            "float x = 1.0; float y = x + (x = 2.0); return vec4(y, x, 0, 1);",
            [3.0, 2.0, 0.0, 1.0],
        ),
        // A compound assignment reads its target before the value.
        (
            "float x = 1.0; x += (x = 5.0); return vec4(x, 0, 0, 1);",
            [6.0, 0.0, 0.0, 1.0],
        ),
        (
            "float x = 1.0; vec2 p = vec2(x, x++); return vec4(p, x, 1);",
            [1.0, 1.0, 2.0, 1.0],
        ),
        (
            "float x = 1.0; float y = x + g(x); return vec4(y, x, 0, 1);",
            [3.0, 2.0, 0.0, 1.0],
        ),
        // Two assignments in one expression each give their own value.
        (
            "float x = 1.0; float y = (x = 2.0) + (x = 3.0); return vec4(y, x, 0, 1);",
            [5.0, 3.0, 0.0, 1.0],
        ),
        (
            "int i = 0; int j = ++i + ++i; return vec4(float(j), float(i), 0, 1);",
            [3.0, 2.0, 0.0, 1.0],
        ),
        // An indexed variable is read after its index.
        (
            "vec2 v = vec2(1, 2); float y = v[int(v.x = 0.0)]; return vec4(y, v, 1);",
            [0.0, 0.0, 2.0, 1.0],
        ),
    ] {
        let src = format!(
            "float g(inout float a) {{ a += 1.0; return a; }} vec4 main(vec2 c) {{ {body} }}"
        );
        let effect = Arc::new(RuntimeEffect::make_for_shader(&src).unwrap());
        assert_eq!(interpret(&effect)[0], expected, "{src}");
        let mut tally = Tally::default();
        check(&src, &mut tally);
        finish(&tally);
        // Each of these depends on the order: GLSL and MSL refuse it.
        assert_eq!(tally.c_like_refused, 1, "{src}");
    }
}

/// GLSL and MSL keep accepting expressions with effects whose order does
/// not matter, and refuse the ones where it does.
#[test]
fn test_c_like_targets_refuse_only_order_dependent_expressions() {
    let accepted = [
        "x = x + 1.0;",
        "x += x;",
        "v[i] = v[i] + 1.0;",
        "v[i++] = x;",
        "float y = x++ + float(i);",
        "x = float(i++);",
        "float y = (x > 1.0) && (x++ > 2.0) ? 1.0 : 0.0;",
        "float y = x > 1.0 ? x++ : x--;",
        "float y = g(x) + float(i);",
        "for (int k = 0; k < 2; k++) { x += float(k); }",
        "x = v.x; v.x = x;",
        "float y = h(x, v.x);",
        "float y = h(v.x, v.y);",
        "float y = h(v[0], v.y);",
        "float y = h(v.yx.x, v.x);",
        // An `out`/`inout` argument may write the assignment's target:
        // copy-back (GLSL) and the reference write (MSL) both come before
        // the store.
        "x = g(x);",
        "x = g(x) * 2.0;",
        "v.x = g(v.x);",
        "v.x = g(v.y);",
        "v = vec2(g(v.x), 1.0);",
        "v.x = m(c, v.y);",
        "x = (v.x = g(x));",
        "v[i] = g(v[i]);",
    ];
    let refused = [
        "x = x++;",
        "float y = x + x++;",
        "float y = x + (x = 2.0);",
        "x += (x = 5.0);",
        "v[i] = float(++i);",
        "v[i++] = float(i);",
        "vec2 p = vec2(x, x++);",
        "float y = x + g(x);",
        "float y = g(x) + g(x);",
        "float y = h(x, x);",
        "float y = h(v.x, v.x);",
        "float y = h(v[i], v.y);",
        "float y = h(v.yx.y, v.x);",
        "float y = h(v[1], v.yx.x);",
        "float y = v[int(v.x = 1.0)];",
        "int j = i++ + i++;",
        "float y = (x > 1.0 ? x++ : 0.0) + x;",
        // The target's index against a write by the value.
        "v[i] = float(k(i));",
        "v[int(v.x)] = g(v.y);",
        // A write that is not through an argument, and a compound
        // assignment's read of its target.
        "x = (x = 2.0) + 1.0;",
        "x = g(x) + x;",
        "x += g(x);",
        "v.x += g(v.x);",
    ];
    let mut msl_sources = Vec::new();
    for (statement, ok) in accepted
        .iter()
        .map(|s| (s, true))
        .chain(refused.iter().map(|s| (s, false)))
    {
        let src = format!(
            "float g(inout float a) {{ a += 1.0; return a; }}
             float h(inout float a, inout float b) {{ a += 1.0; b += 2.0; return a; }}
             int k(inout int a) {{ a += 1; return a; }}
             float m(vec2 p, out float id) {{ id = 3.0; return p.x + 1.0; }}
             vec4 main(vec2 c) {{ float x = 1.0; int i = 0; vec2 v = vec2(0);
             {statement} return vec4(x, float(i), v); }}"
        );
        let effect = RuntimeEffect::make_for_shader(&src).unwrap_or_else(|e| panic!("{src}: {e}"));
        for target in [ShaderTarget::GlslEs300, ShaderTarget::Msl] {
            let result = effect.compile_to(target);
            match (ok, &result) {
                (true, Ok(source)) => {
                    if target == ShaderTarget::Msl {
                        msl_sources.push(source.clone());
                    }
                }
                (false, Err(e)) if e.to_string().contains("split the expression") => {}
                _ => panic!("{statement} on {target:?}: {result:?}"),
            }
        }
        // WGSL takes every one of them.
        effect.compile_to(ShaderTarget::Wgsl).unwrap();
    }
    msl::check_syntax(&msl_sources);
}

/// Ordinary shaders whose `out`/`inout` argument writes (part of) the
/// variable the call's result is assigned to, like a raymarcher's
/// `d.x = map(p, d.y)`, compile on every target and mean what the
/// interpreter computes: the argument is written back, then the result
/// stored.
#[test]
fn test_out_argument_into_assignment_target_compiles_everywhere() {
    let src = "
        float map(vec2 p, out float id) { id = 2.0; return length(p) - 1.0; }
        float grow(inout float a) { a += 1.0; return a * 3.0; }
        vec4 main(vec2 c) {
            vec2 d = vec2(0.0);
            d.x = map(vec2(3.0, 4.0), d.y);
            float t = 1.0;
            t = grow(t);
            return vec4(d, t, 1.0);
        }";
    let effect = Arc::new(RuntimeEffect::make_for_shader(src).unwrap());
    assert_eq!(interpret(&effect)[0], [4.0, 2.0, 6.0, 1.0]);
    for target in [
        ShaderTarget::GlslEs300,
        ShaderTarget::Msl,
        ShaderTarget::Wgsl,
    ] {
        effect
            .compile_to(target)
            .unwrap_or_else(|e| panic!("{target:?}: {e}"));
    }
    let mut tally = Tally::default();
    check(src, &mut tally);
    // Vector components, a matrix element and a dynamic index as `out` and
    // `inout` arguments (a C++ reference cannot bind to any of them).
    check(
        "void setit(out vec2 o, inout float k) { o = vec2(1, 2); k += 1.0; }
         float add(inout float a, float b) { a += b; return a; }
         vec4 main(vec2 c) {
             vec4 v = vec4(0); setit(v.zw, v.x);
             mat2 m = mat2(1.0); int i = int(c.x) & 1;
             float y = add(m[0][1], 2.0) + add(v[i], 1.0);
             setit(m[1], m[0].x);
             return v + vec4(y, m[0][1], m[1]);
         }",
        &mut tally,
    );
    finish(&tally);
    assert_eq!(tally.c_like_refused, 0);
}

/// User names the host never sees (locals, parameters, functions, constants)
/// cannot collide with anything the generated MSL names: Metal's library
/// functions (which the generator calls under names `SkSL` does not have,
/// like `fabs`, `rsqrt`, `atan2`, `all` and `discard_fragment`), C++ and
/// Metal keywords, or the generator's own `uniforms`.
#[test]
fn test_user_names_never_collide_with_msl_names() {
    let programs = [
        // A local hiding a function the generator calls.
        "vec4 main(vec2 c) { float all = 1; return (c == c) ? vec4(all) : vec4(0); }",
        "vec4 main(vec2 c) { float any = 1; return (c != c) ? vec4(any) : vec4(0); }",
        "vec4 main(vec2 c) { float fabs = 1; return vec4(length(c.x) + fabs); }",
        "vec4 main(vec2 c) { float fabs = 1; return vec4(distance(c.x, c.y) + fabs); }",
        "vec4 main(vec2 c) { float sign = 1; return vec4(normalize(c.x) + sign); }",
        "vec4 main(vec2 c) { float rsqrt = 1; return vec4(inversesqrt(c.x) + rsqrt); }",
        "vec4 main(vec2 c) { float atan2 = 1; return vec4(atan(c.y, c.x) + atan2); }",
        "vec4 main(vec2 c) { float discard_fragment = 1; \
         if (c.x > discard_fragment) { discard; } return vec4(0); }",
        // A parameter.
        "float f(float fabs) { return length(fabs) * fabs; } \
         vec4 main(vec2 c) { return vec4(f(c.x)); }",
        // Module-scope names: ambiguous with `metal::` under `using
        // namespace metal`.
        "const float fabs = 2; vec4 main(vec2 c) { return vec4(fabs); }",
        "const float sin = 2; vec4 main(vec2 c) { return vec4(sin); }",
        "const float saturate = 2; vec4 main(vec2 c) { return vec4(saturate); }",
        "const float vec = 1; vec4 main(vec2 c) { return vec4(vec); }",
        "float saturate(float x) { return x; } vec4 main(vec2 c) { return vec4(saturate(c.x)); }",
        "float fabs(float x) { return x; } vec4 main(vec2 c) { return vec4(fabs(c.x)); }",
        "float matrix(float x) { return x; } vec4 main(vec2 c) { return vec4(matrix(c.x)); }",
        // Keywords, address spaces, type names and the generator's names.
        "uniform float u; vec4 main(vec2 c) { float uniforms = u; float Uniforms = 2; \
         float device = c.x; float thread = 1; float and = 3; float int2 = 4; \
         float constant = 5; float metal = 6; float main = 7; \
         return vec4(uniforms + Uniforms + device + thread, and + int2, constant + metal, main); }",
        // Through an `out`-argument helper.
        "uniform float u; void put(out float matrix) { matrix = u; } \
         vec4 main(vec2 c) { vec2 vec = c; put(vec.y); return vec4(vec, 0, 1); }",
    ];
    let mut sources = Vec::new();
    for src in programs {
        let effect = RuntimeEffect::make_for_shader(src).unwrap_or_else(|e| panic!("{src}: {e}"));
        let source = effect
            .compile_to(ShaderTarget::Msl)
            .unwrap_or_else(|e| panic!("{src}: {e}"));
        sources.push(source);
    }
    msl::check_syntax(&sources);
}

/// Every function of an effect with uniforms takes them by a `constant`
/// reference, which is how a Metal entry point receives a buffer.
#[test]
fn test_msl_uniforms_bind_from_a_constant_buffer() {
    let src = "uniform float scale;
        float twice(float a) { return a * scale * 2.0; }
        vec4 main(vec2 c) { return vec4(twice(c.x)); }";
    let effect = RuntimeEffect::make_for_shader(src).unwrap();
    let source = effect.compile_to(ShaderTarget::Msl).unwrap();
    msl::check_syntax(&[format!(
        "{source}\nfloat4 sk_entry(constant Uniforms& u) {{ return sk_main(u, float2(0.0)); }}\n"
    )]);
}

/// A syntax check of generated MSL with the host's `clang++`, against a
/// small stand-in for `<metal_stdlib>`: Metal vectors are clang's
/// `ext_vector_type`s, as in Apple's compiler, so a reference that cannot
/// bind to a vector component fails here as it does there, and `constant`
/// is a separate address space, so the uniform struct must be passed by a
/// `constant` reference.
mod msl {
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicUsize, Ordering};

    const STDLIB: &str = r"
#define thread
#define device __attribute__((address_space(1)))
#define constant __attribute__((address_space(2)))
#define threadgroup __attribute__((address_space(3)))
typedef unsigned int uint;
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float3 __attribute__((ext_vector_type(3)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef int int2 __attribute__((ext_vector_type(2)));
typedef int int3 __attribute__((ext_vector_type(3)));
typedef int int4 __attribute__((ext_vector_type(4)));
template <int C, int R> struct sk_matrix {
    typedef float column __attribute__((ext_vector_type(R)));
    column& operator[](int);
};
typedef sk_matrix<2, 2> float2x2;
typedef sk_matrix<3, 3> float3x3;
typedef sk_matrix<4, 4> float4x4;
template <typename T, typename... A> T sk_construct(A...);
#define float2(...) sk_construct<float2>(__VA_ARGS__)
#define float3(...) sk_construct<float3>(__VA_ARGS__)
#define float4(...) sk_construct<float4>(__VA_ARGS__)
#define int2(...) sk_construct<int2>(__VA_ARGS__)
#define int3(...) sk_construct<int3>(__VA_ARGS__)
#define int4(...) sk_construct<int4>(__VA_ARGS__)
#define float2x2(...) sk_construct<float2x2>(__VA_ARGS__)
#define float3x3(...) sk_construct<float3x3>(__VA_ARGS__)
#define float4x4(...) sk_construct<float4x4>(__VA_ARGS__)
template <int C, int R> sk_matrix<C, R> operator+(sk_matrix<C, R>, sk_matrix<C, R>);
template <int C, int R, typename T> T operator*(sk_matrix<C, R>, T);
namespace metal {
#define SK_SAME(name) template <typename T, typename... A> T name(T, A...);
SK_SAME(abs) SK_SAME(fabs) SK_SAME(sign) SK_SAME(floor) SK_SAME(ceil) SK_SAME(fract)
SK_SAME(sqrt) SK_SAME(rsqrt) SK_SAME(exp) SK_SAME(exp2) SK_SAME(log) SK_SAME(log2)
SK_SAME(sin) SK_SAME(cos) SK_SAME(tan) SK_SAME(asin) SK_SAME(acos) SK_SAME(atan)
SK_SAME(atan2) SK_SAME(pow) SK_SAME(min) SK_SAME(max) SK_SAME(clamp) SK_SAME(mix)
SK_SAME(step) SK_SAME(smoothstep) SK_SAME(normalize) SK_SAME(saturate)
SK_SAME(reflect) SK_SAME(refract)
template <typename T> float length(T);
template <typename T> float distance(T, T);
template <typename T> float dot(T, T);
template <typename T> bool all(T);
template <typename T> bool any(T);
void discard_fragment();
}
using namespace metal;
";

    /// Check each source as a translation unit of its own, at global
    /// scope as a Metal compiler sees it (a namespace would hide the rules
    /// C++ has for `main`), or say why not. A few `clang++` runs check
    /// them all.
    pub fn check_syntax(sources: &[String]) {
        static RUN: AtomicUsize = AtomicUsize::new(0);
        if sources.is_empty() {
            return;
        }
        if Command::new("clang++").arg("--version").output().is_err() {
            eprintln!("clang++ not found: the generated MSL is not compiled");
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "skia-rs-msl-{}-{}",
            std::process::id(),
            RUN.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut files = Vec::new();
        for (n, source) in sources.iter().enumerate() {
            let mut text = String::from(STDLIB);
            for line in source.lines() {
                if !line.starts_with("#include") && !line.starts_with("using namespace") {
                    text.push_str(line);
                    text.push('\n');
                }
            }
            let file = dir.join(format!("program{n}.cpp"));
            std::fs::write(&file, text).unwrap();
            files.push(file);
        }
        // `clang++` runs side by side, each over a share of the files, at
        // most `PARALLEL` at a time.
        let mut running = std::collections::VecDeque::new();
        let mut outputs = Vec::new();
        for chunk in batches(&files) {
            if running.len() == PARALLEL {
                let child: std::process::Child = running.pop_front().unwrap();
                outputs.push(child.wait_with_output());
            }
            match Command::new("clang++")
                .args(CLANG_ARGS)
                .args(chunk)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(child) => running.push_back(child),
                Err(e) => {
                    eprintln!("clang++ could not be run ({e}): the generated MSL is not compiled");
                    for child in running {
                        let _ = child.wait_with_output();
                    }
                    let _ = std::fs::remove_dir_all(&dir);
                    return;
                }
            }
        }
        outputs.extend(
            running
                .into_iter()
                .map(std::process::Child::wait_with_output),
        );
        let _ = std::fs::remove_dir_all(&dir);
        for output in outputs {
            let output = output.expect("wait for clang++");
            if output.status.success() {
                continue;
            }
            let stderr = String::from_utf8_lossy(&output.stderr);
            // Show the program the first error is in.
            let source = stderr
                .split("program")
                .skip(1)
                .find_map(|rest| rest.split_once(".cpp")?.0.parse::<usize>().ok())
                .and_then(|n| sources.get(n))
                .map_or("", String::as_str);
            panic!("the generated MSL does not compile:\n{stderr}\n\n{source}");
        }
    }

    const CLANG_ARGS: [&str; 3] = ["-std=c++17", "-fsyntax-only", "-ferror-limit=5"];

    /// How many `clang++` runs go at once.
    const PARALLEL: usize = 6;

    /// The most bytes of file names one run is given: well under Windows'
    /// command-line limit of 32,767 characters.
    const MAX_ARGS_LEN: usize = 24_000;

    /// The files split into the `clang++` runs that check them: at least
    /// `PARALLEL` runs (so they can go side by side), each with a command
    /// line that fits on every host.
    fn batches(files: &[PathBuf]) -> Vec<&[PathBuf]> {
        let share = files.len().div_ceil(PARALLEL).max(1);
        let mut runs = Vec::new();
        let mut rest = files;
        while !rest.is_empty() {
            let mut len = 0;
            let mut n = 0;
            while n < rest.len() && n < share {
                // The name, a separator and room for quotes.
                let arg = rest[n].as_os_str().len() + 3;
                if n > 0 && len + arg > MAX_ARGS_LEN {
                    break;
                }
                len += arg;
                n += 1;
            }
            let (run, tail) = rest.split_at(n);
            runs.push(run);
            rest = tail;
        }
        runs
    }

    /// Every run's command line fits Windows' limit of 32,767 characters
    /// (`CreateProcess` fails with os error 206 otherwise), with the
    /// corpus's ~22,000 programs under a long temporary directory.
    #[test]
    fn batches_fit_on_a_windows_command_line() {
        let dir = PathBuf::from(r"C:\Users\runneradmin\AppData\Local\Temp\skia-rs-msl-123456-0");
        let files: Vec<PathBuf> = (0..22_000)
            .map(|n| dir.join(format!("program{n}.cpp")))
            .collect();
        let runs = batches(&files);
        assert_eq!(runs.concat(), files);
        for run in runs {
            let line: usize = r"C:\Program Files\LLVM\bin\clang++.exe".len()
                + 2
                + CLANG_ARGS.iter().map(|a| a.len() + 1).sum::<usize>()
                + run.iter().map(|f| f.as_os_str().len() + 3).sum::<usize>();
            assert!(line < 32_767, "{} files: {line} characters", run.len());
        }
        // A handful of programs still spread over several runs.
        let few = &files[..12];
        assert!(batches(few).len() > 1);
        assert_eq!(batches(few).concat(), few);
    }
}

/// A small evaluator of naga's IR: enough of it to run the WGSL that the
/// corpus programs lower to (scalars, vectors, local variables, pointers,
/// calls, branches and loops).
#[cfg(feature = "spirv")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    reason = "a model of WGSL's conversions and comparisons, which are these casts"
)]
mod naga_eval {
    use naga::{
        BinaryOperator, Block, Expression, Function, Handle, Literal, MathFunction, Module,
        RelationalFunction, ScalarKind, Statement, TypeInner, UnaryOperator,
    };

    #[derive(Clone, Debug, PartialEq)]
    enum V {
        F(f32),
        I(i32),
        U(u32),
        B(bool),
        /// A vector, matrix (of columns), array or struct.
        C(Vec<Self>),
        P(Ptr),
    }

    #[derive(Clone, Debug, PartialEq)]
    struct Ptr {
        frame: usize,
        var: usize,
        path: Vec<usize>,
    }

    enum Flow {
        Next,
        Break,
        Continue,
        Return(Option<V>),
    }

    struct Machine<'m> {
        module: &'m Module,
        memory: Vec<Vec<V>>,
        steps: usize,
    }

    struct Frame<'m> {
        func: &'m Function,
        args: Vec<V>,
        cache: Vec<Option<V>>,
        index: usize,
    }

    /// Run the WGSL function `main` at `coord`.
    pub fn run_main(wgsl: &str, coord: [f32; 2]) -> [f32; 4] {
        let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| panic!("{wgsl}\n{e}"));
        let (_, main) = module
            .functions
            .iter()
            .find(|(_, f)| f.name.as_deref() == Some("main"))
            .expect("main");
        let mut machine = Machine {
            module: &module,
            memory: Vec::new(),
            steps: 0,
        };
        let arg = V::C(vec![V::F(coord[0]), V::F(coord[1])]);
        match machine.call(main, vec![arg]) {
            Some(V::C(parts)) => {
                let mut out = [0.0; 4];
                for (slot, part) in out.iter_mut().zip(parts) {
                    *slot = match part {
                        V::F(f) => f,
                        other => panic!("{other:?}"),
                    };
                }
                out
            }
            other => panic!("main returned {other:?}"),
        }
    }

    fn scalars(v: &V) -> Vec<V> {
        match v {
            V::C(parts) => parts.iter().flat_map(scalars).collect(),
            other => vec![other.clone()],
        }
    }

    fn as_bool(v: &V) -> bool {
        match v {
            V::B(b) => *b,
            other => panic!("not a bool: {other:?}"),
        }
    }

    fn as_index(v: &V) -> usize {
        match v {
            V::I(i) => usize::try_from(*i).expect("negative index"),
            V::U(u) => *u as usize,
            other => panic!("not an index: {other:?}"),
        }
    }

    impl<'m> Machine<'m> {
        fn zero(&self, ty: Handle<naga::Type>) -> V {
            let scalar = |kind: ScalarKind| match kind {
                ScalarKind::Float | ScalarKind::AbstractFloat => V::F(0.0),
                ScalarKind::Sint | ScalarKind::AbstractInt => V::I(0),
                ScalarKind::Uint => V::U(0),
                ScalarKind::Bool => V::B(false),
            };
            match &self.module.types[ty].inner {
                TypeInner::Scalar(s) => scalar(s.kind),
                TypeInner::Vector { size, scalar: s } => V::C(vec![scalar(s.kind); *size as usize]),
                TypeInner::Matrix { columns, rows, .. } => {
                    V::C(vec![
                        V::C(vec![V::F(0.0); *rows as usize]);
                        *columns as usize
                    ])
                }
                TypeInner::Array {
                    base,
                    size: naga::ArraySize::Constant(n),
                    ..
                } => V::C(vec![self.zero(*base); n.get() as usize]),
                TypeInner::Struct { members, .. } => {
                    V::C(members.iter().map(|m| self.zero(m.ty)).collect())
                }
                other => panic!("no zero value for {other:?}"),
            }
        }

        fn is_vector_type(&self, ty: Handle<naga::Type>) -> bool {
            matches!(self.module.types[ty].inner, TypeInner::Vector { .. })
        }

        fn read(&self, ptr: &Ptr) -> V {
            let mut v = &self.memory[ptr.frame][ptr.var];
            for &i in &ptr.path {
                v = match v {
                    V::C(parts) => &parts[i],
                    other => panic!("indexing {other:?}"),
                };
            }
            v.clone()
        }

        fn write(&mut self, ptr: &Ptr, value: V) {
            let mut v = &mut self.memory[ptr.frame][ptr.var];
            for &i in &ptr.path {
                v = match v {
                    V::C(parts) => &mut parts[i],
                    other => panic!("indexing {other:?}"),
                };
            }
            *v = value;
        }

        fn call(&mut self, func: &'m Function, args: Vec<V>) -> Option<V> {
            let index = self.memory.len();
            let mut frame = Frame {
                func,
                args,
                cache: vec![None; func.expressions.len()],
                index,
            };
            let mut locals = Vec::new();
            for (_, local) in func.local_variables.iter() {
                locals.push(match local.init {
                    Some(init) => self.eval(&mut frame, init),
                    None => self.zero(local.ty),
                });
            }
            self.memory.push(locals);
            let flow = self.block(&mut frame, &func.body);
            self.memory.pop();
            match flow {
                Flow::Return(v) => v,
                Flow::Next => None,
                Flow::Break | Flow::Continue => panic!("break outside a loop"),
            }
        }

        fn block(&mut self, frame: &mut Frame<'m>, block: &'m Block) -> Flow {
            for stmt in block {
                self.steps += 1;
                assert!(self.steps < 1_000_000, "runaway program");
                match stmt {
                    Statement::Emit(range) => {
                        for h in range.clone() {
                            let v = self.compute(frame, h);
                            frame.cache[h.index()] = Some(v);
                        }
                    }
                    Statement::Block(b) => match self.block(frame, b) {
                        Flow::Next => {}
                        other => return other,
                    },
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    } => {
                        let taken = if as_bool(&self.eval(frame, *condition)) {
                            accept
                        } else {
                            reject
                        };
                        match self.block(frame, taken) {
                            Flow::Next => {}
                            other => return other,
                        }
                    }
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    } => loop {
                        match self.block(frame, body) {
                            Flow::Break => break,
                            Flow::Return(v) => return Flow::Return(v),
                            Flow::Next | Flow::Continue => {}
                        }
                        match self.block(frame, continuing) {
                            Flow::Next => {}
                            Flow::Return(v) => return Flow::Return(v),
                            _ => panic!("break in continuing"),
                        }
                        if let Some(cond) = break_if
                            && as_bool(&self.eval(frame, *cond))
                        {
                            break;
                        }
                    },
                    Statement::Break => return Flow::Break,
                    Statement::Continue => return Flow::Continue,
                    Statement::Return { value } => {
                        return Flow::Return(value.map(|v| self.eval(frame, v)));
                    }
                    Statement::Store { pointer, value } => {
                        let V::P(ptr) = self.eval(frame, *pointer) else {
                            panic!("store through a non-pointer");
                        };
                        let value = self.eval(frame, *value);
                        self.write(&ptr, value);
                    }
                    Statement::Call {
                        function,
                        arguments,
                        result,
                    } => {
                        let args = arguments.iter().map(|a| self.eval(frame, *a)).collect();
                        let module = self.module;
                        let callee = &module.functions[*function];
                        let value = self.call(callee, args);
                        if let Some(result) = result {
                            frame.cache[result.index()] = value;
                        }
                    }
                    other => panic!("unsupported statement {other:?}"),
                }
            }
            Flow::Next
        }

        /// An expression's value: the one computed where it was emitted,
        /// or (for the expressions that are never emitted) computed now.
        fn eval(&mut self, frame: &mut Frame<'m>, h: Handle<Expression>) -> V {
            if let Some(v) = &frame.cache[h.index()] {
                return v.clone();
            }
            assert!(
                !matches!(
                    frame.func.expressions[h],
                    Expression::Load { .. } | Expression::CallResult(_)
                ),
                "{:?} used before it was evaluated",
                frame.func.expressions[h]
            );
            self.compute(frame, h)
        }

        #[allow(clippy::too_many_lines)]
        fn compute(&mut self, frame: &mut Frame<'m>, h: Handle<Expression>) -> V {
            let func = frame.func;
            match &func.expressions[h] {
                Expression::Literal(l) => match *l {
                    Literal::F32(f) => V::F(f),
                    Literal::AbstractFloat(f) => V::F(f as f32),
                    Literal::I32(i) => V::I(i),
                    Literal::AbstractInt(i) => V::I(i32::try_from(i).unwrap()),
                    Literal::U32(u) => V::U(u),
                    Literal::Bool(b) => V::B(b),
                    other => panic!("literal {other:?}"),
                },
                Expression::ZeroValue(ty) => self.zero(*ty),
                Expression::Compose { ty, components } => {
                    let parts: Vec<V> = components.iter().map(|c| self.eval(frame, *c)).collect();
                    if self.is_vector_type(*ty) {
                        V::C(parts.iter().flat_map(scalars).collect())
                    } else {
                        V::C(parts)
                    }
                }
                Expression::Access { base, index } => {
                    let base = self.eval(frame, *base);
                    let index = as_index(&self.eval(frame, *index));
                    Self::access(base, index)
                }
                Expression::AccessIndex { base, index } => {
                    let base = self.eval(frame, *base);
                    Self::access(base, *index as usize)
                }
                Expression::Splat { size, value } => {
                    V::C(vec![self.eval(frame, *value); *size as usize])
                }
                Expression::Swizzle {
                    size,
                    vector,
                    pattern,
                } => {
                    let V::C(parts) = self.eval(frame, *vector) else {
                        panic!("swizzle of a scalar");
                    };
                    V::C(
                        pattern[..*size as usize]
                            .iter()
                            .map(|c| parts[*c as usize].clone())
                            .collect(),
                    )
                }
                Expression::FunctionArgument(i) => frame.args[*i as usize].clone(),
                Expression::LocalVariable(var) => V::P(Ptr {
                    frame: frame.index,
                    var: var.index(),
                    path: Vec::new(),
                }),
                Expression::Load { pointer } => {
                    let V::P(ptr) = self.eval(frame, *pointer) else {
                        panic!("load through a non-pointer");
                    };
                    self.read(&ptr)
                }
                Expression::Unary { op, expr } => {
                    let v = self.eval(frame, *expr);
                    map1(&v, &|s| match (op, s) {
                        (UnaryOperator::Negate, V::F(f)) => V::F(-f),
                        (UnaryOperator::Negate, V::I(i)) => V::I(i.wrapping_neg()),
                        (UnaryOperator::LogicalNot, V::B(b)) => V::B(!b),
                        (UnaryOperator::BitwiseNot, V::I(i)) => V::I(!i),
                        (op, s) => panic!("{op:?} {s:?}"),
                    })
                }
                Expression::Binary { op, left, right } => {
                    let l = self.eval(frame, *left);
                    let r = self.eval(frame, *right);
                    map2(&l, &r, &|a, b| binary(*op, a, b))
                }
                Expression::Select {
                    condition,
                    accept,
                    reject,
                } => {
                    let c = self.eval(frame, *condition);
                    let a = self.eval(frame, *accept);
                    let r = self.eval(frame, *reject);
                    match c {
                        V::B(true) => a,
                        V::B(false) => r,
                        V::C(cs) => {
                            let (V::C(a), V::C(r)) = (a, r) else {
                                panic!("select of mixed shapes");
                            };
                            V::C(
                                cs.iter()
                                    .zip(a.into_iter().zip(r))
                                    .map(|(c, (a, r))| if as_bool(c) { a } else { r })
                                    .collect(),
                            )
                        }
                        other => panic!("select on {other:?}"),
                    }
                }
                Expression::Relational { fun, argument } => {
                    let parts = scalars(&self.eval(frame, *argument));
                    let bools = parts.iter().map(as_bool);
                    match fun {
                        RelationalFunction::All => V::B(bools.into_iter().all(|b| b)),
                        RelationalFunction::Any => V::B(bools.into_iter().any(|b| b)),
                        other => panic!("{other:?}"),
                    }
                }
                Expression::Math {
                    fun,
                    arg,
                    arg1,
                    arg2,
                    ..
                } => {
                    let a = self.eval(frame, *arg);
                    let b = arg1.map(|h| self.eval(frame, h));
                    let c = arg2.map(|h| self.eval(frame, h));
                    math(*fun, &a, b.as_ref(), c.as_ref())
                }
                Expression::As {
                    expr,
                    kind,
                    convert: Some(_),
                } => {
                    let v = self.eval(frame, *expr);
                    map1(&v, &|s| convert(s, *kind))
                }
                other => panic!("unsupported expression {other:?}"),
            }
        }

        fn access(base: V, index: usize) -> V {
            match base {
                V::P(mut ptr) => {
                    ptr.path.push(index);
                    V::P(ptr)
                }
                V::C(mut parts) => {
                    assert!(index < parts.len(), "index {index} out of range");
                    parts.swap_remove(index)
                }
                other => panic!("indexing {other:?}"),
            }
        }
    }

    fn map1(v: &V, f: &dyn Fn(&V) -> V) -> V {
        match v {
            V::C(parts) => V::C(parts.iter().map(|p| map1(p, f)).collect()),
            s => f(s),
        }
    }

    fn map2(l: &V, r: &V, f: &dyn Fn(&V, &V) -> V) -> V {
        match (l, r) {
            (V::C(a), V::C(b)) => V::C(a.iter().zip(b).map(|(a, b)| map2(a, b, f)).collect()),
            (V::C(a), s) => V::C(a.iter().map(|a| map2(a, s, f)).collect()),
            (s, V::C(b)) => V::C(b.iter().map(|b| map2(s, b, f)).collect()),
            (a, b) => f(a, b),
        }
    }

    fn binary(op: BinaryOperator, a: &V, b: &V) -> V {
        use BinaryOperator as O;
        match (a, b) {
            (V::F(a), V::F(b)) => match op {
                O::Add => V::F(a + b),
                O::Subtract => V::F(a - b),
                O::Multiply => V::F(a * b),
                O::Divide => V::F(a / b),
                O::Modulo => V::F(a % b),
                O::Equal => V::B(a == b),
                O::NotEqual => V::B(a != b),
                O::Less => V::B(a < b),
                O::LessEqual => V::B(a <= b),
                O::Greater => V::B(a > b),
                O::GreaterEqual => V::B(a >= b),
                other => panic!("f32 {other:?}"),
            },
            (V::I(a), V::I(b)) => match op {
                O::Add => V::I(a.wrapping_add(*b)),
                O::Subtract => V::I(a.wrapping_sub(*b)),
                O::Multiply => V::I(a.wrapping_mul(*b)),
                O::Divide => V::I(if *b == 0 { *a } else { a.wrapping_div(*b) }),
                O::Modulo => V::I(if *b == 0 { 0 } else { a.wrapping_rem(*b) }),
                O::Equal => V::B(a == b),
                O::NotEqual => V::B(a != b),
                O::Less => V::B(a < b),
                O::LessEqual => V::B(a <= b),
                O::Greater => V::B(a > b),
                O::GreaterEqual => V::B(a >= b),
                O::And => V::I(a & b),
                O::InclusiveOr => V::I(a | b),
                O::ExclusiveOr => V::I(a ^ b),
                other => panic!("i32 {other:?}"),
            },
            (V::I(a), V::U(b)) => match op {
                O::ShiftLeft => V::I(a.wrapping_shl(*b)),
                O::ShiftRight => V::I(a.wrapping_shr(*b)),
                other => panic!("i32 u32 {other:?}"),
            },
            (V::U(a), V::U(b)) => match op {
                O::And => V::U(a & b),
                O::InclusiveOr => V::U(a | b),
                O::Equal => V::B(a == b),
                other => panic!("u32 {other:?}"),
            },
            (V::B(a), V::B(b)) => match op {
                O::LogicalAnd | O::And => V::B(*a && *b),
                O::LogicalOr | O::InclusiveOr => V::B(*a || *b),
                O::Equal => V::B(a == b),
                O::NotEqual => V::B(a != b),
                other => panic!("bool {other:?}"),
            },
            (a, b) => panic!("{op:?} of {a:?} and {b:?}"),
        }
    }

    fn convert(s: &V, kind: ScalarKind) -> V {
        match (s, kind) {
            (V::F(f), ScalarKind::Float) => V::F(*f),
            (V::I(i), ScalarKind::Float) => V::F(*i as f32),
            (V::U(u), ScalarKind::Float) => V::F(*u as f32),
            (V::B(b), ScalarKind::Float) => V::F(if *b { 1.0 } else { 0.0 }),
            (V::F(f), ScalarKind::Sint) => V::I(*f as i32),
            (V::I(i), ScalarKind::Sint) => V::I(*i),
            (V::U(u), ScalarKind::Sint) => V::I(*u as i32),
            (V::B(b), ScalarKind::Sint) => V::I(i32::from(*b)),
            (V::I(i), ScalarKind::Uint) => V::U(*i as u32),
            (V::U(u), ScalarKind::Uint) => V::U(*u),
            (V::F(f), ScalarKind::Bool) => V::B(*f != 0.0),
            (V::I(i), ScalarKind::Bool) => V::B(*i != 0),
            (V::B(b), ScalarKind::Bool) => V::B(*b),
            (s, kind) => panic!("convert {s:?} to {kind:?}"),
        }
    }

    fn f(v: &V) -> f32 {
        match v {
            V::F(f) => *f,
            other => panic!("not a float: {other:?}"),
        }
    }

    fn math(fun: MathFunction, a: &V, b: Option<&V>, c: Option<&V>) -> V {
        use MathFunction as M;
        let one = |g: &dyn Fn(f32) -> f32| map1(a, &|s| V::F(g(f(s))));
        let two = |g: &dyn Fn(f32, f32) -> f32| map2(a, b.unwrap(), &|x, y| V::F(g(f(x), f(y))));
        match fun {
            M::Abs => one(&f32::abs),
            M::Floor => one(&f32::floor),
            M::Ceil => one(&f32::ceil),
            M::Fract => one(&|x| x - x.floor()),
            M::Sqrt => one(&f32::sqrt),
            M::Sign => one(&|x| {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }),
            M::Min => two(&f32::min),
            M::Max => two(&f32::max),
            M::Pow => two(&f32::powf),
            M::Step => two(&|edge, x| if x < edge { 0.0 } else { 1.0 }),
            M::Clamp => {
                let lo = map2(a, b.unwrap(), &|x, l| V::F(f(x).max(f(l))));
                map2(&lo, c.unwrap(), &|x, h| V::F(f(x).min(f(h))))
            }
            M::Mix => {
                let t = c.unwrap();
                let diff = map2(b.unwrap(), a, &|y, x| V::F(f(y) - f(x)));
                let scaled = map2(&diff, t, &|d, t| V::F(f(d) * f(t)));
                map2(a, &scaled, &|x, s| V::F(f(x) + f(s)))
            }
            M::Dot => {
                let (x, y) = (scalars(a), scalars(b.unwrap()));
                V::F(x.iter().zip(&y).map(|(x, y)| f(x) * f(y)).sum())
            }
            M::Length => V::F(scalars(a).iter().map(|x| f(x) * f(x)).sum::<f32>().sqrt()),
            other => panic!("unsupported math function {other:?}"),
        }
    }
}
