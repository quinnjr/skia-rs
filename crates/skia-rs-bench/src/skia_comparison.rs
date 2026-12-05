//! Skia comparison framework for skia-rs.
//!
//! This module provides tools for comparing skia-rs performance
//! against the original Skia library.
//!
//! No Skia timings are built in. A comparison is only produced for operations
//! whose reference timing was loaded from a file with
//! [`reference_timings::load_from_file`]; everything else is reported as
//! skia-rs-only ("no reference").

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

// =============================================================================
// Comparison Results
// =============================================================================

/// Result of comparing a single operation.
///
/// Timings are mean nanoseconds per iteration, kept as `f64` so that
/// sub-nanosecond operations are not truncated to zero.
#[derive(Debug, Clone)]
pub struct ComparisonResult {
    /// Name of the operation.
    pub name: String,
    /// skia-rs timing (mean nanoseconds per iteration).
    pub skia_rs_ns: f64,
    /// Original Skia timing (mean nanoseconds per iteration), if available.
    pub skia_ns: Option<f64>,
    /// Ratio (skia-rs / skia). < 1.0 means skia-rs is faster.
    ///
    /// `None` when there is no reference timing, or when either timing is not
    /// a positive finite number (a ratio would be meaningless).
    pub ratio: Option<f64>,
    /// Notes or observations.
    pub notes: String,
}

impl ComparisonResult {
    /// Create a result with only skia-rs timing (no reference available).
    pub fn skia_rs_only(name: impl Into<String>, skia_rs_ns: f64) -> Self {
        Self {
            name: name.into(),
            skia_rs_ns,
            skia_ns: None,
            ratio: None,
            notes: String::new(),
        }
    }

    /// Create a full comparison result from two mean timings in nanoseconds.
    pub fn compare(name: impl Into<String>, skia_rs_ns: f64, skia_ns: f64) -> Self {
        let comparable =
            skia_rs_ns.is_finite() && skia_rs_ns > 0.0 && skia_ns.is_finite() && skia_ns > 0.0;
        let ratio = if comparable {
            Some(skia_rs_ns / skia_ns)
        } else {
            None
        };
        Self {
            name: name.into(),
            skia_rs_ns,
            skia_ns: Some(skia_ns),
            ratio,
            notes: String::new(),
        }
    }

    /// Create a result, comparing against `reference` only if it is present.
    pub fn with_reference(
        name: impl Into<String>,
        skia_rs_ns: f64,
        reference: Option<f64>,
    ) -> Self {
        match reference {
            Some(skia_ns) => Self::compare(name, skia_rs_ns, skia_ns),
            None => Self::skia_rs_only(name, skia_rs_ns),
        }
    }

    /// Add notes to the result.
    #[must_use]
    pub fn with_notes(mut self, notes: impl Into<String>) -> Self {
        self.notes = notes.into();
        self
    }

    /// Format the ratio as a human-readable string.
    #[must_use]
    pub fn format_ratio(&self) -> String {
        match self.ratio {
            Some(r) if r < 1.0 => format!("{:.1}x faster", 1.0 / r),
            Some(r) if r > 1.0 => format!("{r:.1}x slower"),
            Some(_) => "same".to_string(),
            None if self.skia_ns.is_some() => "not comparable".to_string(),
            None => "no reference".to_string(),
        }
    }
}

// =============================================================================
// Comparison Report
// =============================================================================

/// A collection of comparison results.
#[derive(Default)]
pub struct ComparisonReport {
    /// Individual results.
    pub results: Vec<ComparisonResult>,
    /// Metadata (sorted by key so reports are reproducible).
    pub metadata: BTreeMap<String, String>,
}

impl ComparisonReport {
    /// Create a new report.
    #[must_use]
    pub fn new() -> Self {
        let mut report = Self::default();
        report.metadata.insert(
            "skia_rs_version".to_string(),
            env!("CARGO_PKG_VERSION").to_string(),
        );
        report
    }

    /// Add a result.
    pub fn add(&mut self, result: ComparisonResult) {
        self.results.push(result);
    }

    /// Add metadata.
    pub fn set_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }

    /// Generate a formatted report.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        reason = "result count is bounded by the number of benchmark operations; precision loss cannot occur in practice for a reported average"
    )]
    pub fn format(&self) -> String {
        let mut output = String::new();

        output.push_str("# skia-rs Performance Comparison\n\n");

        // Metadata
        if !self.metadata.is_empty() {
            output.push_str("## Metadata\n\n");
            for (key, value) in &self.metadata {
                let _ = writeln!(output, "- **{key}**: {value}");
            }
            output.push('\n');
        }

        // Results table
        output.push_str("## Results\n\n");
        output.push_str("| Operation | skia-rs | Skia | Ratio | Notes |\n");
        output.push_str("|-----------|---------|------|-------|-------|\n");

        for result in &self.results {
            let skia_rs = format_nanos(result.skia_rs_ns);
            let skia = result.skia_ns.map_or_else(|| "-".to_string(), format_nanos);
            let ratio = result.format_ratio();

            let _ = writeln!(
                output,
                "| {} | {} | {} | {} | {} |",
                result.name, skia_rs, skia, ratio, result.notes
            );
        }

        // Summary
        output.push_str("\n## Summary\n\n");

        let ratios: Vec<f64> = self.results.iter().filter_map(|r| r.ratio).collect();

        if ratios.is_empty() {
            output.push_str(
                "No comparison data available: no Skia reference timings were loaded, \
                 so only skia-rs timings are reported.\n",
            );
        } else {
            let faster_count = ratios.iter().filter(|&&r| r < 1.0).count();
            let slower_count = ratios.iter().filter(|&&r| r > 1.0).count();
            let same_count = ratios.len() - faster_count - slower_count;
            let without_reference = self.results.len() - ratios.len();

            // Ratios are multiplicative, so the geometric mean is the
            // meaningful average (an arithmetic mean over-weights slowdowns).
            let mean_ratio =
                (ratios.iter().map(|r| r.ln()).sum::<f64>() / ratios.len() as f64).exp();

            let _ = writeln!(output, "- **Faster**: {faster_count} operations");
            let _ = writeln!(output, "- **Slower**: {slower_count} operations");
            let _ = writeln!(output, "- **Same**: {same_count} operations");
            let _ = writeln!(output, "- **Not compared**: {without_reference} operations");
            let _ = writeln!(output, "- **Geometric mean ratio**: {mean_ratio:.2}x");

            if mean_ratio < 1.0 {
                let _ = writeln!(
                    output,
                    "\n**Overall: skia-rs is {:.1}x faster (geometric mean)**",
                    1.0 / mean_ratio
                );
            } else if mean_ratio > 1.0 {
                let _ = writeln!(
                    output,
                    "\n**Overall: skia-rs is {mean_ratio:.1}x slower (geometric mean)**"
                );
            }
        }

        output
    }

    /// Save report to a file.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written (see [`fs::write`]).
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        fs::write(path, self.format())
    }

    /// Save as JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be written (see [`fs::write`]).
    pub fn save_json(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let json = self.to_json();
        fs::write(path, json)
    }

    /// Convert to JSON string.
    ///
    /// All strings are escaped per RFC 8259, and non-finite numbers (which
    /// JSON cannot represent) are written as `null`.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut json = String::from("{\n");

        // Metadata
        json.push_str("  \"metadata\": {\n");
        let meta_entries: Vec<_> = self
            .metadata
            .iter()
            .map(|(k, v)| format!("    {}: {}", json_string(k), json_string(v)))
            .collect();
        json.push_str(&meta_entries.join(",\n"));
        json.push_str("\n  },\n");

        // Results
        json.push_str("  \"results\": [\n");
        let result_entries: Vec<_> = self
            .results
            .iter()
            .map(|r| {
                format!(
                    "    {{\n      \"name\": {},\n      \"skia_rs_ns\": {},\n      \"skia_ns\": {},\n      \"ratio\": {},\n      \"notes\": {}\n    }}",
                    json_string(&r.name),
                    json_number(Some(r.skia_rs_ns)),
                    json_number(r.skia_ns),
                    json_number(r.ratio),
                    json_string(&r.notes)
                )
            })
            .collect();
        json.push_str(&result_entries.join(",\n"));
        json.push_str("\n  ]\n");

        json.push_str("}\n");
        json
    }
}

/// Encode a string as a JSON string literal, including the quotes.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Encode an optional number as JSON; absent and non-finite values are `null`.
fn json_number(value: Option<f64>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v}"),
        _ => "null".to_string(),
    }
}

/// Format a duration given in nanoseconds as a human-readable string.
fn format_nanos(nanos: f64) -> String {
    if !nanos.is_finite() {
        "n/a".to_string()
    } else if nanos >= 1e9 {
        format!("{:.2}s", nanos / 1e9)
    } else if nanos >= 1e6 {
        format!("{:.2}ms", nanos / 1e6)
    } else if nanos >= 1e3 {
        format!("{:.2}µs", nanos / 1e3)
    } else {
        format!("{nanos:.2}ns")
    }
}

// =============================================================================
// Benchmark Runner
// =============================================================================

/// Simple benchmark runner for comparison.
///
/// The closures passed to [`run`](Self::run) are responsible for routing
/// their inputs and results through [`std::hint::black_box`]; otherwise the
/// optimizer is free to constant-fold the measured work away.
pub struct BenchmarkRunner {
    iterations: usize,
    warmup_iterations: usize,
}

impl Default for BenchmarkRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl BenchmarkRunner {
    /// Create a new runner with default settings.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            iterations: 100,
            warmup_iterations: 10,
        }
    }

    /// Set the number of iterations.
    #[must_use]
    pub const fn iterations(mut self, n: usize) -> Self {
        self.iterations = n;
        self
    }

    /// Set the number of warmup iterations.
    #[must_use]
    pub const fn warmup(mut self, n: usize) -> Self {
        self.warmup_iterations = n;
        self
    }

    /// Run a benchmark and return the mean time per iteration in nanoseconds.
    ///
    /// Returns `0.0` if the runner is configured with zero iterations.
    #[allow(
        clippy::cast_precision_loss,
        reason = "iteration counts are far below 2^52; the mean is a reported statistic"
    )]
    pub fn run<F: FnMut()>(&self, mut f: F) -> f64 {
        // Warmup
        for _ in 0..self.warmup_iterations {
            f();
        }

        if self.iterations == 0 {
            return 0.0;
        }

        // Timed runs
        let start = Instant::now();
        for _ in 0..self.iterations {
            f();
        }
        let elapsed = start.elapsed();

        elapsed.as_secs_f64() * 1e9 / self.iterations as f64
    }

    /// Run a benchmark with per-iteration setup that is excluded from the
    /// timing. Returns the mean time per iteration in nanoseconds, or `0.0`
    /// if the runner is configured with zero iterations.
    #[allow(
        clippy::cast_precision_loss,
        reason = "iteration counts are far below 2^52; the mean is a reported statistic"
    )]
    pub fn run_with_setup<S, T, F>(&self, mut setup: S, mut f: F) -> f64
    where
        S: FnMut() -> T,
        F: FnMut(T),
    {
        // Warmup
        for _ in 0..self.warmup_iterations {
            let input = setup();
            f(input);
        }

        if self.iterations == 0 {
            return 0.0;
        }

        // Timed runs
        let mut total_secs = 0.0_f64;
        for _ in 0..self.iterations {
            let input = setup();
            let start = Instant::now();
            f(input);
            total_secs += start.elapsed().as_secs_f64();
        }

        total_secs * 1e9 / self.iterations as f64
    }
}

// =============================================================================
// Reference Skia Timings
// =============================================================================

/// Reference timings measured with the original Skia library.
///
/// There are deliberately no built-in values: a number that was not measured
/// on the machine running the comparison says nothing about relative
/// performance. Measure the same operations with Skia on the same hardware,
/// write the results to a file and load it with
/// [`load_from_file`](reference_timings::load_from_file).
pub mod reference_timings {
    use super::{BTreeMap, Path, fs};

    /// Reference timings: operation name to mean nanoseconds per iteration.
    pub type ReferenceTimings = BTreeMap<String, f64>;

    /// Parse reference timings from the text of a timings file.
    ///
    /// The format is a flat JSON object mapping operation names to mean
    /// nanoseconds, one entry per line:
    ///
    /// ```json
    /// {
    ///   "matrix_multiply": 4.8,
    ///   "draw_rect": 950
    /// }
    /// ```
    ///
    /// Lines that are not a `"name": number` entry (braces, blank lines) are
    /// ignored, as are entries whose value is not a positive finite number.
    #[must_use]
    pub fn parse(content: &str) -> ReferenceTimings {
        let mut timings = ReferenceTimings::new();

        for line in content.lines() {
            let Some((key, value)) = line.rsplit_once(':') else {
                continue;
            };
            let key = key.trim();
            let Some(name) = key
                .strip_prefix('"')
                .and_then(|rest| rest.strip_suffix('"'))
            else {
                continue;
            };
            let Ok(ns) = value.trim().trim_end_matches(',').trim().parse::<f64>() else {
                continue;
            };
            if name.is_empty() || !ns.is_finite() || ns <= 0.0 {
                continue;
            }
            timings.insert(name.to_string(), ns);
        }

        timings
    }

    /// Load reference timings from a file (see [`parse`] for the format).
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read (see [`fs::read_to_string`]).
    pub fn load_from_file(path: impl AsRef<Path>) -> std::io::Result<ReferenceTimings> {
        Ok(parse(&fs::read_to_string(path)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_comparison_result() {
        let result = ComparisonResult::compare("test_op", 100_000.0, 200_000.0);

        assert!(result.ratio.unwrap() < 1.0);
        assert!(result.format_ratio().contains("faster"));
    }

    #[test]
    fn test_no_reference_is_reported_as_such() {
        let result = ComparisonResult::with_reference("op", 12.5, None);
        assert!(result.skia_ns.is_none());
        assert!(result.ratio.is_none());
        assert_eq!(result.format_ratio(), "no reference");

        let mut report = ComparisonReport::new();
        report.add(result);
        let formatted = report.format();
        assert!(formatted.contains("No comparison data available"));
        assert!(!formatted.contains("faster"));
        assert!(!formatted.contains("slower"));
    }

    #[test]
    fn test_zero_timing_does_not_produce_infinite_ratio() {
        let result = ComparisonResult::compare("op", 0.0, 5.0);
        assert!(result.ratio.is_none());
        assert_eq!(result.format_ratio(), "not comparable");

        let result = ComparisonResult::compare("op", 5.0, 0.0);
        assert!(result.ratio.is_none());
    }

    #[test]
    fn test_format_nanos() {
        assert_eq!(format_nanos(0.25), "0.25ns");
        assert_eq!(format_nanos(500.0), "500.00ns");
        assert_eq!(format_nanos(500_000.0), "500.00µs");
        assert_eq!(format_nanos(500_000_000.0), "500.00ms");
        assert_eq!(format_nanos(2_000_000_000.0), "2.00s");
        assert_eq!(format_nanos(f64::NAN), "n/a");
    }

    #[test]
    fn test_benchmark_runner() {
        let runner = BenchmarkRunner::new().iterations(10).warmup(2);
        let mut counter = 0;
        let mean_ns = runner.run(|| {
            counter += 1;
        });
        assert_eq!(counter, 12); // 2 warmup + 10 iterations
        assert!(mean_ns.is_finite() && mean_ns >= 0.0);

        let none = BenchmarkRunner::new().iterations(0).warmup(0);
        assert!(none.run(|| {}).abs() < f64::EPSILON);
    }

    #[test]
    fn test_report_generation() {
        let mut report = ComparisonReport::new();
        report.add(ComparisonResult::compare("fast_op", 50_000.0, 100_000.0));
        report.add(ComparisonResult::compare("slow_op", 200_000.0, 100_000.0));

        let formatted = report.format();
        assert!(formatted.contains("fast_op"));
        assert!(formatted.contains("slow_op"));
        // Match the actual output format: "**Faster**: 1 operations"
        assert!(
            formatted.contains("**Faster**: 1"),
            "Expected report to contain '**Faster**: 1', got: {formatted}"
        );
        assert!(
            formatted.contains("**Slower**: 1"),
            "Expected report to contain '**Slower**: 1', got: {formatted}"
        );
        // 0.5x and 2.0x cancel out under a geometric mean.
        assert!(
            formatted.contains("**Geometric mean ratio**: 1.00x"),
            "got: {formatted}"
        );
    }

    #[test]
    fn test_json_is_escaped() {
        let mut report = ComparisonReport::new();
        report.set_metadata("host \"name\"", "C:\\bench\nbox");
        report.add(
            ComparisonResult::skia_rs_only("op \"quoted\"\\", f64::INFINITY)
                .with_notes("line1\nline2\ttab\u{1}"),
        );

        let json = report.to_json();
        assert!(
            json.contains(r#""host \"name\"": "C:\\bench\nbox""#),
            "{json}"
        );
        assert!(json.contains(r#""name": "op \"quoted\"\\""#), "{json}");
        assert!(
            json.contains(r#""notes": "line1\nline2\ttab\u0001""#),
            "{json}"
        );
        // Non-finite numbers are not valid JSON.
        assert!(json.contains("\"skia_rs_ns\": null"), "{json}");
        assert!(json.contains("\"skia_ns\": null"), "{json}");
        // No raw control characters may survive inside the document body.
        assert!(!json.contains('\t') && !json.contains('\u{1}'));
    }

    #[test]
    fn test_reference_timings_parse() {
        let timings = reference_timings::parse(
            "{\n  \"matrix_multiply\": 4.8,\n  \"draw_rect\": 950\n,\n  \"bad\": fast,\n  \"zero\": 0,\n  \"a:b\": 3\n}\n",
        );

        assert_eq!(timings.len(), 3);
        assert!((timings["matrix_multiply"] - 4.8).abs() < 1e-12);
        assert!((timings["draw_rect"] - 950.0).abs() < 1e-12);
        assert!((timings["a:b"] - 3.0).abs() < 1e-12);
        assert!(!timings.contains_key("bad"));
        assert!(!timings.contains_key("zero"));
    }
}
