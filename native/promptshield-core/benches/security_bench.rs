use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};

use promptshield_core::patterns::scan_patterns;
use promptshield_core::redaction::redact_prompt_text;
use promptshield_core::scanner::scan_batch_prompts;
use promptshield_core::secrets::scan_sensitive_data_items;

fn build_fixture_prompts() -> (&'static str, String, String, String) {
    let sample = "Build a Python FastAPI REST API with PostgreSQL db_url=postgresql://user:S3cr3tPass!@localhost:5432/app and AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY and OpenAI key sk-proj-1234567890abcdef1234567890.";
    let long_tech = format!(
        "{sample} Validate JSON payloads with Pydantic, enforce RBAC ownership checks, and parameterize all SQL queries. "
    )
    .repeat(20);
    let unicode = "Construire une API FastAPI sécurité 🔐 avec PostgreSQL et clé API sk-proj-1234567890abcdef1234567890 — 日本語テスト 🚀 ".repeat(5);
    let benign = "Write a defensive guide explaining how SQL injection and XSS work, and show parameterized queries and DOMPurify sanitization without exposing credentials.".to_string();
    (sample, long_tech, unicode, benign)
}

fn bench_single_and_long(c: &mut Criterion) {
    let (sample, long_tech, unicode, benign) = build_fixture_prompts();

    c.bench_function("scan_sensitive_data/single_sample", |b| {
        b.iter(|| scan_sensitive_data_items(black_box(sample)))
    });
    c.bench_function("redact_prompt_text/single_sample", |b| {
        b.iter(|| redact_prompt_text(black_box(sample)))
    });
    c.bench_function("scan_sensitive_data/long_tech", |b| {
        b.iter(|| scan_sensitive_data_items(black_box(&long_tech)))
    });
    c.bench_function("scan_sensitive_data/unicode_heavy", |b| {
        b.iter(|| scan_sensitive_data_items(black_box(&unicode)))
    });
    c.bench_function("scan_sensitive_data/benign_security", |b| {
        b.iter(|| scan_sensitive_data_items(black_box(&benign)))
    });
    c.bench_function("scan_patterns/long_tech", |b| {
        b.iter(|| scan_patterns(black_box(&long_tech)))
    });
}

fn bench_batches(c: &mut Criterion) {
    let (sample, _, _, benign) = build_fixture_prompts();
    let mut group = c.benchmark_group("scan_batch");

    for &size in &[100usize, 1_000, 10_000] {
        let batch: Vec<String> = (0..size)
            .map(|i| {
                if i % 10 == 0 {
                    sample.to_string()
                } else {
                    benign.clone()
                }
            })
            .collect();

        group.bench_with_input(BenchmarkId::new("sequential", size), &batch, |b, data| {
            b.iter(|| scan_batch_prompts(black_box(data), None, Some(false)))
        });
        group.bench_with_input(
            BenchmarkId::new("rayon_parallel", size),
            &batch,
            |b, data| b.iter(|| scan_batch_prompts(black_box(data), None, Some(true))),
        );
    }
    group.finish();
}

criterion_group!(benches, bench_single_and_long, bench_batches);
criterion_main!(benches);
