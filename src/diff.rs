use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::map::{MapGrid, MapStore, Point};
use crate::protocol::format_legacy_query;

/// One generated or replayed differential verification case.
#[derive(Debug, Clone)]
pub struct DiffCase {
    pub label: String,
    pub payload: String,
}

/// Single mismatch recorded between reference server and candidate server.
#[derive(Debug, Clone)]
pub struct DiffMismatch {
    pub index: usize,
    pub label: String,
    pub payload: String,
    pub reference_response: String,
    pub candidate_response: String,
}

/// Aggregate result of a differential verification run (REA `verify_reconstruction`).
#[derive(Debug, Clone)]
pub struct DiffReport {
    pub total: usize,
    pub matched: usize,
    pub mismatched: usize,
    pub errors: usize,
    pub ref_avg_ms: f64,
    pub cand_avg_ms: f64,
    pub ref_p95_ms: f64,
    pub cand_p95_ms: f64,
    pub mismatches: Vec<DiffMismatch>,
}

/// Deterministic xorshift64 PRNG so verification suites are 100% reproducible given a seed.
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper.max(1)
    }
}

/// Generate a balanced suite of real-map differential test cases covering:
/// - multi-target normal routes across all loaded layers
/// - nearby `<=50`-step early-stop shortcut triggers
/// - mixed reachable + obstacle targets
/// - obstacle-only unreachable targets
pub fn generate_diff_cases(store: &MapStore, count: usize, seed: u64) -> Vec<DiffCase> {
    let mut rng = Rng64::new(seed);
    let layers = store.layer_ids();
    if layers.is_empty() || count == 0 {
        return Vec::new();
    }

    // Pre-sample walkable and obstacle points per layer for fast generation
    let mut walkable_by_layer: Vec<(u32, Vec<Point>, Vec<Point>)> = Vec::new();
    for &layer in &layers {
        if let Some(grid) = store.get_layer(layer) {
            let (walk, obs) = sample_points(&grid, 4000, &mut rng);
            if !walk.is_empty() {
                walkable_by_layer.push((layer, walk, obs));
            }
        }
    }
    if walkable_by_layer.is_empty() {
        return Vec::new();
    }

    let mut cases = Vec::with_capacity(count);
    for idx in 0..count {
        let (layer, walk, obs) = &walkable_by_layer[idx % walkable_by_layer.len()];
        let start = walk[rng.gen_range(walk.len())];

        let kind = idx % 10;
        let (label, targets) = if kind == 0 && !obs.is_empty() {
            // Mix of obstacle + walkable targets
            let t = vec![
                obs[rng.gen_range(obs.len())],
                walk[rng.gen_range(walk.len())],
                obs[rng.gen_range(obs.len())],
                walk[rng.gen_range(walk.len())],
            ];
            ("mixed-obstacle".to_string(), t)
        } else if kind == 1 {
            // Near target (<= 40 px offset) followed by far targets -> tests <=50 early stop
            let mut t = Vec::new();
            let near =
                find_nearby_walkable(store.get_layer(*layer).as_deref(), start, 35, &mut rng)
                    .unwrap_or_else(|| walk[rng.gen_range(walk.len())]);
            t.push(walk[rng.gen_range(walk.len())]);
            t.push(near);
            t.push(walk[rng.gen_range(walk.len())]);
            ("early-stop-50".to_string(), t)
        } else if kind == 2 && !obs.is_empty() {
            // All obstacles -> tests unreachable handling
            let t = vec![obs[rng.gen_range(obs.len())], obs[rng.gen_range(obs.len())]];
            ("all-unreachable".to_string(), t)
        } else {
            // Standard multi-target selection (3..7 candidates)
            let n = 3 + rng.gen_range(5);
            let mut t = Vec::with_capacity(n);
            for _ in 0..n {
                t.push(walk[rng.gen_range(walk.len())]);
            }
            ("multi-target".to_string(), t)
        };

        let payload = format_legacy_query(*layer, start, &targets);
        cases.push(DiffCase { label, payload });
    }

    cases
}

fn sample_points(grid: &MapGrid, max_each: usize, rng: &mut Rng64) -> (Vec<Point>, Vec<Point>) {
    let mut walk = Vec::with_capacity(max_each);
    let mut obs = Vec::with_capacity(max_each.min(512));
    let w = grid.width as usize;
    let h = grid.height as usize;
    let attempts = max_each * 10;
    for _ in 0..attempts {
        if walk.len() >= max_each && obs.len() >= 512 {
            break;
        }
        let x = rng.gen_range(w) as i32;
        let y = rng.gen_range(h) as i32;
        if grid.is_walkable(x, y) {
            if walk.len() < max_each {
                walk.push(Point::new(x, y));
            }
        } else if obs.len() < 512 {
            obs.push(Point::new(x, y));
        }
    }
    (walk, obs)
}

fn find_nearby_walkable(
    grid: Option<&MapGrid>,
    start: Point,
    radius: i32,
    rng: &mut Rng64,
) -> Option<Point> {
    let grid = grid?;
    for _ in 0..64 {
        let dx = (rng.gen_range((radius * 2 + 1) as usize) as i32) - radius;
        let dy = (rng.gen_range((radius * 2 + 1) as usize) as i32) - radius;
        if dx == 0 && dy == 0 {
            continue;
        }
        let nx = start.x + dx;
        let ny = start.y + dy;
        if grid.is_walkable(nx, ny) {
            return Some(Point::new(nx, ny));
        }
    }
    None
}

/// Run `cases` sequentially against both `reference_url` and `candidate_url` and compare outputs.
pub async fn run_diff_suite(
    reference_url: &str,
    candidate_url: &str,
    cases: &[DiffCase],
) -> DiffReport {
    let mut matched = 0usize;
    let mut mismatched = 0usize;
    let mut errors = 0usize;
    let mut ref_times_us = Vec::with_capacity(cases.len());
    let mut cand_times_us = Vec::with_capacity(cases.len());
    let mut mismatches = Vec::new();

    for (idx, case) in cases.iter().enumerate() {
        let ref_res = http_post_plain(reference_url, &case.payload).await;
        let cand_res = http_post_plain(candidate_url, &case.payload).await;

        match (ref_res, cand_res) {
            (Ok((_s1, ref_body, ref_us)), Ok((_s2, cand_body, cand_us))) => {
                ref_times_us.push(ref_us);
                cand_times_us.push(cand_us);
                if ref_body.trim() == cand_body.trim() {
                    matched += 1;
                } else {
                    mismatched += 1;
                    mismatches.push(DiffMismatch {
                        index: idx,
                        label: case.label.clone(),
                        payload: case.payload.clone(),
                        reference_response: ref_body,
                        candidate_response: cand_body,
                    });
                }
            }
            (r1, r2) => {
                errors += 1;
                mismatches.push(DiffMismatch {
                    index: idx,
                    label: format!("{} (transport error)", case.label),
                    payload: case.payload.clone(),
                    reference_response: match r1 {
                        Ok((s, b, _)) => format!("HTTP {s}: {b}"),
                        Err(e) => format!("ERR: {e}"),
                    },
                    candidate_response: match r2 {
                        Ok((s, b, _)) => format!("HTTP {s}: {b}"),
                        Err(e) => format!("ERR: {e}"),
                    },
                });
            }
        }
    }

    DiffReport {
        total: cases.len(),
        matched,
        mismatched,
        errors,
        ref_avg_ms: avg_ms(&ref_times_us),
        cand_avg_ms: avg_ms(&cand_times_us),
        ref_p95_ms: p95_ms(&mut ref_times_us),
        cand_p95_ms: p95_ms(&mut cand_times_us),
        mismatches,
    }
}

fn avg_ms(samples_us: &[u64]) -> f64 {
    if samples_us.is_empty() {
        return 0.0;
    }
    let sum: u128 = samples_us.iter().map(|&v| v as u128).sum();
    (sum as f64) / (samples_us.len() as f64) / 1000.0
}

fn p95_ms(samples_us: &mut [u64]) -> f64 {
    if samples_us.is_empty() {
        return 0.0;
    }
    samples_us.sort_unstable();
    let idx = ((samples_us.len() as f64) * 0.95).ceil() as usize;
    let idx = idx.saturating_sub(1).min(samples_us.len() - 1);
    (samples_us[idx] as f64) / 1000.0
}

/// Minimal zero-dependency HTTP/1.1 POST client over `tokio::net::TcpStream` (`Connection: close`).
/// Works reliably across standard HTTP/1.1 servers without needing OpenSSL/TLS.
pub async fn http_post_plain(url: &str, body: &str) -> Result<(u16, String, u64), String> {
    let stripped = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported: {url}"))?;
    let (host_port, path) = match stripped.split_once('/') {
        Some((hp, rest)) => (hp, format!("/{rest}")),
        None => (stripped, "/".to_string()),
    };
    let addr = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };

    let started = Instant::now();
    let mut stream = tokio::time::timeout(Duration::from_secs(5), TcpStream::connect(&addr))
        .await
        .map_err(|_| format!("connect timeout to {addr}"))?
        .map_err(|e| format!("connect error to {addr}: {e}"))?;

    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("write error: {e}"))?;

    let mut raw = Vec::with_capacity(512);
    tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut raw))
        .await
        .map_err(|_| "read timeout".to_string())?
        .map_err(|e| format!("read error: {e}"))?;
    let elapsed_us = started.elapsed().as_micros() as u64;

    parse_http_response(&raw).map(|(status, text)| (status, text, elapsed_us))
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, String), String> {
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing CRLFCRLF)".to_string())?;
    let header_str = String::from_utf8_lossy(&raw[..header_end]);
    let mut lines = header_str.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| "empty HTTP status line".to_string())?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| format!("invalid HTTP status line: {status_line}"))?;

    let is_chunked = lines.any(|line| {
        line.to_ascii_lowercase().starts_with("transfer-encoding:")
            && line.to_ascii_lowercase().contains("chunked")
    });

    let body_bytes = &raw[header_end + 4..];
    let decoded = if is_chunked {
        decode_chunked(body_bytes)?
    } else {
        body_bytes.to_vec()
    };

    Ok((status, String::from_utf8_lossy(&decoded).into_owned()))
}

fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let Some(crlf) = data.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_hex = String::from_utf8_lossy(&data[..crlf]);
        let size_token = size_hex.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_token, 16)
            .map_err(|_| format!("invalid chunk size '{size_token}'"))?;
        data = &data[crlf + 2..];
        if size == 0 {
            break;
        }
        if data.len() < size {
            return Err("truncated chunked body".to_string());
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size..];
        if data.starts_with(b"\r\n") {
            data = &data[2..];
        }
    }
    Ok(out)
}
