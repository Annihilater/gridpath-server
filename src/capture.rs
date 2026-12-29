use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::Local;
use serde::{Deserialize, Serialize};

/// One captured raw HTTP request/response exchange (REA `prepare_bounded_process_capture` style).
/// Stored as JSONL so real Windows client traffic can be replayed offline or fed into `pathfinder-diff`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapturedExchange {
    pub timestamp: String,
    pub remote_addr: String,
    pub method: String,
    pub uri: String,
    pub headers: Vec<(String, String)>,
    pub raw_body_utf8: String,
    pub raw_body_hex: String,
    pub response_status: u16,
    pub response_body: String,
    pub elapsed_us: u64,
}

/// Bounded JSONL recorder (caps single-file size to avoid filling disk on high-RPS loops).
pub struct CaptureRecorder {
    max_bytes: u64,
    inner: Mutex<CaptureState>,
}

struct CaptureState {
    enabled: bool,
    path: PathBuf,
    written_bytes: u64,
    recorded_count: u64,
    last_error: Option<String>,
}

impl CaptureRecorder {
    pub fn new(enabled: bool, path: PathBuf) -> Self {
        let existing_len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        Self {
            max_bytes: 32 * 1024 * 1024, // 32 MiB cap
            inner: Mutex::new(CaptureState {
                enabled,
                path,
                written_bytes: existing_len,
                recorded_count: 0,
                last_error: None,
            }),
        }
    }

    pub fn set_enabled(&self, enabled: bool, path: Option<PathBuf>) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.enabled = enabled;
            if let Some(p) = path
                && guard.path != p
            {
                guard.written_bytes = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                guard.path = p;
            }
            guard.last_error = None;
        }
    }

    pub fn status(&self) -> (bool, PathBuf, u64, Option<String>) {
        match self.inner.lock() {
            Ok(g) => (
                g.enabled,
                g.path.clone(),
                g.recorded_count,
                g.last_error.clone(),
            ),
            Err(_) => (
                false,
                PathBuf::new(),
                0,
                Some("capture lock poisoned".into()),
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        remote_addr: &str,
        method: &str,
        uri: &str,
        headers: Vec<(String, String)>,
        raw_body: &[u8],
        response_status: u16,
        response_body: &str,
        elapsed_us: u64,
    ) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if !guard.enabled {
            return;
        }
        if guard.written_bytes >= self.max_bytes {
            guard.last_error = Some("录包文件已达 32 MB 上限，已自动暂停写入".to_string());
            return;
        }

        let entry = CapturedExchange {
            timestamp: Local::now().format("%Y-%m-%d %H:%M:%S%.3f").to_string(),
            remote_addr: remote_addr.to_string(),
            method: method.to_string(),
            uri: uri.to_string(),
            headers,
            raw_body_utf8: String::from_utf8_lossy(raw_body).into_owned(),
            raw_body_hex: bytes_to_hex(raw_body),
            response_status,
            response_body: response_body.to_string(),
            elapsed_us,
        };

        let Ok(mut line) = serde_json::to_string(&entry) else {
            return;
        };
        line.push('\n');

        let open_res = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&guard.path);
        match open_res {
            Ok(mut file) => {
                if let Err(err) = file.write_all(line.as_bytes()) {
                    guard.last_error = Some(format!("写入录包失败: {err}"));
                } else {
                    guard.written_bytes = guard.written_bytes.saturating_add(line.len() as u64);
                    guard.recorded_count = guard.recorded_count.saturating_add(1);
                    guard.last_error = None;
                }
            }
            Err(err) => {
                guard.last_error = Some(format!("打开录包文件失败: {err}"));
            }
        }
    }
}

/// Load recorded JSONL exchanges back for offline replay or differential verification.
pub fn load_captured_exchanges(path: &Path) -> std::io::Result<Vec<CapturedExchange>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(item) = serde_json::from_str::<CapturedExchange>(trimmed) {
            out.push(item);
        }
    }
    Ok(out)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(LUT[(b >> 4) as usize] as char);
        s.push(LUT[(b & 0x0f) as usize] as char);
    }
    s
}
