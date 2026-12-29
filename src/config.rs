use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::astar::HeuristicMode;

/// Persistent runtime configuration saved alongside the executable or working directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub bind_addr: String,
    pub port: u16,
    pub map_dir: String,
    pub heuristic: HeuristicMode,
    /// Optional early-stop threshold: stop evaluating remaining candidates once a target
    /// is found within `1..=early_stop_steps` steps (default: 50). Set `None` for exhaustive min.
    pub early_stop_steps: Option<usize>,
    pub capture_enabled: bool,
    pub capture_path: String,
    pub sync_canvas_with_http: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            bind_addr: "0.0.0.0".to_string(),
            port: 8080,
            map_dir: detect_default_map_dir().to_string_lossy().into_owned(),
            heuristic: HeuristicMode::Manhattan,
            early_stop_steps: Some(50),
            capture_enabled: false,
            capture_path: "capture.jsonl".to_string(),
            sync_canvas_with_http: true,
        }
    }
}

impl AppConfig {
    /// Load configuration from `path`, falling back to defaults if the file does not exist.
    pub fn load_or_default(path: &Path) -> Self {
        match fs::read_to_string(path) {
            Ok(text) => toml::from_str(&text).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    /// Persist configuration to `path` as readable TOML.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let text = toml::to_string_pretty(self)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
        fs::write(path, text)
    }
}

/// Search common candidate locations so the binary works both inside the repo (`../1`)
/// and when dropped directly next to `T1.bmp`..`T6.BMP` on Windows.
pub fn detect_default_map_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("GRIDPATH_MAP_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if !p.as_os_str().is_empty() && p.is_dir() {
            return p.canonicalize().unwrap_or(p);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("maps"));
        candidates.push(cwd.clone());
        candidates.push(cwd.join("..").join("1"));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("maps"));
        candidates.push(dir.to_path_buf());
        candidates.push(dir.join("..").join("1"));
    }

    for dir in &candidates {
        if dir_has_layer_bmp(dir) {
            return dir.canonicalize().unwrap_or_else(|_| dir.clone());
        }
    }
    PathBuf::from(".")
}

fn dir_has_layer_bmp(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let lower = name.to_string_lossy().to_ascii_lowercase();
        if lower == "t1.bmp" || lower == "t2.bmp" || lower == "t4.bmp" {
            return true;
        }
    }
    false
}
