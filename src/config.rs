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
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
        fs::write(path, text)
    }
}

/// If the binary is running inside a macOS `<Name>.app/Contents/MacOS/<bin>` bundle,
/// return the directory containing the `.app` bundle.
pub fn macos_bundle_parent_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let macos_dir = exe.parent()?;
    if macos_dir.file_name()?.to_str()? != "MacOS" {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    if contents_dir.file_name()?.to_str()? != "Contents" {
        return None;
    }
    let app_dir = contents_dir.parent()?;
    if !app_dir
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("app"))
    {
        return None;
    }
    app_dir.parent().map(Path::to_path_buf)
}

/// Determine a writable `config.toml` path that works both in CLI/repo runs and when launched
/// from a macOS `.app` bundle (where Finder sets cwd to `/`).
pub fn detect_config_path() -> PathBuf {
    let cwd_is_root = std::env::current_dir()
        .ok()
        .is_none_or(|p| p == Path::new("/"));

    if !cwd_is_root {
        let local = PathBuf::from("config.toml");
        if local.exists() || macos_bundle_parent_dir().is_none() {
            return local;
        }
    }

    if let Some(bundle_parent) = macos_bundle_parent_dir() {
        let portable = bundle_parent.join("config.toml");
        if portable.exists() {
            return portable;
        }
    }

    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("GridPath Server")
            .join("config.toml");
    }

    PathBuf::from("config.toml")
}

/// Resolve a relative capture file path against `config_path`'s directory when cwd is `/`.
pub fn resolve_runtime_path(raw: &str, config_path: &Path) -> PathBuf {
    let p = PathBuf::from(raw.trim());
    if p.is_absolute() {
        return p;
    }
    let cwd_is_root = std::env::current_dir()
        .ok()
        .is_none_or(|d| d == Path::new("/"));
    if cwd_is_root
        && let Some(parent) = config_path.parent()
        && !parent.as_os_str().is_empty()
    {
        return parent.join(p);
    }
    p
}

/// Search common candidate locations so the binary works inside the repo (`./maps`),
/// next to a macOS `.app` bundle, or when dropped beside `T1.bmp`..`T6.BMP` on Windows.
pub fn detect_default_map_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("GRIDPATH_MAP_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if !p.as_os_str().is_empty() && p.is_dir() {
            return p.canonicalize().unwrap_or(p);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir()
        && cwd != Path::new("/")
    {
        candidates.push(cwd.join("maps"));
        candidates.push(cwd.clone());
        candidates.push(cwd.join("..").join("1"));
    }
    if let Some(bundle_parent) = macos_bundle_parent_dir() {
        candidates.push(bundle_parent.join("maps"));
        candidates.push(bundle_parent);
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
    macos_bundle_parent_dir().unwrap_or_else(|| PathBuf::from("."))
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
