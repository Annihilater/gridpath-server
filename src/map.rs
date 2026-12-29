use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Cell value `0xFF` marks an impassable obstacle.
pub const OBSTACLE_CELL: u8 = 255;

/// Default walkable cell value.
pub const WALKABLE_CELL: u8 = 0;

/// Maximum allowed map dimension to guard against corrupted headers or OOM allocations.
const MAX_MAP_DIM: u32 = 16_384;

/// 2D integer grid coordinate (origin at top-left, matching BMP/DAT top-down row-major layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

impl Point {
    #[inline]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// Errors returned when loading or validating map grids.
#[derive(Debug, Error)]
pub enum MapError {
    #[error("failed to read map file '{path}': {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to decode image '{path}': {source}")]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    #[error("invalid map dimensions {width}x{height} in '{path}'")]
    InvalidDimensions {
        path: PathBuf,
        width: u32,
        height: u32,
    },
    #[error("unrecognized binary map layout ({len} bytes) in '{path}'")]
    UnsupportedBinaryLayout { path: PathBuf, len: usize },
}

/// Immutable, thread-safe 2D occupancy/elevation grid (top-down row-major: `idx = y * width + x`).
#[derive(Debug, Clone)]
pub struct MapGrid {
    pub width: u32,
    pub height: u32,
    pub cells: Vec<u8>,
    pub source_name: String,
    pub layer_id: Option<u32>,
    walkable_cells: usize,
    /// Tight inclusive bounding box `(min_x, min_y, max_x, max_y)` of all walkable cells.
    walkable_bounds: Option<(u32, u32, u32, u32)>,
}

impl MapGrid {
    /// Construct a validated grid from raw top-down row-major cell bytes.
    pub fn from_cells(
        width: u32,
        height: u32,
        cells: Vec<u8>,
        source_name: impl Into<String>,
        layer_id: Option<u32>,
    ) -> Result<Self, MapError> {
        let source_name = source_name.into();
        if width == 0 || height == 0 || width > MAX_MAP_DIM || height > MAX_MAP_DIM {
            return Err(MapError::InvalidDimensions {
                path: PathBuf::from(&source_name),
                width,
                height,
            });
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| MapError::InvalidDimensions {
                path: PathBuf::from(&source_name),
                width,
                height,
            })?;
        if cells.len() != expected {
            return Err(MapError::UnsupportedBinaryLayout {
                path: PathBuf::from(&source_name),
                len: cells.len(),
            });
        }
        let w = width as usize;
        let h = height as usize;
        let mut walkable_cells = 0usize;
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                if cells[row + x] != OBSTACLE_CELL {
                    walkable_cells += 1;
                    let xu = x as u32;
                    let yu = y as u32;
                    if xu < min_x {
                        min_x = xu;
                    }
                    if xu > max_x {
                        max_x = xu;
                    }
                    if yu < min_y {
                        min_y = yu;
                    }
                    if yu > max_y {
                        max_y = yu;
                    }
                }
            }
        }
        let walkable_bounds = (walkable_cells > 0).then_some((min_x, min_y, max_x, max_y));
        Ok(Self {
            width,
            height,
            cells,
            source_name,
            layer_id,
            walkable_cells,
            walkable_bounds,
        })
    }

    /// Load a BMP or PNG mask file: RGB `(0, 0, 0)` -> `255` (obstacle), any other color -> `0` (walkable).
    pub fn load_image(path: &Path, layer_id: Option<u32>) -> Result<Self, MapError> {
        let img = image::open(path)
            .map_err(|source| MapError::Image {
                path: path.to_path_buf(),
                source,
            })?
            .to_rgb8();
        let (width, height) = img.dimensions();
        if width == 0 || height == 0 || width > MAX_MAP_DIM || height > MAX_MAP_DIM {
            return Err(MapError::InvalidDimensions {
                path: path.to_path_buf(),
                width,
                height,
            });
        }
        let raw = img.as_raw();
        let total = (width as usize) * (height as usize);
        let mut cells = Vec::with_capacity(total);
        let (rgb_chunks, _) = raw.as_chunks::<3>();
        for rgb in rgb_chunks {
            let is_black = rgb[0] == 0 && rgb[1] == 0 && rgb[2] == 0;
            cells.push(if is_black {
                OBSTACLE_CELL
            } else {
                WALKABLE_CELL
            });
        }
        let source_name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        Self::from_cells(width, height, cells, source_name, layer_id)
    }

    /// Load `.dat`, `.cmap`, or `.amap` binary occupancy grids:
    /// - Raw headerless 1920x1080 grid (2,073,600 bytes)
    /// - 8-byte header (`u16 width, u16 height, u32 flags`) + `w*h` bytes
    /// - 8-byte header (`u32 width, u32 height`) + `w*h` bytes (`.amap`)
    pub fn load_binary_grid(path: &Path, layer_id: Option<u32>) -> Result<Self, MapError> {
        let data = fs::read(path).map_err(|source| MapError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let source_name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        let ext = path
            .extension()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();

        // Format 1: `.amap` (u32 LE width, u32 LE height, followed by w*h bytes)
        if ext == "amap" && data.len() > 8 {
            let width = u32::from_le_bytes(data[0..4].try_into().expect("4 bytes"));
            let height = u32::from_le_bytes(data[4..8].try_into().expect("4 bytes"));
            if let Some(expected) = (width as usize).checked_mul(height as usize)
                && expected + 8 == data.len()
            {
                return Self::from_cells(width, height, data[8..].to_vec(), source_name, layer_id);
            }
        }

        // Format 2: headered `.dat` / `.cmap` (u16 LE width, u16 LE height, u32 flags, w*h bytes)
        if data.len() > 8 {
            let w16 = u16::from_le_bytes(data[0..2].try_into().expect("2 bytes")) as u32;
            let h16 = u16::from_le_bytes(data[2..4].try_into().expect("2 bytes")) as u32;
            if w16 > 0
                && h16 > 0
                && let Some(expected) = (w16 as usize).checked_mul(h16 as usize)
                && expected + 8 == data.len()
            {
                return Self::from_cells(w16, h16, data[8..].to_vec(), source_name, layer_id);
            }

            // Fallback: try u32 LE width/height header even without `.amap` extension
            let w32 = u32::from_le_bytes(data[0..4].try_into().expect("4 bytes"));
            let h32 = u32::from_le_bytes(data[4..8].try_into().expect("4 bytes"));
            if w32 > 0
                && h32 > 0
                && w32 <= MAX_MAP_DIM
                && h32 <= MAX_MAP_DIM
                && let Some(expected) = (w32 as usize).checked_mul(h32 as usize)
                && expected + 8 == data.len()
            {
                return Self::from_cells(w32, h32, data[8..].to_vec(), source_name, layer_id);
            }
        }

        // Format 3: raw headerless 1920x1080 grid (`map2.dat`)
        if data.len() == 1920 * 1080 {
            return Self::from_cells(1920, 1080, data, source_name, layer_id);
        }

        Err(MapError::UnsupportedBinaryLayout {
            path: path.to_path_buf(),
            len: data.len(),
        })
    }

    /// Auto-dispatch by file extension (`.bmp`/`.png` vs `.dat`/`.cmap`/`.amap`).
    pub fn load_auto(path: &Path, layer_id: Option<u32>) -> Result<Self, MapError> {
        let ext = path
            .extension()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "bmp" | "png" => Self::load_image(path, layer_id),
            _ => Self::load_binary_grid(path, layer_id),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cells.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    #[inline]
    pub fn in_bounds(&self, x: i32, y: i32) -> bool {
        x >= 0 && y >= 0 && (x as u32) < self.width && (y as u32) < self.height
    }

    #[inline]
    pub fn index(&self, x: i32, y: i32) -> Option<usize> {
        if self.in_bounds(x, y) {
            Some((y as usize) * (self.width as usize) + (x as usize))
        } else {
            None
        }
    }

    #[inline]
    pub fn cell(&self, x: i32, y: i32) -> Option<u8> {
        self.index(x, y).map(|idx| self.cells[idx])
    }

    #[inline]
    pub fn is_walkable(&self, x: i32, y: i32) -> bool {
        self.cell(x, y).is_some_and(|v| v != OBSTACLE_CELL)
    }

    #[inline]
    pub fn walkable_count(&self) -> usize {
        self.walkable_cells
    }

    #[inline]
    pub fn obstacle_count(&self) -> usize {
        self.cells.len().saturating_sub(self.walkable_cells)
    }

    /// Tight inclusive bounding box `(min_x, min_y, max_x, max_y)` of walkable cells, if any.
    #[inline]
    pub fn walkable_bounds(&self) -> Option<(u32, u32, u32, u32)> {
        self.walkable_bounds
    }

    /// Build a Catppuccin Mocha harmonized RGBA8 visualization buffer for UI canvas display.
    /// Exterior obstacle void outside each row's walkable span renders transparent so the canvas
    /// blueprint backdrop shows through seamlessly; interior obstacles render solid Crust (#11111b);
    /// walkable cells render Surface0 (#313244) with a Surface2 (#585b70) 1px contour and 64px grid.
    pub fn to_rgba_preview(&self) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut rgba = Vec::with_capacity(self.cells.len() * 4);

        for y in 0..h {
            let row = y * w;
            let row_slice = &self.cells[row..row + w];
            let first_walk = row_slice.iter().position(|&c| c != OBSTACLE_CELL);
            let last_walk = row_slice.iter().rposition(|&c| c != OBSTACLE_CELL);
            let on_grid_y = (y & 63) == 0;

            let (Some(min_wx), Some(max_wx)) = (first_walk, last_walk) else {
                // Entire row is exterior obstacle void: keep transparent for seamless canvas framing
                rgba.resize(rgba.len() + w * 4, 0);
                continue;
            };

            for x in 0..w {
                let idx = row + x;
                let cell = self.cells[idx];
                if cell == OBSTACLE_CELL {
                    if x < min_wx || x > max_wx {
                        rgba.extend_from_slice(&[0, 0, 0, 0]);
                    } else {
                        // Interior obstacle / maze wall: Catppuccin Mocha Crust (#11111b)
                        rgba.extend_from_slice(&[17, 17, 27, 255]);
                    }
                    continue;
                }

                let is_edge = x == 0
                    || y == 0
                    || x + 1 == w
                    || y + 1 == h
                    || self.cells[idx - 1] == OBSTACLE_CELL
                    || self.cells[idx + 1] == OBSTACLE_CELL
                    || self.cells[idx - w] == OBSTACLE_CELL
                    || self.cells[idx + w] == OBSTACLE_CELL;

                if cell == WALKABLE_CELL {
                    if is_edge {
                        // Catppuccin Mocha Surface2 (#585b70)
                        rgba.extend_from_slice(&[88, 91, 112, 255]);
                    } else if on_grid_y || (x & 63) == 0 {
                        // Subtle 64px grid line between Surface0 and Surface1
                        rgba.extend_from_slice(&[59, 61, 82, 255]);
                    } else {
                        // Catppuccin Mocha Surface0 (#313244)
                        rgba.extend_from_slice(&[49, 50, 68, 255]);
                    }
                } else {
                    // Non-zero walkable elevation / terrain cost cell: soft blend from Surface0 toward Peach (#fab387)
                    let t = u16::from(cell);
                    let r = (58 + (t * 124) / 254).min(255) as u8;
                    let g = (58 + (t * 80) / 254).min(255) as u8;
                    let b = (76 + (t * 32) / 254).min(255) as u8;
                    if is_edge {
                        rgba.extend_from_slice(&[
                            r.saturating_add(24),
                            g.saturating_add(20),
                            b.saturating_add(16),
                            255,
                        ]);
                    } else {
                        rgba.extend_from_slice(&[r, g, b, 255]);
                    }
                }
            }
        }
        rgba
    }
}

/// Thread-safe preloaded collection of numbered map layers (`T1.bmp`, `T2.BMP`, ..., `T<N>.bmp`).
#[derive(Debug, Default, Clone)]
pub struct MapStore {
    pub directory: PathBuf,
    pub layers: BTreeMap<u32, Arc<MapGrid>>,
    pub warnings: Vec<String>,
}

impl MapStore {
    /// Scan `dir` for case-insensitive `T<N>.bmp` (and `T<N>.png`) files and preload all valid layers.
    pub fn load_directory(dir: &Path) -> Self {
        let mut store = Self {
            directory: dir.to_path_buf(),
            layers: BTreeMap::new(),
            warnings: Vec::new(),
        };

        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(err) => {
                store
                    .warnings
                    .push(format!("无法读取地图目录 '{}': {}", dir.display(), err));
                return store;
            }
        };

        let mut discovered: BTreeMap<u32, PathBuf> = BTreeMap::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(layer_id) = parse_layer_filename(&path) {
                // Prefer `.bmp` over `.png` if both exist for the same layer
                discovered
                    .entry(layer_id)
                    .and_modify(|existing| {
                        let new_is_bmp = path
                            .extension()
                            .is_some_and(|e| e.eq_ignore_ascii_case("bmp"));
                        if new_is_bmp {
                            *existing = path.clone();
                        }
                    })
                    .or_insert(path);
            }
        }

        for (layer_id, path) in discovered {
            match MapGrid::load_image(&path, Some(layer_id)) {
                Ok(grid) => {
                    store.layers.insert(layer_id, Arc::new(grid));
                }
                Err(err) => {
                    store.warnings.push(err.to_string());
                }
            }
        }

        store
    }

    pub fn get_layer(&self, layer_id: u32) -> Option<Arc<MapGrid>> {
        self.layers.get(&layer_id).cloned()
    }

    pub fn layer_ids(&self) -> Vec<u32> {
        self.layers.keys().copied().collect()
    }
}

/// Match filenames like `T1.bmp`, `T2.BMP`, `t6.bmp`, `T12.png` -> `Some(layer_id)`.
fn parse_layer_filename(path: &Path) -> Option<u32> {
    let ext = path.extension()?.to_str()?;
    if !ext.eq_ignore_ascii_case("bmp") && !ext.eq_ignore_ascii_case("png") {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    let rest = stem.strip_prefix('T').or_else(|| stem.strip_prefix('t'))?;
    if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let id: u32 = rest.parse().ok()?;
    (id > 0).then_some(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_case_insensitive_layer_names() {
        assert_eq!(parse_layer_filename(Path::new("T1.bmp")), Some(1));
        assert_eq!(parse_layer_filename(Path::new("T6.BMP")), Some(6));
        assert_eq!(parse_layer_filename(Path::new("t12.png")), Some(12));
        assert_eq!(parse_layer_filename(Path::new("T0.bmp")), None);
        assert_eq!(parse_layer_filename(Path::new("map2.dat")), None);
    }

    #[test]
    fn real_t4_bmp_matches_map2_dat_exact_bytes() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("maps");
        let t4_path = base.join("T4.BMP");
        let m2_path = base.join("map2.dat");
        if !t4_path.exists() || !m2_path.exists() {
            return;
        }
        let bmp = MapGrid::load_image(&t4_path, Some(4)).expect("load T4.BMP");
        let dat = MapGrid::load_binary_grid(&m2_path, None).expect("load map2.dat");
        assert_eq!(bmp.width, 1920);
        assert_eq!(bmp.height, 1080);
        assert_eq!(bmp.cells, dat.cells);
    }

    #[test]
    fn real_map3_dat_and_amap_load_cleanly() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("maps");
        let m3_path = base.join("map3.dat");
        let amap_path = base.join("map3.amap");
        if !m3_path.exists() || !amap_path.exists() {
            return;
        }
        let m3 = MapGrid::load_binary_grid(&m3_path, None).expect("load map3.dat");
        assert_eq!((m3.width, m3.height), (1920, 1080));
        let amap = MapGrid::load_binary_grid(&amap_path, None).expect("load map3.amap");
        assert_eq!((amap.width, amap.height), (397, 330));
    }
}
