use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::map::{MapGrid, OBSTACLE_CELL, Point};

/// 8-directional neighbor offsets: W, NW, N, NE, E, SE, S, SW.
const DIRS: [(i32, i32, u32); 8] = [
    (-1, 0, 10),  // 0: W  (cardinal)
    (-1, -1, 14), // 1: NW (diagonal)
    (0, -1, 10),  // 2: N  (cardinal)
    (1, -1, 14),  // 3: NE (diagonal)
    (1, 0, 10),   // 4: E  (cardinal)
    (1, 1, 14),   // 5: SE (diagonal)
    (0, 1, 10),   // 6: S  (cardinal)
    (-1, 1, 14),  // 7: SW (diagonal)
];

/// Heuristic function used by A*.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeuristicMode {
    /// Scaled Manhattan heuristic: `(|dx| + |dy|) * 10` (fast weighted 8-dir search).
    #[serde(alias = "astart_compat")]
    Manhattan,
    /// Strictly admissible 8-directional octile heuristic: `10 * max(|dx|, |dy|) + 4 * min(|dx|, |dy|)`.
    Octile,
}

impl HeuristicMode {
    #[inline]
    pub fn estimate(self, ax: i32, ay: i32, bx: i32, by: i32) -> u32 {
        let dx = ax.abs_diff(bx);
        let dy = ay.abs_diff(by);
        match self {
            Self::Manhattan => dx.saturating_add(dy).saturating_mul(10),
            Self::Octile => {
                let (min_d, max_d) = if dx < dy { (dx, dy) } else { (dy, dx) };
                max_d
                    .saturating_mul(10)
                    .saturating_add(min_d.saturating_mul(4))
            }
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Manhattan => "Manhattan × 10（兼容模式）",
            Self::Octile => "Octile（标准八方向）",
        }
    }
}

/// Configurable search options for single-path and multi-target selection.
#[derive(Debug, Clone, Copy)]
pub struct SearchOptions {
    pub heuristic: HeuristicMode,
    /// Stop checking remaining candidate targets once a reachable candidate within
    /// `1..=limit` steps is found (set `None` for exhaustive minimum).
    pub early_stop_steps: Option<usize>,
    /// Upper bound on expanded nodes per search to prevent unbounded work.
    pub max_expanded_nodes: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            heuristic: HeuristicMode::Manhattan,
            early_stop_steps: Some(50),
            max_expanded_nodes: 2_500_000,
        }
    }
}

/// Reusable O(1)-reset workspace for A* searches (eliminates 49 MB per-call zero-fill).
#[derive(Debug, Default)]
pub struct AStarScratch {
    generation: u32,
    stamps: Vec<u32>,
    closed_stamps: Vec<u32>,
    g_score: Vec<u32>,
    parent: Vec<u32>,
    open: BinaryHeap<Reverse<(u32, u32)>>,
}

impl AStarScratch {
    pub fn new() -> Self {
        Self::default()
    }

    fn prepare(&mut self, cell_count: usize) {
        if self.stamps.len() < cell_count {
            self.stamps.resize(cell_count, 0);
            self.closed_stamps.resize(cell_count, 0);
            self.g_score.resize(cell_count, 0);
            self.parent.resize(cell_count, u32::MAX);
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamps.fill(0);
            self.closed_stamps.fill(0);
            self.generation = 1;
        }
        self.open.clear();
    }
}

/// Result of a single A* path search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathResult {
    /// Full sequence of grid coordinates from `start` to `end` (inclusive).
    pub path: Vec<Point>,
    /// Number of steps taken (`path.len().saturating_sub(1)`).
    pub steps: usize,
    /// Accumulated movement cost (10 cardinal, 14 diagonal, + terrain height delta).
    pub total_cost: u32,
    /// Number of nodes popped from the open set.
    pub expanded_nodes: usize,
    /// Wall-clock duration of this search in microseconds.
    pub elapsed_us: u64,
}

/// Per-candidate evaluation outcome when selecting the nearest target.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateEval {
    pub index: usize,
    pub label: String,
    pub target: Point,
    pub steps: Option<usize>,
    pub elapsed_us: u64,
    pub skipped: bool,
}

/// Result of multi-target shortest-step selection (corresponding to `A星aa` + `取数组最小值`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NearestSelection {
    pub winner_index: Option<usize>,
    pub winner_label: Option<String>,
    pub winner_target: Option<Point>,
    pub winner_steps: Option<usize>,
    pub winner_path: Option<Vec<Point>>,
    pub early_stopped: bool,
    pub total_elapsed_us: u64,
    pub evaluations: Vec<CandidateEval>,
}

/// Compute an 8-directional A* path with strict no-corner-cutting:
/// - `grid[idx] == 255` is impassable.
/// - Diagonal movement `(dx, dy)` requires both `(x + dx, y)` and `(x, y + dy)` to be walkable.
/// - Step cost is `10` (cardinal) or `14` (diagonal) plus `|grid[cur] - grid[next]|`.
pub fn find_path(
    grid: &MapGrid,
    start: Point,
    end: Point,
    heuristic: HeuristicMode,
    max_expanded_nodes: usize,
    scratch: &mut AStarScratch,
) -> Option<PathResult> {
    let started = Instant::now();

    let start_idx = grid.index(start.x, start.y)?;
    let end_idx = grid.index(end.x, end.y)?;
    if grid.cells[start_idx] == OBSTACLE_CELL || grid.cells[end_idx] == OBSTACLE_CELL {
        return None;
    }

    if start_idx == end_idx {
        return Some(PathResult {
            path: vec![start],
            steps: 0,
            total_cost: 0,
            expanded_nodes: 0,
            elapsed_us: started.elapsed().as_micros() as u64,
        });
    }

    let width = grid.width as i32;
    let height = grid.height as i32;
    let width_usize = grid.width as usize;
    let cells = &grid.cells;

    scratch.prepare(cells.len());
    let stamp = scratch.generation;

    let start_u32 = start_idx as u32;
    let end_u32 = end_idx as u32;

    // Search backward from end toward start so the reconstructed parent chain runs start -> end directly.
    scratch.stamps[end_idx] = stamp;
    scratch.g_score[end_idx] = 0;
    scratch.parent[end_idx] = u32::MAX;
    let h0 = heuristic.estimate(end.x, end.y, start.x, start.y);
    scratch.open.push(Reverse((h0, end_u32)));

    let mut expanded_nodes = 0usize;

    while let Some(Reverse((_f, cur_u32))) = scratch.open.pop() {
        let cur_idx = cur_u32 as usize;
        if scratch.closed_stamps[cur_idx] == stamp {
            continue;
        }
        scratch.closed_stamps[cur_idx] = stamp;
        expanded_nodes += 1;

        if cur_u32 == start_u32 {
            let mut path = Vec::with_capacity(128);
            let mut cursor = start_u32;
            let guard_limit = cells.len();
            while cursor != u32::MAX && path.len() <= guard_limit {
                let c_idx = cursor as usize;
                let cx = (c_idx % width_usize) as i32;
                let cy = (c_idx / width_usize) as i32;
                path.push(Point::new(cx, cy));
                if cursor == end_u32 {
                    break;
                }
                cursor = scratch.parent[c_idx];
            }
            let steps = path.len().saturating_sub(1);
            return Some(PathResult {
                path,
                steps,
                total_cost: scratch.g_score[start_idx],
                expanded_nodes,
                elapsed_us: started.elapsed().as_micros() as u64,
            });
        }

        if expanded_nodes >= max_expanded_nodes {
            return None;
        }

        let cx = (cur_idx % width_usize) as i32;
        let cy = (cur_idx / width_usize) as i32;
        let cur_cell = cells[cur_idx];
        let cur_g = scratch.g_score[cur_idx];

        for &(dx, dy, base_cost) in &DIRS {
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < 0 || ny < 0 || nx >= width || ny >= height {
                continue;
            }
            let n_idx = (ny as usize) * width_usize + (nx as usize);
            let n_cell = cells[n_idx];
            if n_cell == OBSTACLE_CELL || scratch.closed_stamps[n_idx] == stamp {
                continue;
            }

            // Strict diagonal corner-cutting check: both orthogonal neighbors must be passable.
            if dx != 0 && dy != 0 {
                let adj1 = (cy as usize) * width_usize + (nx as usize);
                let adj2 = (ny as usize) * width_usize + (cx as usize);
                if cells[adj1] == OBSTACLE_CELL || cells[adj2] == OBSTACLE_CELL {
                    continue;
                }
            }

            let elev_delta = cur_cell.abs_diff(n_cell) as u32;
            let tentative_g = cur_g.saturating_add(base_cost).saturating_add(elev_delta);

            let seen = scratch.stamps[n_idx] == stamp;
            if !seen || tentative_g < scratch.g_score[n_idx] {
                scratch.stamps[n_idx] = stamp;
                scratch.g_score[n_idx] = tentative_g;
                scratch.parent[n_idx] = cur_u32;
                let f = tentative_g.saturating_add(heuristic.estimate(nx, ny, start.x, start.y));
                scratch.open.push(Reverse((f, n_idx as u32)));
            }
        }
    }

    None
}

/// Evaluate candidate targets from `start` and pick the one with the fewest A* steps:
/// - Evaluates targets sequentially;
/// - If `opts.early_stop_steps = Some(limit)` and `1 <= steps <= limit`, stops evaluating remaining targets;
/// - Tie-breaking uses strict `<` (first candidate wins on equal steps).
pub fn select_nearest_target(
    grid: &MapGrid,
    start: Point,
    candidates: &[(String, Point)],
    opts: SearchOptions,
    include_path: bool,
    scratch: &mut AStarScratch,
) -> NearestSelection {
    let started = Instant::now();
    let mut evaluations = Vec::with_capacity(candidates.len());

    let mut best_idx: Option<usize> = None;
    let mut best_steps: usize = usize::MAX;
    let mut best_path: Option<Vec<Point>> = None;
    let mut early_stopped = false;

    for (idx, (label, target)) in candidates.iter().enumerate() {
        if early_stopped {
            evaluations.push(CandidateEval {
                index: idx,
                label: label.clone(),
                target: *target,
                steps: None,
                elapsed_us: 0,
                skipped: true,
            });
            continue;
        }

        let res = find_path(
            grid,
            start,
            *target,
            opts.heuristic,
            opts.max_expanded_nodes,
            scratch,
        );

        match res {
            Some(pr) => {
                let steps = pr.steps;
                evaluations.push(CandidateEval {
                    index: idx,
                    label: label.clone(),
                    target: *target,
                    steps: Some(steps),
                    elapsed_us: pr.elapsed_us,
                    skipped: false,
                });

                // Strict `<` preserves the earliest candidate on equal step count.
                if steps < best_steps {
                    best_steps = steps;
                    best_idx = Some(idx);
                    if include_path {
                        best_path = Some(pr.path);
                    }
                }

                // Optional early-stop shortcut when a nearby target is found within threshold.
                if let Some(limit) = opts.early_stop_steps
                    && steps >= 1
                    && steps <= limit
                {
                    early_stopped = true;
                }
            }
            None => {
                evaluations.push(CandidateEval {
                    index: idx,
                    label: label.clone(),
                    target: *target,
                    steps: None,
                    elapsed_us: 0,
                    skipped: false,
                });
            }
        }
    }

    let (winner_label, winner_target, winner_steps) = match best_idx {
        Some(idx) => (
            Some(candidates[idx].0.clone()),
            Some(candidates[idx].1),
            Some(best_steps),
        ),
        None => (None, None, None),
    };

    NearestSelection {
        winner_index: best_idx,
        winner_label,
        winner_target,
        winner_steps,
        winner_path: best_path,
        early_stopped,
        total_elapsed_us: started.elapsed().as_micros() as u64,
        evaluations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::WALKABLE_CELL;

    fn make_grid(w: u32, h: u32, obstacles: &[(u32, u32)]) -> MapGrid {
        let mut cells = vec![WALKABLE_CELL; (w * h) as usize];
        for &(x, y) in obstacles {
            cells[(y * w + x) as usize] = OBSTACLE_CELL;
        }
        MapGrid::from_cells(w, h, cells, "test", None).expect("valid grid")
    }

    #[test]
    fn forbids_diagonal_corner_cutting() {
        // 3x3 grid with obstacles at (1,0) and (0,1): cannot jump diagonally (0,0) -> (1,1)
        let grid = make_grid(3, 3, &[(1, 0), (0, 1)]);
        let mut scratch = AStarScratch::new();
        let res = find_path(
            &grid,
            Point::new(0, 0),
            Point::new(1, 1),
            HeuristicMode::Manhattan,
            10_000,
            &mut scratch,
        );
        assert!(res.is_none());
    }

    #[test]
    fn allows_diagonal_when_both_orthogonals_open() {
        let grid = make_grid(5, 5, &[]);
        let mut scratch = AStarScratch::new();
        let res = find_path(
            &grid,
            Point::new(0, 0),
            Point::new(3, 3),
            HeuristicMode::Manhattan,
            10_000,
            &mut scratch,
        )
        .expect("path found");
        assert_eq!(res.steps, 3);
        assert_eq!(res.total_cost, 42);
        assert_eq!(res.path.first().copied(), Some(Point::new(0, 0)));
        assert_eq!(res.path.last().copied(), Some(Point::new(3, 3)));
    }

    #[test]
    fn routes_around_wall_and_picks_truly_closer_target() {
        // Wall splits x=2 from y=0..=5; opening at y=6
        let walls: Vec<(u32, u32)> = (0..=5).map(|y| (2, y)).collect();
        let grid = make_grid(10, 8, &walls);
        let mut scratch = AStarScratch::new();
        // Start at (1,1):
        // Candidate A (3,1) is straight-line distance 2, but behind wall (~12 steps)
        // Candidate B (1,5) is straight-line distance 4, no wall (4 steps)
        let candidates = vec![
            ("3,1".to_string(), Point::new(3, 1)),
            ("1,5".to_string(), Point::new(1, 5)),
        ];
        let sel = select_nearest_target(
            &grid,
            Point::new(1, 1),
            &candidates,
            SearchOptions {
                early_stop_steps: None,
                ..SearchOptions::default()
            },
            true,
            &mut scratch,
        );
        assert_eq!(sel.winner_label.as_deref(), Some("1,5"));
        assert_eq!(sel.winner_steps, Some(4));
    }

    #[test]
    fn tie_keeps_first_candidate_and_early_stop_works() {
        let grid = make_grid(20, 20, &[]);
        let mut scratch = AStarScratch::new();
        let candidates = vec![
            ("15,5".to_string(), Point::new(15, 5)), // 10 steps
            ("5,15".to_string(), Point::new(5, 15)), // 10 steps (tie)
            ("6,5".to_string(), Point::new(6, 5)),   // 1 step
        ];
        // Without early stop: candidate 2 (1 step) wins
        let exhaustive = select_nearest_target(
            &grid,
            Point::new(5, 5),
            &candidates,
            SearchOptions {
                early_stop_steps: None,
                ..SearchOptions::default()
            },
            false,
            &mut scratch,
        );
        assert_eq!(exhaustive.winner_label.as_deref(), Some("6,5"));
        assert!(!exhaustive.early_stopped);

        // With early stop <= 50: candidate 0 (10 steps) triggers immediate stop
        let compat = select_nearest_target(
            &grid,
            Point::new(5, 5),
            &candidates,
            SearchOptions {
                early_stop_steps: Some(50),
                ..SearchOptions::default()
            },
            false,
            &mut scratch,
        );
        assert_eq!(compat.winner_label.as_deref(), Some("15,5"));
        assert!(compat.early_stopped);
        assert!(compat.evaluations[1].skipped);
        assert!(compat.evaluations[2].skipped);

        // Tie test without early stop: first of two 10-step targets wins
        let tie_sel = select_nearest_target(
            &grid,
            Point::new(5, 5),
            &candidates[0..2],
            SearchOptions {
                early_stop_steps: None,
                ..SearchOptions::default()
            },
            false,
            &mut scratch,
        );
        assert_eq!(tie_sel.winner_label.as_deref(), Some("15,5"));
    }

    #[test]
    fn pathfinds_on_real_1920x1080_t1_bmp_quickly() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("maps/T1.bmp");
        if !path.exists() {
            return;
        }
        let grid = MapGrid::load_image(&path, Some(1)).expect("load T1.bmp");
        // Find two guaranteed walkable points far apart inside the diamond
        let start = Point::new(700, 540);
        let end = Point::new(1200, 540);
        assert!(grid.is_walkable(start.x, start.y));
        assert!(grid.is_walkable(end.x, end.y));

        let mut scratch = AStarScratch::new();
        let res = find_path(
            &grid,
            start,
            end,
            HeuristicMode::Manhattan,
            2_500_000,
            &mut scratch,
        )
        .expect("path across T1.bmp");
        assert!(res.steps >= 500);
        assert_eq!(res.path.first().copied(), Some(start));
        assert_eq!(res.path.last().copied(), Some(end));
        // Verify every step on the returned path is walkable and adjacent
        for win in res.path.windows(2) {
            let a = win[0];
            let b = win[1];
            assert!(grid.is_walkable(b.x, b.y));
            assert!((a.x - b.x).abs() <= 1 && (a.y - b.y).abs() <= 1);
            if a.x != b.x && a.y != b.y {
                assert!(grid.is_walkable(b.x, a.y));
                assert!(grid.is_walkable(a.x, b.y));
            }
        }
    }
}
