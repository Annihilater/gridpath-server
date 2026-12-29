use std::cell::RefCell;
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use chrono::Local;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use crate::astar::{
    AStarScratch, CandidateEval, HeuristicMode, NearestSelection, SearchOptions, find_path,
    select_nearest_target,
};
use crate::capture::CaptureRecorder;
use crate::map::{MapStore, Point};
use crate::protocol::{
    HealthResponse, JsonNearestRequest, JsonPathRequest, JsonPathResponse, MAX_CANDIDATE_TARGETS,
    parse_legacy_body,
};

const MAX_LOG_ENTRIES: usize = 2000;

thread_local! {
    static WORKER_SCRATCH: RefCell<AStarScratch> = RefCell::new(AStarScratch::new());
}

/// One UI-visible HTTP request log entry.
#[derive(Debug, Clone)]
pub struct RequestLogEntry {
    pub id: u64,
    pub timestamp: String,
    pub remote_addr: String,
    pub endpoint: String,
    pub layer: Option<u32>,
    pub summary: String,
    pub response: String,
    pub steps: Option<usize>,
    pub elapsed_us: u64,
    pub ok: bool,
}

/// Snapshot of the most recent HTTP pathfinding query for live canvas visualization.
#[derive(Debug, Clone)]
pub struct VisualHttpEvent {
    pub seq: u64,
    pub layer: u32,
    pub start: Point,
    pub selection: NearestSelection,
    pub raw_summary: String,
}

/// Lock-free request throughput counters.
#[derive(Debug, Default)]
pub struct ServerStats {
    pub total_requests: AtomicU64,
    pub ok_requests: AtomicU64,
    pub error_requests: AtomicU64,
    pub total_elapsed_us: AtomicU64,
}

impl ServerStats {
    pub fn record(&self, ok: bool, elapsed_us: u64) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        if ok {
            self.ok_requests.fetch_add(1, Ordering::Relaxed);
        } else {
            self.error_requests.fetch_add(1, Ordering::Relaxed);
        }
        self.total_elapsed_us
            .fetch_add(elapsed_us, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> (u64, u64, u64, f64) {
        let total = self.total_requests.load(Ordering::Relaxed);
        let ok = self.ok_requests.load(Ordering::Relaxed);
        let err = self.error_requests.load(Ordering::Relaxed);
        let us = self.total_elapsed_us.load(Ordering::Relaxed);
        let avg_ms = if total > 0 {
            (us as f64) / (total as f64) / 1000.0
        } else {
            0.0
        };
        (total, ok, err, avg_ms)
    }

    pub fn reset(&self) {
        self.total_requests.store(0, Ordering::Relaxed);
        self.ok_requests.store(0, Ordering::Relaxed);
        self.error_requests.store(0, Ordering::Relaxed);
        self.total_elapsed_us.store(0, Ordering::Relaxed);
    }
}

/// Shared state passed to all Axum handlers and inspected by the GUI.
#[derive(Clone)]
pub struct SharedServerState {
    pub maps: Arc<RwLock<MapStore>>,
    pub search_options: Arc<RwLock<SearchOptions>>,
    pub capture: Arc<CaptureRecorder>,
    pub logs: Arc<Mutex<VecDeque<RequestLogEntry>>>,
    pub stats: Arc<ServerStats>,
    pub latest_visual: Arc<Mutex<Option<VisualHttpEvent>>>,
    pub sync_visual: Arc<AtomicBool>,
    next_log_id: Arc<AtomicU64>,
}

impl SharedServerState {
    pub fn new(
        maps: MapStore,
        search_options: SearchOptions,
        capture_enabled: bool,
        capture_path: PathBuf,
        sync_visual: bool,
    ) -> Self {
        Self {
            maps: Arc::new(RwLock::new(maps)),
            search_options: Arc::new(RwLock::new(search_options)),
            capture: Arc::new(CaptureRecorder::new(capture_enabled, capture_path)),
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(256))),
            stats: Arc::new(ServerStats::default()),
            latest_visual: Arc::new(Mutex::new(None)),
            sync_visual: Arc::new(AtomicBool::new(sync_visual)),
            next_log_id: Arc::new(AtomicU64::new(1)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_log(
        &self,
        remote_addr: String,
        endpoint: String,
        layer: Option<u32>,
        summary: String,
        response: String,
        steps: Option<usize>,
        elapsed_us: u64,
        ok: bool,
    ) {
        let id = self.next_log_id.fetch_add(1, Ordering::Relaxed);
        let entry = RequestLogEntry {
            id,
            timestamp: Local::now().format("%H:%M:%S%.3f").to_string(),
            remote_addr,
            endpoint,
            layer,
            summary,
            response,
            steps,
            elapsed_us,
            ok,
        };
        if let Ok(mut logs) = self.logs.lock() {
            if logs.len() >= MAX_LOG_ENTRIES {
                logs.pop_front();
            }
            logs.push_back(entry);
        }
    }

    pub fn clear_logs(&self) {
        if let Ok(mut logs) = self.logs.lock() {
            logs.clear();
        }
    }

    pub fn logs_snapshot(&self) -> Vec<RequestLogEntry> {
        self.logs
            .lock()
            .map(|l| l.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn set_visual_event(
        &self,
        layer: u32,
        start: Point,
        selection: NearestSelection,
        raw: String,
    ) {
        let seq = self.next_log_id.load(Ordering::Relaxed);
        if let Ok(mut guard) = self.latest_visual.lock() {
            *guard = Some(VisualHttpEvent {
                seq,
                layer,
                start,
                selection,
                raw_summary: raw,
            });
        }
    }

    pub fn replace_maps(&self, store: MapStore) {
        if let Ok(mut guard) = self.maps.write() {
            *guard = store;
        }
    }

    pub fn set_search_options(&self, opts: SearchOptions) {
        if let Ok(mut guard) = self.search_options.write() {
            *guard = opts;
        }
    }

    pub fn current_options(&self) -> SearchOptions {
        self.search_options.read().map(|g| *g).unwrap_or_default()
    }
}

/// Build the Axum router serving both legacy `AA-...` POST and modern JSON endpoints.
pub fn build_router(state: SharedServerState) -> axum::Router {
    axum::Router::new()
        .route("/health", get(handle_health))
        .route("/api/path", post(handle_json_path))
        .route("/api/nearest", post(handle_json_nearest))
        .fallback(handle_legacy_fallback)
        .with_state(state)
}

async fn handle_health(State(state): State<SharedServerState>) -> Json<HealthResponse> {
    let (loaded_layers, map_dir) = state
        .maps
        .read()
        .map(|m| (m.layer_ids(), m.directory.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let opts = state.current_options();
    Json(HealthResponse {
        status: "ok",
        loaded_layers,
        map_dir,
        heuristic: opts.heuristic,
        early_stop_steps: opts.early_stop_steps,
    })
}

async fn handle_json_path(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(state): State<SharedServerState>,
    Json(req): Json<JsonPathRequest>,
) -> Response {
    let started = Instant::now();
    let grid = state.maps.read().ok().and_then(|m| m.get_layer(req.layer));
    let Some(grid) = grid else {
        let elapsed_us = started.elapsed().as_micros() as u64;
        state.stats.record(false, elapsed_us);
        state.push_log(
            addr.to_string(),
            "POST /api/path".to_string(),
            Some(req.layer),
            format!("{:?} -> {:?}", req.start, req.end),
            "layer not loaded".to_string(),
            None,
            elapsed_us,
            false,
        );
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("layer {} not loaded", req.layer) })),
        )
            .into_response();
    };

    let opts = state.current_options();
    let heuristic: HeuristicMode = req.heuristic.unwrap_or(opts.heuristic);
    let max_expanded = opts.max_expanded_nodes;
    let start = Point::new(req.start[0], req.start[1]);
    let end = Point::new(req.end[0], req.end[1]);

    let result = tokio::task::spawn_blocking(move || {
        WORKER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            find_path(&grid, start, end, heuristic, max_expanded, &mut scratch)
        })
    })
    .await
    .ok()
    .flatten();

    let elapsed_us = started.elapsed().as_micros() as u64;
    let resp = match result {
        Some(pr) => {
            state.stats.record(true, elapsed_us);
            state.push_log(
                addr.to_string(),
                "POST /api/path".to_string(),
                Some(req.layer),
                format!("({},{}) -> ({},{})", start.x, start.y, end.x, end.y),
                format!("found ({} steps)", pr.steps),
                Some(pr.steps),
                elapsed_us,
                true,
            );
            JsonPathResponse {
                found: true,
                layer: req.layer,
                steps: pr.steps,
                total_cost: pr.total_cost,
                expanded_nodes: pr.expanded_nodes,
                elapsed_us: pr.elapsed_us,
                path: pr.path.into_iter().map(|p| [p.x, p.y]).collect(),
            }
        }
        None => {
            state.stats.record(true, elapsed_us);
            state.push_log(
                addr.to_string(),
                "POST /api/path".to_string(),
                Some(req.layer),
                format!("({},{}) -> ({},{})", start.x, start.y, end.x, end.y),
                "unreachable".to_string(),
                None,
                elapsed_us,
                true,
            );
            JsonPathResponse {
                found: false,
                layer: req.layer,
                steps: 0,
                total_cost: 0,
                expanded_nodes: 0,
                elapsed_us,
                path: Vec::new(),
            }
        }
    };

    Json(resp).into_response()
}

async fn handle_json_nearest(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(state): State<SharedServerState>,
    Json(req): Json<JsonNearestRequest>,
) -> Response {
    let started = Instant::now();
    if req.targets.is_empty() || req.targets.len() > MAX_CANDIDATE_TARGETS {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "targets must contain 1..=512 points" })),
        )
            .into_response();
    }
    let grid = state.maps.read().ok().and_then(|m| m.get_layer(req.layer));
    let Some(grid) = grid else {
        return (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": format!("layer {} not loaded", req.layer) })),
        )
            .into_response();
    };

    let mut opts = state.current_options();
    if let Some(h) = req.heuristic {
        opts.heuristic = h;
    }
    if req.early_stop_steps.is_some() {
        opts.early_stop_steps = req.early_stop_steps;
    }
    let start = Point::new(req.start[0], req.start[1]);
    let candidates: Vec<(String, Point)> = req
        .targets
        .iter()
        .map(|&[x, y]| (format!("{x},{y}"), Point::new(x, y)))
        .collect();
    let include_path = req.include_path || state.sync_visual.load(Ordering::Relaxed);

    let sel = tokio::task::spawn_blocking(move || {
        WORKER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            select_nearest_target(&grid, start, &candidates, opts, include_path, &mut scratch)
        })
    })
    .await;

    let elapsed_us = started.elapsed().as_micros() as u64;
    let Ok(mut selection) = sel else {
        state.stats.record(false, elapsed_us);
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };

    state.stats.record(true, elapsed_us);
    state.push_log(
        addr.to_string(),
        "POST /api/nearest".to_string(),
        Some(req.layer),
        format!(
            "({},{}) -> {} targets",
            start.x,
            start.y,
            selection.evaluations.len()
        ),
        selection
            .winner_label
            .clone()
            .unwrap_or_else(|| "none".to_string()),
        selection.winner_steps,
        elapsed_us,
        true,
    );

    if state.sync_visual.load(Ordering::Relaxed) {
        state.set_visual_event(
            req.layer,
            start,
            selection.clone(),
            format!("JSON nearest ({} targets)", selection.evaluations.len()),
        );
    }
    if !req.include_path {
        selection.winner_path = None;
    }
    Json(selection).into_response()
}

/// Legacy compatible POST endpoint: accepts POST to `/` (or any path) with body
/// `AA-<layer>-<sx>-<sy>-<x1,y1>|<x2,y2>...` and returns UTF-8 plain text `<win_x>,<win_y>` or `""`.
async fn handle_legacy_fallback(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(state): State<SharedServerState>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let started = Instant::now();
    let header_pairs: Vec<(String, String)> = headers
        .iter()
        .map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string()))
        .collect();

    if method != Method::POST {
        let elapsed_us = started.elapsed().as_micros() as u64;
        state.stats.record(false, elapsed_us);
        state.capture.record(
            &addr.to_string(),
            method.as_str(),
            &uri.to_string(),
            header_pairs,
            &body,
            200,
            "",
            elapsed_us,
        );
        state.push_log(
            addr.to_string(),
            format!("{method} {uri}"),
            None,
            "非 POST 请求".to_string(),
            String::new(),
            None,
            elapsed_us,
            false,
        );
        return plain_utf8_ok("");
    }

    let query = match parse_legacy_body(&body) {
        Ok(q) => q,
        Err(err) => {
            let elapsed_us = started.elapsed().as_micros() as u64;
            state.stats.record(false, elapsed_us);
            state.capture.record(
                &addr.to_string(),
                method.as_str(),
                &uri.to_string(),
                header_pairs,
                &body,
                200,
                "",
                elapsed_us,
            );
            state.push_log(
                addr.to_string(),
                format!("POST {uri}"),
                None,
                format!("解析失败: {err}"),
                String::new(),
                None,
                elapsed_us,
                false,
            );
            return plain_utf8_ok("");
        }
    };

    let grid = state
        .maps
        .read()
        .ok()
        .and_then(|m| m.get_layer(query.layer));
    let Some(grid) = grid else {
        let elapsed_us = started.elapsed().as_micros() as u64;
        state.stats.record(false, elapsed_us);
        state.capture.record(
            &addr.to_string(),
            method.as_str(),
            &uri.to_string(),
            header_pairs,
            &body,
            200,
            "",
            elapsed_us,
        );
        state.push_log(
            addr.to_string(),
            format!("POST {uri}"),
            Some(query.layer),
            format!("层 T{}.BMP 未加载", query.layer),
            String::new(),
            None,
            elapsed_us,
            false,
        );
        return plain_utf8_ok("");
    };

    let opts = state.current_options();
    let sync_visual = state.sync_visual.load(Ordering::Relaxed);
    let start = query.start;
    let targets = query.targets;
    let target_count = targets.len();

    let sel_res = tokio::task::spawn_blocking(move || {
        WORKER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            select_nearest_target(&grid, start, &targets, opts, sync_visual, &mut scratch)
        })
    })
    .await;

    let elapsed_us = started.elapsed().as_micros() as u64;
    let Ok(selection) = sel_res else {
        state.stats.record(false, elapsed_us);
        return plain_utf8_ok("");
    };

    let response_body = selection.winner_label.clone().unwrap_or_default();
    let ok = selection.winner_label.is_some();
    state.stats.record(ok, elapsed_us);

    state.capture.record(
        &addr.to_string(),
        method.as_str(),
        &uri.to_string(),
        header_pairs,
        &body,
        200,
        &response_body,
        elapsed_us,
    );

    let early_tag = if selection.early_stopped {
        " [<=50早停]"
    } else {
        ""
    };
    state.push_log(
        addr.to_string(),
        format!("POST {uri}"),
        Some(query.layer),
        format!(
            "起点({},{}) / {}候选{}",
            start.x, start.y, target_count, early_tag
        ),
        if response_body.is_empty() {
            "(无可达目标)".to_string()
        } else {
            response_body.clone()
        },
        selection.winner_steps,
        elapsed_us,
        ok,
    );

    if sync_visual {
        state.set_visual_event(
            query.layer,
            start,
            selection,
            String::from_utf8_lossy(&body).trim().to_string(),
        );
    }

    plain_utf8_ok(&response_body)
}

fn plain_utf8_ok(body: &str) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        body.to_string(),
    )
        .into_response()
}

/// Manages starting and gracefully stopping the Axum HTTP server from the GUI or CLI.
pub struct ServerController {
    runtime: Arc<tokio::runtime::Runtime>,
    state: SharedServerState,
    running_addr: Option<SocketAddr>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
}

impl ServerController {
    pub fn new(runtime: Arc<tokio::runtime::Runtime>, state: SharedServerState) -> Self {
        Self {
            runtime,
            state,
            running_addr: None,
            shutdown_tx: None,
            join_handle: None,
        }
    }

    pub fn state(&self) -> &SharedServerState {
        &self.state
    }

    pub fn running_addr(&self) -> Option<SocketAddr> {
        self.running_addr
    }

    pub fn is_running(&self) -> bool {
        self.running_addr.is_some()
    }

    /// Bind and launch the HTTP server on `bind_addr:port`.
    pub fn start(&mut self, bind_addr: &str, port: u16) -> Result<SocketAddr, String> {
        if self.is_running() {
            return Err("服务已在运行中".to_string());
        }
        let target = format!("{}:{}", bind_addr.trim(), port);
        let listener = self
            .runtime
            .block_on(TcpListener::bind(&target))
            .map_err(|err| format!("端口绑定失败 ({target}): {err}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|err| format!("获取监听地址失败: {err}"))?;

        let (tx, rx) = oneshot::channel::<()>();
        let router = build_router(self.state.clone());

        let handle = self.runtime.spawn(async move {
            let service = router.into_make_service_with_connect_info::<SocketAddr>();
            let _ = axum::serve(listener, service)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
        });

        self.running_addr = Some(local_addr);
        self.shutdown_tx = Some(tx);
        self.join_handle = Some(handle);
        Ok(local_addr)
    }

    /// Gracefully stop the HTTP server and release the listening socket immediately.
    pub fn stop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            self.runtime.block_on(async move {
                let _ = tokio::time::timeout(std::time::Duration::from_secs(2), handle).await;
            });
        }
        self.running_addr = None;
    }

    /// Execute one local dry-run of a legacy `AA-...` payload directly through the same engine.
    pub fn run_local_legacy_test(
        &self,
        payload: &str,
    ) -> Result<(u32, Point, NearestSelection), String> {
        let query = parse_legacy_body(payload.as_bytes()).map_err(|e| e.to_string())?;
        let grid = self
            .state
            .maps
            .read()
            .ok()
            .and_then(|m| m.get_layer(query.layer))
            .ok_or_else(|| format!("地图层 T{}.BMP 未加载", query.layer))?;
        let opts = self.state.current_options();
        let start = query.start;
        let targets = query.targets;
        let selection = WORKER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            select_nearest_target(&grid, start, &targets, opts, true, &mut scratch)
        });
        Ok((query.layer, start, selection))
    }
}

impl Drop for ServerController {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Format candidate step evaluations for compact UI/log display.
pub fn format_eval_summary(evals: &[CandidateEval]) -> String {
    evals
        .iter()
        .map(|e| {
            if e.skipped {
                format!("{}:跳过", e.label)
            } else if let Some(s) = e.steps {
                format!("{}:{}步", e.label, s)
            } else {
                format!("{}:不可达", e.label)
            }
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff::http_post_plain;
    use crate::map::MapGrid;

    #[test]
    fn http_server_serves_legacy_and_health_end_to_end() {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("maps");
        if !base.join("T1.bmp").exists() {
            return;
        }
        let store = MapStore::load_directory(&base);
        assert!(store.layers.contains_key(&1));

        let rt = Arc::new(tokio::runtime::Runtime::new().expect("tokio runtime"));
        let state = SharedServerState::new(
            store,
            SearchOptions::default(),
            false,
            PathBuf::from("test_capture.jsonl"),
            false,
        );
        let mut ctrl = ServerController::new(rt.clone(), state);
        let addr = ctrl.start("127.0.0.1", 0).expect("bind ephemeral port");

        // Test 1: real legacy AA POST on T1.bmp
        let body = "AA-1-700-540-1200,540|760,540|10,10";
        let (status, resp, _) = rt
            .block_on(http_post_plain(&format!("http://{addr}/"), body))
            .expect("http post");
        assert_eq!(status, 200);
        // 760,540 is 60 steps away vs 1200,540 (~500 steps) and 10,10 (obstacle/unreachable)
        assert_eq!(resp, "760,540");

        // Test 2: invalid command returns 200 empty string
        let (status2, resp2, _) = rt
            .block_on(http_post_plain(&format!("http://{addr}/"), "BAD-1-1-1-2,2"))
            .expect("http post invalid");
        assert_eq!(status2, 200);
        assert_eq!(resp2, "");

        // Test 3: all unreachable returns 200 empty string cleanly
        let (status3, resp3, _) = rt
            .block_on(http_post_plain(
                &format!("http://{addr}/"),
                "AA-1-700-540-5,5|10,10",
            ))
            .expect("http post unreachable");
        assert_eq!(status3, 200);
        assert_eq!(resp3, "");

        ctrl.stop();
        assert!(!ctrl.is_running());

        // Sanity check MapGrid unused import prevention
        let _ = std::any::type_name::<MapGrid>();
    }

    #[test]
    fn http_server_serves_synthetic_grid_without_external_maps() {
        let mut cells = vec![0u8; 20 * 20];
        // Vertical wall at x=5, y=0..=14
        for y in 0..=14 {
            cells[y * 20 + 5] = 255;
        }
        let grid = MapGrid::from_cells(20, 20, cells, "synthetic", Some(1)).expect("grid");
        let mut store = MapStore::default();
        store.layers.insert(1, Arc::new(grid));

        let rt = Arc::new(tokio::runtime::Runtime::new().expect("tokio runtime"));
        let state = SharedServerState::new(
            store,
            SearchOptions {
                early_stop_steps: None,
                ..SearchOptions::default()
            },
            false,
            PathBuf::from("unused.jsonl"),
            false,
        );
        let mut ctrl = ServerController::new(rt.clone(), state);
        let addr = ctrl.start("127.0.0.1", 0).expect("bind ephemeral port");

        // Start (2,2): candidate (7,2) is across the wall (~28 steps), candidate (2,12) is straight down (10 steps)
        let (status, body, _) = rt
            .block_on(http_post_plain(
                &format!("http://{addr}/"),
                "AA-1-2-2-7,2|2,12|5,5",
            ))
            .expect("http post");
        assert_eq!(status, 200);
        assert_eq!(body, "2,12");

        ctrl.stop();
    }
}
