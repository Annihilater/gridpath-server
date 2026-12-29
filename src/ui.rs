use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, FontData, FontDefinitions, FontFamily, FontId,
    Layout, Margin, PointerButton, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextStyle,
    TextureHandle, TextureOptions, UiBuilder, Vec2,
};

use crate::astar::{
    AStarScratch, CandidateEval, HeuristicMode, PathResult, SearchOptions, find_path,
};
use crate::config::{AppConfig, detect_config_path, resolve_runtime_path};
use crate::diff::{DiffReport, generate_diff_cases, run_diff_suite};
use crate::map::{MapGrid, MapStore, Point};
use crate::server::{ServerController, SharedServerState, format_eval_summary};

// Official Catppuccin Mocha palette (catppuccin.com/palette & Omarchy Catppuccin theme)
const BG_CANVAS: Color32 = Color32::from_rgb(17, 17, 27); // Crust    #11111b
const BG_PANEL: Color32 = Color32::from_rgb(24, 24, 37); // Mantle   #181825
const BG_CARD: Color32 = Color32::from_rgb(30, 30, 46); // Base     #1e1e2e
const BG_INPUT: Color32 = Color32::from_rgb(17, 17, 27); // Crust    #11111b
const BG_BTN: Color32 = Color32::from_rgb(49, 50, 68); // Surface0 #313244
const BG_BTN_HOVER: Color32 = Color32::from_rgb(69, 71, 90); // Surface1 #45475a
const BG_HUD: Color32 = Color32::from_rgba_premultiplied(28, 28, 42, 235); // Base @ 92%

// Soft pastel borders & architectural hairlines
const BORDER_SUBTLE: Color32 = Color32::from_rgb(49, 50, 68); // Surface0 #313244
const BORDER_INPUT: Color32 = Color32::from_rgb(69, 71, 90); // Surface1 #45475a
const BORDER_HOVER: Color32 = Color32::from_rgb(88, 91, 112); // Surface2 #585b70
const CANVAS_DOT: Color32 = Color32::from_rgb(38, 39, 56); // Soft dot between Base & Surface0

// Soothing text hierarchy (zero harsh pure white)
const TEXT_PRIMARY: Color32 = Color32::from_rgb(205, 214, 244); // Text     #cdd6f4
const TEXT_SECONDARY: Color32 = Color32::from_rgb(166, 173, 200); // Subtext0 #a6adc8
const TEXT_MUTED: Color32 = Color32::from_rgb(108, 112, 134); // Overlay0 #6c7086
const TEXT_ON_ACCENT: Color32 = Color32::from_rgb(17, 17, 27); // Crust    #11111b

// Single primary accent (Catppuccin Mocha Blue #89b4fa) + semantic pastels
const ACCENT: Color32 = Color32::from_rgb(137, 180, 250); // Blue     #89b4fa
const ACCENT_HOVER: Color32 = Color32::from_rgb(180, 190, 254); // Lavender #b4befe
const ACCENT_SOFT: Color32 = Color32::from_rgba_premultiplied(22, 29, 40, 41); // Blue @ 16%
const PATH_CORE: Color32 = Color32::from_rgb(137, 180, 250); // Blue     #89b4fa
const PATH_GLOW: Color32 = Color32::from_rgba_premultiplied(33, 44, 61, 62); // Blue @ 24%

const GREEN: Color32 = Color32::from_rgb(166, 227, 161); // Green    #a6e3a1
const GREEN_BG: Color32 = Color32::from_rgb(30, 45, 42); // Soft Green over Base
const GREEN_BORDER: Color32 = Color32::from_rgb(66, 102, 82);

const RED: Color32 = Color32::from_rgb(243, 139, 168); // Red      #f38ba8
const RED_SOFT_TEXT: Color32 = Color32::from_rgb(243, 139, 168); // Red      #f38ba8
const RED_BG: Color32 = Color32::from_rgb(51, 32, 46); // Soft Red over Base
const RED_BORDER: Color32 = Color32::from_rgb(112, 66, 88);

const AMBER: Color32 = Color32::from_rgb(250, 179, 135); // Peach    #fab387

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoticeTone {
    Neutral,
    Success,
    Warning,
    Error,
}

struct TestOutput {
    winner: String,
    elapsed_ms: f64,
    detail: String,
    ok: bool,
    error: Option<String>,
}

enum DiffTaskState {
    Idle,
    Running,
    Done(DiffReport),
    Failed(String),
}

/// Cross-platform desktop application combining the HTTP pathfinding server,
/// interactive 1920x1080 map canvas, protocol tester, raw capture toggle, and diff verifier.
pub struct PathfinderApp {
    config_path: PathBuf,
    config: AppConfig,
    port_input: String,
    early_stop_enabled: bool,
    early_stop_limit_input: String,

    runtime: Arc<tokio::runtime::Runtime>,
    controller: ServerController,
    server_error: Option<String>,

    // Active map visualization state
    active_layer: Option<u32>,
    custom_grid: Option<Arc<MapGrid>>,
    cached_texture_key: Option<String>,
    map_texture: Option<TextureHandle>,

    // Canvas camera (image-space zoom + screen-space offset relative to fitted origin)
    zoom: f32,
    pan: Vec2,

    // Interactive pathfinding state
    scratch: AStarScratch,
    start_point: Option<Point>,
    end_point: Option<Point>,
    last_path: Option<PathResult>,
    candidate_evals: Vec<CandidateEval>,
    status_notice: Option<(String, NoticeTone)>,
    last_synced_http_seq: u64,

    // Quick legacy protocol tester
    test_payload: String,
    test_output: Option<TestOutput>,

    // Bottom log panel
    show_logs: bool,

    // Built-in differential verifier dialog
    show_diff_window: bool,
    diff_ref_url: String,
    diff_count_input: String,
    diff_state: Arc<Mutex<DiffTaskState>>,
}

impl PathfinderApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        install_system_cjk_font(&cc.egui_ctx);
        apply_studio_theme(&cc.egui_ctx);

        let config_path = detect_config_path();
        let config = AppConfig::load_or_default(&config_path);
        let map_dir = PathBuf::from(&config.map_dir);
        let store = MapStore::load_directory(&map_dir);
        let first_layer = store.layer_ids().into_iter().next();

        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("create tokio runtime"),
        );

        let opts = SearchOptions {
            heuristic: config.heuristic,
            early_stop_steps: config.early_stop_steps,
            ..SearchOptions::default()
        };
        let capture_path = resolve_runtime_path(&config.capture_path, &config_path);
        let state = SharedServerState::new(
            store,
            opts,
            config.capture_enabled,
            capture_path,
            config.sync_canvas_with_http,
        );
        let controller = ServerController::new(runtime.clone(), state);

        let port_input = config.port.to_string();
        let early_stop_enabled = config.early_stop_steps.is_some();
        let early_stop_limit_input = config.early_stop_steps.unwrap_or(50).to_string();

        Self {
            config_path,
            config,
            port_input,
            early_stop_enabled,
            early_stop_limit_input,
            runtime,
            controller,
            server_error: None,
            active_layer: first_layer,
            custom_grid: None,
            cached_texture_key: None,
            map_texture: None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            scratch: AStarScratch::new(),
            start_point: None,
            end_point: None,
            last_path: None,
            candidate_evals: Vec::new(),
            status_notice: None,
            last_synced_http_seq: 0,
            test_payload: "AA-1-700-540-1200,540|760,540|10,10".to_string(),
            test_output: None,
            show_logs: true,
            show_diff_window: false,
            diff_ref_url: "http://127.0.0.1:8081/".to_string(),
            diff_count_input: "100".to_string(),
            diff_state: Arc::new(Mutex::new(DiffTaskState::Idle)),
        }
    }

    fn set_notice(&mut self, text: impl Into<String>, tone: NoticeTone) {
        self.status_notice = Some((text.into(), tone));
    }

    fn current_grid(&self) -> Option<Arc<MapGrid>> {
        if let Some(grid) = &self.custom_grid {
            return Some(grid.clone());
        }
        let layer = self.active_layer?;
        self.controller
            .state()
            .maps
            .read()
            .ok()
            .and_then(|m| m.get_layer(layer))
    }

    fn sync_search_options(&mut self) {
        let early = if self.early_stop_enabled {
            let parsed = self.early_stop_limit_input.trim().parse::<usize>().ok();
            parsed.filter(|&v| v > 0).or(Some(50))
        } else {
            None
        };
        self.config.early_stop_steps = early;
        self.controller.state().set_search_options(SearchOptions {
            heuristic: self.config.heuristic,
            early_stop_steps: early,
            ..SearchOptions::default()
        });
    }

    fn reload_maps_from_config(&mut self) {
        let dir = PathBuf::from(self.config.map_dir.trim());
        let store = MapStore::load_directory(&dir);
        let layers = store.layer_ids();
        let loaded_count = layers.len();
        let warning_text = store.warnings.join("；");
        self.controller.state().replace_maps(store);
        self.custom_grid = None;
        if self.active_layer.is_none_or(|id| !layers.contains(&id)) {
            self.active_layer = layers.into_iter().next();
        }
        self.cached_texture_key = None;
        self.last_path = None;
        self.candidate_evals.clear();
        if !warning_text.is_empty() {
            self.set_notice(warning_text, NoticeTone::Warning);
        } else {
            self.set_notice(
                format!("已加载 {loaded_count} 个地图层"),
                NoticeTone::Neutral,
            );
        }
    }

    fn ensure_texture(&mut self, ctx: &egui::Context, grid: &MapGrid) {
        let key = format!(
            "{:?}:{}:{}x{}",
            grid.layer_id, grid.source_name, grid.width, grid.height
        );
        if self.cached_texture_key.as_deref() == Some(key.as_str()) && self.map_texture.is_some() {
            return;
        }
        let rgba = grid.to_rgba_preview();
        let image =
            ColorImage::from_rgba_unmultiplied([grid.width as usize, grid.height as usize], &rgba);
        let handle = ctx.load_texture(key.clone(), image, TextureOptions::NEAREST);
        self.map_texture = Some(handle);
        self.cached_texture_key = Some(key);
    }

    fn recompute_manual_path(&mut self) {
        let (Some(grid), Some(start), Some(end)) =
            (self.current_grid(), self.start_point, self.end_point)
        else {
            return;
        };
        self.candidate_evals.clear();
        let opts = self.controller.state().current_options();
        match find_path(
            &grid,
            start,
            end,
            opts.heuristic,
            opts.max_expanded_nodes,
            &mut self.scratch,
        ) {
            Some(pr) => {
                self.set_notice(
                    format!(
                        "{} 步 · 代价 {} · 扩展 {} 节点 · {:.2} ms",
                        pr.steps,
                        pr.total_cost,
                        pr.expanded_nodes,
                        (pr.elapsed_us as f64) / 1000.0
                    ),
                    NoticeTone::Success,
                );
                self.last_path = Some(pr);
            }
            None => {
                self.last_path = None;
                self.set_notice(
                    format!(
                        "不可达：({}, {}) → ({}, {})",
                        start.x, start.y, end.x, end.y
                    ),
                    NoticeTone::Warning,
                );
            }
        }
    }

    fn poll_latest_http_visual(&mut self) {
        if !self.config.sync_canvas_with_http {
            return;
        }
        let event = self
            .controller
            .state()
            .latest_visual
            .lock()
            .ok()
            .and_then(|g| g.clone());
        let Some(ev) = event else {
            return;
        };
        if ev.seq == self.last_synced_http_seq {
            return;
        }
        self.last_synced_http_seq = ev.seq;
        self.custom_grid = None;
        self.active_layer = Some(ev.layer);
        self.start_point = Some(ev.start);
        self.end_point = ev.selection.winner_target;
        self.candidate_evals = ev.selection.evaluations.clone();
        self.last_path = ev.selection.winner_path.map(|path| {
            let steps = path.len().saturating_sub(1);
            PathResult {
                path,
                steps,
                total_cost: 0,
                expanded_nodes: 0,
                elapsed_us: ev.selection.total_elapsed_us,
            }
        });
        let found = ev.selection.winner_label.is_some();
        self.set_notice(
            format!(
                "HTTP 同步 · T{} · 返回 {} · {:.2} ms",
                ev.layer,
                ev.selection.winner_label.as_deref().unwrap_or("无可达目标"),
                (ev.selection.total_elapsed_us as f64) / 1000.0
            ),
            if found {
                NoticeTone::Success
            } else {
                NoticeTone::Warning
            },
        );
    }

    fn fill_payload_from_canvas(&mut self) {
        let layer = self.active_layer.unwrap_or(1);
        match (self.start_point, self.end_point) {
            (Some(s), Some(e)) => {
                self.test_payload = format!("AA-{layer}-{}-{}-{},{}", s.x, s.y, e.x, e.y);
                self.set_notice(format!("已填入层 T{layer} 当前起终点"), NoticeTone::Neutral);
            }
            (Some(s), None) => {
                let existing_targets = self
                    .test_payload
                    .trim()
                    .splitn(5, '-')
                    .nth(4)
                    .filter(|t| !t.trim().is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("{},{}", s.x + 60, s.y));
                self.test_payload = format!("AA-{layer}-{}-{}-{existing_targets}", s.x, s.y);
                self.set_notice(format!("已填入层 T{layer} 当前起点"), NoticeTone::Neutral);
            }
            (None, _) => {
                let parts: Vec<&str> = self.test_payload.trim().splitn(5, '-').collect();
                if parts.len() == 5 && parts[0].eq_ignore_ascii_case("AA") {
                    self.test_payload =
                        format!("AA-{layer}-{}-{}-{}", parts[2], parts[3], parts[4]);
                } else {
                    self.test_payload = format!("AA-{layer}-700-540-1200,540|760,540|10,10");
                }
                self.set_notice(format!("已同步测试层号为 T{layer}"), NoticeTone::Neutral);
            }
        }
    }

    fn start_or_stop_server(&mut self) {
        if self.controller.is_running() {
            self.controller.stop();
            self.server_error = None;
            self.set_notice("HTTP 服务已停止", NoticeTone::Neutral);
            return;
        }
        match self.port_input.trim().parse::<u16>() {
            Ok(port) if port > 0 => {
                self.config.port = port;
                match self.controller.start(&self.config.bind_addr, port) {
                    Ok(addr) => {
                        self.server_error = None;
                        self.set_notice(
                            format!("服务已启动 · http://{addr}/"),
                            NoticeTone::Success,
                        );
                    }
                    Err(err) => {
                        self.server_error = Some(err);
                    }
                }
            }
            _ => {
                self.server_error = Some("端口需为 1–65535 之间的整数".to_string());
            }
        }
    }

    fn draw_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("control_panel")
            .resizable(false)
            .exact_width(316.0)
            .frame(
                egui::Frame::default()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(14, 14)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        // Brand header & live status pill
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("GridPath Server")
                                    .color(TEXT_PRIMARY)
                                    .strong()
                                    .size(16.0),
                            );
                            ui.label(
                                RichText::new(format!("v{}", env!("CARGO_PKG_VERSION")))
                                    .color(TEXT_MUTED)
                                    .size(11.0),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                status_pill(ui, self.controller.is_running());
                            });
                        });
                        ui.add_space(12.0);

                        // Card 1: HTTP Service
                        section_card(ui, |ui| {
                            ui.label(
                                RichText::new("HTTP 服务")
                                    .color(TEXT_PRIMARY)
                                    .strong()
                                    .size(13.0),
                            );
                            ui.add_space(8.0);

                            let is_running = self.controller.is_running();
                            let total_w = ui.available_width();
                            let gap = 8.0_f32;
                            let port_w = 88.0_f32;
                            let addr_w = (total_w - port_w - gap).max(110.0);

                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                ui.vertical(|ui| {
                                    ui.set_width(addr_w);
                                    ui.label(
                                        RichText::new("监听地址").size(11.5).color(TEXT_SECONDARY),
                                    );
                                    ui.add_space(3.0);
                                    ui.add_enabled_ui(!is_running, |ui| {
                                        ui.add_sized(
                                            Vec2::new(addr_w, 28.0),
                                            styled_singleline(
                                                &mut self.config.bind_addr,
                                                f32::INFINITY,
                                            ),
                                        );
                                    });
                                });
                                ui.vertical(|ui| {
                                    ui.set_width(port_w);
                                    ui.label(
                                        RichText::new("端口").size(11.5).color(TEXT_SECONDARY),
                                    );
                                    ui.add_space(3.0);
                                    ui.add_enabled_ui(!is_running, |ui| {
                                        ui.add_sized(
                                            Vec2::new(port_w, 28.0),
                                            styled_singleline(&mut self.port_input, f32::INFINITY),
                                        );
                                    });
                                });
                            });

                            ui.add_space(10.0);

                            let clicked = ui
                                .with_layout(Layout::top_down_justified(Align::Center), |ui| {
                                    if is_running {
                                        ui.add(
                                            egui::Button::new(
                                                RichText::new("停止服务")
                                                    .color(RED_SOFT_TEXT)
                                                    .strong()
                                                    .size(13.0),
                                            )
                                            .fill(RED_BG)
                                            .stroke(Stroke::new(1.0_f32, RED_BORDER))
                                            .corner_radius(CornerRadius::same(7))
                                            .min_size(Vec2::new(0.0, 34.0)),
                                        )
                                        .clicked()
                                    } else {
                                        ui.add(
                                            egui::Button::new(
                                                RichText::new("启动服务")
                                                    .color(TEXT_ON_ACCENT)
                                                    .strong()
                                                    .size(13.0),
                                            )
                                            .fill(ACCENT)
                                            .stroke(Stroke::NONE)
                                            .corner_radius(CornerRadius::same(8))
                                            .min_size(Vec2::new(0.0, 34.0)),
                                        )
                                        .clicked()
                                    }
                                })
                                .inner;
                            if clicked {
                                self.start_or_stop_server();
                            }

                            if let Some(addr) = self.controller.running_addr() {
                                let (total, ok, err, avg_ms) =
                                    self.controller.state().stats.snapshot();
                                ui.add_space(8.0);
                                recessed_box(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("http://{addr}/"))
                                                .monospace()
                                                .size(11.5)
                                                .color(PATH_CORE),
                                        );
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new(format!("{avg_ms:.2} ms"))
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(TEXT_MUTED),
                                                );
                                            },
                                        );
                                    });
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 12.0;
                                        stat_pair(ui, "请求", total, TEXT_PRIMARY);
                                        stat_pair(ui, "成功", ok, GREEN);
                                        stat_pair(
                                            ui,
                                            "异常",
                                            err,
                                            if err > 0 { AMBER } else { TEXT_MUTED },
                                        );
                                    });
                                });
                            }

                            if let Some(err) = &self.server_error {
                                ui.add_space(8.0);
                                egui::Frame::default()
                                    .fill(RED_BG)
                                    .stroke(Stroke::new(1.0_f32, RED_BORDER))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(9, 6))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(err).color(RED_SOFT_TEXT).size(11.5),
                                        );
                                    });
                            }
                        });

                        ui.add_space(10.0);

                        // Card 2: Maps & Layers
                        section_card(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("地图图层")
                                        .color(TEXT_PRIMARY)
                                        .strong()
                                        .size(13.0),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ghost_action(ui, "重载").clicked() {
                                        self.reload_maps_from_config();
                                    }
                                    ui.add_space(6.0);
                                    if ghost_action(ui, "打开单图").clicked()
                                        && let Some(file) = rfd::FileDialog::new()
                                            .add_filter(
                                                "地图文件",
                                                &["bmp", "BMP", "png", "dat", "cmap", "amap"],
                                            )
                                            .pick_file()
                                    {
                                        match MapGrid::load_auto(&file, None) {
                                            Ok(grid) => {
                                                self.set_notice(
                                                    format!(
                                                        "单图 {} ({}×{})",
                                                        grid.source_name, grid.width, grid.height
                                                    ),
                                                    NoticeTone::Neutral,
                                                );
                                                self.custom_grid = Some(Arc::new(grid));
                                                self.cached_texture_key = None;
                                                self.start_point = None;
                                                self.end_point = None;
                                                self.last_path = None;
                                                self.candidate_evals.clear();
                                                self.zoom = 1.0;
                                                self.pan = Vec2::ZERO;
                                            }
                                            Err(err) => {
                                                self.set_notice(
                                                    format!("加载单图失败: {err}"),
                                                    NoticeTone::Error,
                                                );
                                            }
                                        }
                                    }
                                });
                            });
                            ui.add_space(8.0);

                            let row_w = ui.available_width();
                            let browse_w = 54.0_f32;
                            let input_w = (row_w - browse_w - 6.0).max(120.0);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                let resp = ui.add_sized(
                                    Vec2::new(input_w, 28.0),
                                    styled_singleline(&mut self.config.map_dir, f32::INFINITY),
                                );
                                if resp.hovered() && !self.config.map_dir.is_empty() {
                                    resp.on_hover_text(&self.config.map_dir);
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("选择").size(12.0).color(TEXT_PRIMARY),
                                        )
                                        .fill(BG_BTN)
                                        .stroke(Stroke::new(1.0_f32, BORDER_INPUT))
                                        .corner_radius(CornerRadius::same(6))
                                        .min_size(Vec2::new(browse_w, 28.0)),
                                    )
                                    .clicked()
                                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                                {
                                    self.config.map_dir = dir.to_string_lossy().into_owned();
                                    self.reload_maps_from_config();
                                }
                            });

                            let loaded_layers = self
                                .controller
                                .state()
                                .maps
                                .read()
                                .map(|m| m.layer_ids())
                                .unwrap_or_default();

                            ui.add_space(8.0);
                            if loaded_layers.is_empty() {
                                recessed_box(ui, |ui| {
                                    ui.label(
                                        RichText::new("目录中未找到 T1.bmp～T6.BMP")
                                            .color(AMBER)
                                            .size(11.5),
                                    );
                                });
                            } else {
                                // Equal-width segmented layer selector (6 per row, zero orphan wrap for T1..T6)
                                egui::Frame::default()
                                    .fill(BG_INPUT)
                                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                    .corner_radius(CornerRadius::same(7))
                                    .inner_margin(Margin::same(3))
                                    .show(ui, |ui| {
                                        let cols = loaded_layers.len().clamp(1, 6);
                                        let gap = 3.0_f32;
                                        let seg_w = ((ui.available_width()
                                            - gap * ((cols - 1) as f32))
                                            / (cols as f32))
                                            .max(30.0);

                                        for chunk in loaded_layers.chunks(6) {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = gap;
                                                for &layer in chunk {
                                                    let selected = self.custom_grid.is_none()
                                                        && self.active_layer == Some(layer);
                                                    let btn = egui::Button::new(
                                                        RichText::new(format!("T{layer}"))
                                                            .size(12.0)
                                                            .strong()
                                                            .color(if selected {
                                                                TEXT_ON_ACCENT
                                                            } else {
                                                                TEXT_SECONDARY
                                                            }),
                                                    )
                                                    .fill(if selected {
                                                        ACCENT
                                                    } else {
                                                        Color32::TRANSPARENT
                                                    })
                                                    .stroke(Stroke::NONE)
                                                    .corner_radius(CornerRadius::same(5))
                                                    .min_size(Vec2::new(seg_w, 26.0));
                                                    if ui.add(btn).clicked() {
                                                        self.custom_grid = None;
                                                        self.active_layer = Some(layer);
                                                        self.cached_texture_key = None;
                                                        self.recompute_manual_path();
                                                    }
                                                }
                                            });
                                        }
                                    });
                            }
                        });

                        ui.add_space(10.0);

                        // Card 3: Algorithm & Capture
                        section_card(ui, |ui| {
                            ui.label(
                                RichText::new("寻路参数")
                                    .color(TEXT_PRIMARY)
                                    .strong()
                                    .size(13.0),
                            );
                            ui.add_space(8.0);

                            let mut changed = false;
                            let combo_w = ui.available_width();
                            egui::ComboBox::from_id_salt("heuristic_select")
                                .width(combo_w)
                                .selected_text(self.config.heuristic.label())
                                .show_ui(ui, |ui| {
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.config.heuristic,
                                            HeuristicMode::Manhattan,
                                            HeuristicMode::Manhattan.label(),
                                        )
                                        .changed();
                                    changed |= ui
                                        .selectable_value(
                                            &mut self.config.heuristic,
                                            HeuristicMode::Octile,
                                            HeuristicMode::Octile.label(),
                                        )
                                        .changed();
                                });

                            ui.add_space(8.0);

                            // Early stop toggle + numeric step threshold
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("早停步数上限")
                                        .size(12.5)
                                        .color(TEXT_SECONDARY),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if toggle_switch(ui, &mut self.early_stop_enabled).changed() {
                                        changed = true;
                                    }
                                    ui.add_space(6.0);
                                    ui.add_enabled_ui(self.early_stop_enabled, |ui| {
                                        if ui
                                            .add_sized(
                                                Vec2::new(56.0, 24.0),
                                                egui::TextEdit::singleline(
                                                    &mut self.early_stop_limit_input,
                                                )
                                                .desired_width(f32::INFINITY)
                                                .horizontal_align(Align::Center)
                                                .vertical_align(Align::Center)
                                                .margin(Margin::symmetric(6, 2)),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                    });
                                });
                            });
                            if changed {
                                self.sync_search_options();
                                self.recompute_manual_path();
                            }

                            ui.add_space(6.0);
                            if toggle_row(
                                ui,
                                "画布同步 HTTP 请求",
                                &mut self.config.sync_canvas_with_http,
                            ) {
                                self.controller
                                    .state()
                                    .sync_visual
                                    .store(self.config.sync_canvas_with_http, Ordering::Relaxed);
                            }

                            ui.add_space(6.0);
                            if toggle_row(
                                ui,
                                "录制原始请求 (JSONL)",
                                &mut self.config.capture_enabled,
                            ) {
                                let resolved = resolve_runtime_path(
                                    &self.config.capture_path,
                                    &self.config_path,
                                );
                                self.controller
                                    .state()
                                    .capture
                                    .set_enabled(self.config.capture_enabled, Some(resolved));
                            }

                            if self.config.capture_enabled {
                                let (_, path, count, err) =
                                    self.controller.state().capture.status();
                                ui.add_space(6.0);
                                recessed_box(ui, |ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "已录 {count} 条 → {}",
                                            path.display()
                                        ))
                                        .monospace()
                                        .size(11.0)
                                        .color(TEXT_MUTED),
                                    );
                                    if let Some(e) = err {
                                        ui.label(RichText::new(e).color(AMBER).size(11.0));
                                    }
                                });
                            }
                        });

                        ui.add_space(10.0);

                        // Card 4: Protocol Quick Tester
                        section_card(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("协议测试")
                                        .color(TEXT_PRIMARY)
                                        .strong()
                                        .size(13.0),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ghost_action(ui, "差分对拍").clicked() {
                                        self.show_diff_window = true;
                                    }
                                    ui.add_space(6.0);
                                    if ghost_action(ui, "填入当前").clicked() {
                                        self.fill_payload_from_canvas();
                                    }
                                });
                            });
                            ui.add_space(8.0);

                            let full_w = ui.available_width();
                            ui.add_sized(
                                Vec2::new(full_w, 50.0),
                                egui::TextEdit::multiline(&mut self.test_payload)
                                    .desired_rows(2)
                                    .desired_width(full_w)
                                    .margin(Margin::symmetric(8, 6))
                                    .font(TextStyle::Monospace),
                            );
                            ui.add_space(8.0);

                            let run_test_clicked = ui
                                .with_layout(Layout::top_down_justified(Align::Center), |ui| {
                                    ui.add(
                                        egui::Button::new(
                                            RichText::new("运行 AA 测试")
                                                .color(TEXT_PRIMARY)
                                                .strong()
                                                .size(12.5),
                                        )
                                        .fill(BG_BTN)
                                        .stroke(Stroke::new(1.0_f32, BORDER_INPUT))
                                        .corner_radius(CornerRadius::same(7))
                                        .min_size(Vec2::new(0.0, 32.0)),
                                    )
                                    .clicked()
                                })
                                .inner;
                            if run_test_clicked {
                                match self.controller.run_local_legacy_test(&self.test_payload) {
                                    Ok((layer, start, sel)) => {
                                        self.custom_grid = None;
                                        self.active_layer = Some(layer);
                                        self.start_point = Some(start);
                                        self.end_point = sel.winner_target;
                                        let found = sel.winner_label.is_some();
                                        let winner = sel
                                            .winner_label
                                            .clone()
                                            .unwrap_or_else(|| "(无可达目标)".to_string());
                                        let detail = format_eval_summary(&sel.evaluations);
                                        self.test_output = Some(TestOutput {
                                            winner: winner.clone(),
                                            elapsed_ms: (sel.total_elapsed_us as f64) / 1000.0,
                                            detail,
                                            ok: found,
                                            error: None,
                                        });
                                        self.controller.state().push_log(
                                            "本地测试".to_string(),
                                            "LOCAL AA".to_string(),
                                            Some(layer),
                                            format!(
                                                "起点({},{}) / {}候选",
                                                start.x,
                                                start.y,
                                                sel.evaluations.len()
                                            ),
                                            winner.clone(),
                                            sel.winner_steps,
                                            sel.total_elapsed_us,
                                            found,
                                        );
                                        self.candidate_evals = sel.evaluations;
                                        self.last_path = sel.winner_path.map(|path| {
                                            let steps = path.len().saturating_sub(1);
                                            PathResult {
                                                path,
                                                steps,
                                                total_cost: 0,
                                                expanded_nodes: 0,
                                                elapsed_us: sel.total_elapsed_us,
                                            }
                                        });
                                        self.set_notice(
                                            format!("AA 测试 → {winner}"),
                                            if found {
                                                NoticeTone::Success
                                            } else {
                                                NoticeTone::Warning
                                            },
                                        );
                                    }
                                    Err(err) => {
                                        self.controller.state().push_log(
                                            "本地测试".to_string(),
                                            "LOCAL AA".to_string(),
                                            None,
                                            format!("解析失败: {err}"),
                                            String::new(),
                                            None,
                                            0,
                                            false,
                                        );
                                        self.test_output = Some(TestOutput {
                                            winner: String::new(),
                                            elapsed_ms: 0.0,
                                            detail: String::new(),
                                            ok: false,
                                            error: Some(err.clone()),
                                        });
                                        self.set_notice(
                                            format!("测试失败: {err}"),
                                            NoticeTone::Error,
                                        );
                                    }
                                }
                            }

                            if let Some(out) = &self.test_output {
                                ui.add_space(8.0);
                                recessed_box(ui, |ui| {
                                    if let Some(err) = &out.error {
                                        ui.label(
                                            RichText::new(format!("错误：{err}"))
                                                .size(11.5)
                                                .color(RED_SOFT_TEXT),
                                        );
                                    } else {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new("返回").size(11.5).color(TEXT_MUTED),
                                            );
                                            ui.label(
                                                RichText::new(&out.winner)
                                                    .size(12.0)
                                                    .strong()
                                                    .color(if out.ok { PATH_CORE } else { AMBER }),
                                            );
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{:.2} ms",
                                                            out.elapsed_ms
                                                        ))
                                                        .size(11.0)
                                                        .color(TEXT_MUTED),
                                                    );
                                                },
                                            );
                                        });
                                        if !out.detail.is_empty() {
                                            ui.add_space(3.0);
                                            ui.label(
                                                RichText::new(&out.detail)
                                                    .size(11.5)
                                                    .color(TEXT_SECONDARY),
                                            );
                                        }
                                    }
                                });
                            }
                        });
                    });
            });
    }

    fn draw_bottom_logs(&mut self, ctx: &egui::Context) {
        if !self.show_logs {
            return;
        }
        let logs = self.controller.state().logs_snapshot();
        egui::TopBottomPanel::bottom("log_panel")
            .resizable(true)
            .default_height(152.0)
            .min_height(92.0)
            .max_height(360.0)
            .frame(
                egui::Frame::default()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(14, 10)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("实时请求日志")
                            .color(TEXT_PRIMARY)
                            .strong()
                            .size(13.0),
                    );
                    ui.add_space(4.0);
                    subtle_chip(ui, &format!("{} 条", logs.len()), TEXT_MUTED, BG_CARD);

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ghost_action(ui, "收起").clicked() {
                            self.show_logs = false;
                        }
                        ui.add_space(10.0);
                        if ghost_action(ui, "清空").clicked() {
                            self.controller.state().clear_logs();
                            self.controller.state().stats.reset();
                        }
                    });
                });
                ui.add_space(8.0);

                egui::Frame::default()
                    .fill(BG_INPUT)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .stick_to_bottom(true)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                if logs.is_empty() {
                                    ui.centered_and_justified(|ui| {
                                        ui.label(
                                            RichText::new("暂无请求记录")
                                                .color(TEXT_MUTED)
                                                .size(12.0),
                                        );
                                    });
                                    return;
                                }

                                for (idx, entry) in logs.iter().rev().take(200).rev().enumerate() {
                                    let row_bg = if idx % 2 == 1 {
                                        BG_CARD
                                    } else {
                                        Color32::TRANSPARENT
                                    };
                                    egui::Frame::default()
                                        .fill(row_bg)
                                        .corner_radius(CornerRadius::same(4))
                                        .inner_margin(Margin::symmetric(8, 4))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 7.0;
                                                let dot_color =
                                                    if entry.ok { GREEN } else { AMBER };
                                                status_dot(ui, dot_color, 3.2);
                                                ui.label(
                                                    RichText::new(&entry.timestamp)
                                                        .size(11.5)
                                                        .color(TEXT_MUTED),
                                                );
                                                if entry.remote_addr == "本地测试" {
                                                    subtle_chip(ui, "本地", TEXT_SECONDARY, BG_BTN);
                                                } else {
                                                    subtle_chip(ui, "HTTP", PATH_CORE, ACCENT_SOFT);
                                                }
                                                if let Some(layer) = entry.layer {
                                                    subtle_chip(
                                                        ui,
                                                        &format!("T{layer}"),
                                                        PATH_CORE,
                                                        ACCENT_SOFT,
                                                    );
                                                }
                                                ui.label(
                                                    RichText::new(&entry.summary)
                                                        .size(11.5)
                                                        .color(TEXT_SECONDARY),
                                                );
                                                if !entry.response.is_empty() {
                                                    ui.label(
                                                        RichText::new("→")
                                                            .size(11.5)
                                                            .color(TEXT_MUTED),
                                                    );
                                                    ui.label(
                                                        RichText::new(&entry.response)
                                                            .strong()
                                                            .size(11.5)
                                                            .color(if entry.ok {
                                                                TEXT_PRIMARY
                                                            } else {
                                                                AMBER
                                                            }),
                                                    );
                                                }
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        ui.spacing_mut().item_spacing.x = 10.0;
                                                        ui.allocate_ui_with_layout(
                                                            Vec2::new(62.0, 18.0),
                                                            Layout::right_to_left(Align::Center),
                                                            |ui| {
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "{:.2} ms",
                                                                        (entry.elapsed_us as f64)
                                                                            / 1000.0
                                                                    ))
                                                                    .size(11.5)
                                                                    .color(TEXT_MUTED),
                                                                );
                                                            },
                                                        );
                                                        if let Some(steps) = entry.steps {
                                                            ui.allocate_ui_with_layout(
                                                                Vec2::new(56.0, 18.0),
                                                                Layout::right_to_left(
                                                                    Align::Center,
                                                                ),
                                                                |ui| {
                                                                    ui.label(
                                                                        RichText::new(format!(
                                                                            "{steps} 步"
                                                                        ))
                                                                        .size(11.5)
                                                                        .color(TEXT_SECONDARY),
                                                                    );
                                                                },
                                                            );
                                                        }
                                                    },
                                                );
                                            });
                                        });
                                }
                            });
                    });
            });
    }

    fn draw_map_canvas(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::default()
                    .fill(BG_CANVAS)
                    .inner_margin(Margin::same(0)),
            )
            .show(ctx, |ui| {
                let grid = self.current_grid();

                // Clean top header bar above the canvas
                egui::Frame::default()
                    .fill(BG_PANEL)
                    .inner_margin(Margin::symmetric(16, 10))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if let Some(g) = &grid {
                                match g.layer_id {
                                    Some(id) => {
                                        subtle_chip(ui, &format!("T{id}"), PATH_CORE, ACCENT_SOFT);
                                    }
                                    None => {
                                        subtle_chip(ui, "单图", TEXT_SECONDARY, BG_CARD);
                                    }
                                }
                                ui.add_space(2.0);
                                ui.label(
                                    RichText::new(&g.source_name)
                                        .color(TEXT_PRIMARY)
                                        .strong()
                                        .size(13.5),
                                );
                                ui.label(
                                    RichText::new(format!("{} × {}", g.width, g.height))
                                        .size(12.0)
                                        .color(TEXT_MUTED),
                                );
                            } else {
                                ui.label(RichText::new("未加载地图").color(AMBER).strong());
                            }

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if !self.show_logs && ghost_action(ui, "展开日志").clicked() {
                                    self.show_logs = true;
                                }
                                if !self.show_logs {
                                    ui.add_space(10.0);
                                }
                                if ghost_action(ui, "清除标点").clicked() {
                                    self.start_point = None;
                                    self.end_point = None;
                                    self.last_path = None;
                                    self.candidate_evals.clear();
                                    self.status_notice = None;
                                }
                            });
                        });
                    });
                let bar_bottom = ui.cursor().min.y;
                let bar_rect = ui.max_rect();
                ui.painter().hline(
                    bar_rect.min.x..=bar_rect.max.x,
                    bar_bottom,
                    Stroke::new(1.0_f32, BORDER_SUBTLE),
                );

                let Some(grid) = grid else {
                    ui.centered_and_justified(|ui| {
                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new("尚未加载地图")
                                    .size(15.0)
                                    .strong()
                                    .color(TEXT_PRIMARY),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(
                                    "在左侧选择包含 T1.bmp～T6.BMP 的目录，或点击「打开单图」。",
                                )
                                .size(12.5)
                                .color(TEXT_MUTED),
                            );
                        });
                    });
                    return;
                };

                self.ensure_texture(ctx, &grid);

                // Framed canvas container with breathing margin
                egui::Frame::default()
                    .fill(BG_CANVAS)
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        let available = ui.available_size();
                        let (canvas_rect, response) = ui.allocate_exact_size(
                            available.max(Vec2::new(200.0, 200.0)),
                            Sense::click_and_drag(),
                        );

                        let painter = ui.painter_at(canvas_rect);

                        // Deep canvas viewport + crisp outer frame
                        painter.rect_filled(canvas_rect, CornerRadius::same(10), BG_CANVAS);

                        // Subtle architectural dot grid on viewport backdrop
                        draw_canvas_dot_grid(&painter, canvas_rect);

                        let img_w = grid.width as f32;
                        let img_h = grid.height as f32;
                        // Fit default 100% camera tightly around the playable walkable bounding box
                        // with generous breathing room so floating HUD pills never overlap the map.
                        let (fit_min_x, fit_min_y, fit_w, fit_h) = match grid.walkable_bounds() {
                            Some((x0, y0, x1, y1)) => (
                                x0 as f32,
                                y0 as f32,
                                ((x1 - x0) + 1).max(32) as f32,
                                ((y1 - y0) + 1).max(32) as f32,
                            ),
                            None => (0.0, 0.0, img_w, img_h),
                        };
                        let fit_center_px =
                            Vec2::new(fit_min_x + fit_w * 0.5, fit_min_y + fit_h * 0.5);
                        let pad_x = 44.0_f32;
                        let pad_y = 58.0_f32;
                        let base_scale = ((canvas_rect.width() - pad_x * 2.0).max(64.0) / fit_w)
                            .min((canvas_rect.height() - pad_y * 2.0).max(64.0) / fit_h)
                            .max(0.05);

                        // Interactive zoom-control HUD bounding rect (bottom-right)
                        let zoom_hud_size = Vec2::new(152.0, 30.0);
                        let zoom_hud_rect = Rect::from_min_size(
                            Pos2::new(
                                canvas_rect.max.x - zoom_hud_size.x - 12.0,
                                canvas_rect.max.y - zoom_hud_size.y - 12.0,
                            ),
                            zoom_hud_size,
                        );
                        let pointer_on_hud = ctx
                            .input(|i| i.pointer.hover_pos())
                            .is_some_and(|p| zoom_hud_rect.contains(p));

                        // Zoom towards mouse cursor
                        if response.hovered() && !pointer_on_hud {
                            let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
                            if scroll_y.abs() > 0.1 {
                                let factor = (1.0 + scroll_y * 0.0025).clamp(0.75, 1.35);
                                let new_zoom = (self.zoom * factor).clamp(0.4, 16.0);
                                if let Some(pointer) = ctx.input(|i| i.pointer.hover_pos()) {
                                    let old_scale = base_scale * self.zoom;
                                    let new_scale = base_scale * new_zoom;
                                    let center = canvas_rect.center() + self.pan;
                                    let rel = pointer - center;
                                    self.pan += rel * (1.0 - new_scale / old_scale);
                                }
                                self.zoom = new_zoom;
                            }
                        }

                        // Pan with middle mouse or Shift + primary drag
                        let shift_held = ctx.input(|i| i.modifiers.shift);
                        if !pointer_on_hud
                            && (response.dragged_by(PointerButton::Middle)
                                || (shift_held && response.dragged_by(PointerButton::Primary)))
                        {
                            self.pan += response.drag_delta();
                        }

                        let scale = base_scale * self.zoom;
                        let display_size = Vec2::new(img_w * scale, img_h * scale);
                        let focus_screen = canvas_rect.center() + self.pan;
                        let img_min = Pos2::new(
                            focus_screen.x - fit_center_px.x * scale,
                            focus_screen.y - fit_center_px.y * scale,
                        );
                        let img_rect = Rect::from_min_size(img_min, display_size);

                        let to_screen = |p: Point| -> Pos2 {
                            Pos2::new(
                                img_rect.min.x + (p.x as f32 + 0.5) * scale,
                                img_rect.min.y + (p.y as f32 + 0.5) * scale,
                            )
                        };
                        let to_grid = |pos: Pos2| -> Option<Point> {
                            if !img_rect.contains(pos) {
                                return None;
                            }
                            let gx = ((pos.x - img_rect.min.x) / scale).floor() as i32;
                            let gy = ((pos.y - img_rect.min.y) / scale).floor() as i32;
                            if grid.in_bounds(gx, gy) {
                                Some(Point::new(gx, gy))
                            } else {
                                None
                            }
                        };

                        // Draw map texture seamlessly over the architectural dot grid (no redundant inner box)
                        if let Some(tex) = &self.map_texture {
                            painter.image(
                                tex.id(),
                                img_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        }

                        // Handle left/right clicks (ignore clicks on floating HUD)
                        if !pointer_on_hud
                            && !shift_held
                            && response.clicked_by(PointerButton::Primary)
                            && let Some(pt) = response.interact_pointer_pos().and_then(to_grid)
                        {
                            if grid.is_walkable(pt.x, pt.y) {
                                self.start_point = Some(pt);
                                self.set_notice(
                                    format!("起点 ({}, {})", pt.x, pt.y),
                                    NoticeTone::Neutral,
                                );
                                self.recompute_manual_path();
                            } else {
                                self.set_notice(
                                    format!("({}, {}) 为障碍区", pt.x, pt.y),
                                    NoticeTone::Warning,
                                );
                            }
                        }
                        if !pointer_on_hud
                            && response.clicked_by(PointerButton::Secondary)
                            && let Some(pt) = response.interact_pointer_pos().and_then(to_grid)
                        {
                            if grid.is_walkable(pt.x, pt.y) {
                                self.end_point = Some(pt);
                                if self.start_point.is_some() {
                                    self.recompute_manual_path();
                                } else {
                                    self.set_notice(
                                        format!("终点 ({}, {}) · 左键设置起点", pt.x, pt.y),
                                        NoticeTone::Neutral,
                                    );
                                }
                            } else {
                                self.set_notice(
                                    format!("({}, {}) 为障碍区", pt.x, pt.y),
                                    NoticeTone::Warning,
                                );
                            }
                        }

                        // Draw A* path with soft glow under-stroke + crisp core line
                        if let Some(pr) = &self.last_path
                            && pr.path.len() >= 2
                        {
                            let stride = if pr.path.len() > 2500 && self.zoom < 1.5 {
                                2
                            } else {
                                1
                            };
                            let mut screen_pts: Vec<Pos2> = pr
                                .path
                                .iter()
                                .step_by(stride)
                                .map(|&p| to_screen(p))
                                .collect();
                            if let Some(&last) = pr.path.last() {
                                screen_pts.push(to_screen(last));
                            }
                            let core_w = (scale * 1.4).clamp(2.2, 4.2);
                            painter.add(egui::Shape::line(
                                screen_pts.clone(),
                                Stroke::new(core_w * 2.6, PATH_GLOW),
                            ));
                            painter.add(egui::Shape::line(
                                screen_pts,
                                Stroke::new(core_w, PATH_CORE),
                            ));
                        }

                        // Draw multi-target candidate markers with floating dark pill tags
                        for eval in &self.candidate_evals {
                            let pos = to_screen(eval.target);
                            let is_winner = self.end_point == Some(eval.target);
                            let color = if is_winner {
                                RED
                            } else if eval.steps.is_some() {
                                AMBER
                            } else {
                                TEXT_MUTED
                            };
                            painter.circle_stroke(pos, 6.0_f32, Stroke::new(1.8_f32, color));

                            let badge = if eval.skipped {
                                format!("#{} 跳过", eval.index + 1)
                            } else if let Some(s) = eval.steps {
                                format!("#{} {}步", eval.index + 1, s)
                            } else {
                                format!("#{} 不可达", eval.index + 1)
                            };
                            let galley =
                                painter.layout_no_wrap(badge, FontId::proportional(11.0), color);
                            let pad = Vec2::new(6.0, 3.0);
                            let tag_size = galley.size() + pad * 2.0;

                            // For the winning target, steer the badge away from the incoming path segment
                            let incoming_dir = if is_winner
                                && let Some(pr) = &self.last_path
                                && pr.path.len() >= 2
                            {
                                let back_idx = pr.path.len().saturating_sub(12);
                                let prev = to_screen(pr.path[back_idx]);
                                (prev - pos).normalized()
                            } else {
                                Vec2::ZERO
                            };

                            let prefer_left = incoming_dir.x > 0.25;
                            let prefer_below = incoming_dir.y < -0.35;
                            let mut tag_x = if prefer_left {
                                pos.x - tag_size.x - 12.0
                            } else {
                                pos.x + 12.0
                            };
                            let mut tag_y = if prefer_below {
                                pos.y + 10.0
                            } else {
                                pos.y - tag_size.y - 8.0
                            };

                            // Flip tag if it would clip near canvas edges
                            if tag_y < canvas_rect.min.y + 46.0 {
                                tag_y = pos.y + 10.0;
                            }
                            if tag_y + tag_size.y > canvas_rect.max.y - 46.0 {
                                tag_y = pos.y - tag_size.y - 8.0;
                            }
                            if tag_x < canvas_rect.min.x + 8.0 {
                                tag_x = pos.x + 12.0;
                            }
                            if tag_x + tag_size.x > canvas_rect.max.x - 8.0 {
                                tag_x = pos.x - tag_size.x - 12.0;
                            }
                            let tag_min = Pos2::new(
                                tag_x.clamp(
                                    canvas_rect.min.x + 8.0,
                                    (canvas_rect.max.x - tag_size.x - 8.0)
                                        .max(canvas_rect.min.x + 8.0),
                                ),
                                tag_y.clamp(
                                    canvas_rect.min.y + 8.0,
                                    (canvas_rect.max.y - tag_size.y - 8.0)
                                        .max(canvas_rect.min.y + 8.0),
                                ),
                            );
                            let tag_rect = Rect::from_min_size(tag_min, tag_size);
                            painter.rect_filled(tag_rect, CornerRadius::same(5), BG_HUD);
                            painter.rect_stroke(
                                tag_rect,
                                CornerRadius::same(5),
                                Stroke::new(1.0_f32, color.gamma_multiply(0.65)),
                                StrokeKind::Inside,
                            );
                            painter.galley(tag_rect.min + pad, galley, color);
                        }

                        // Draw crisp start (green) and end (red) pins with outer halo
                        if let Some(sp) = self.start_point {
                            draw_pin(&painter, to_screen(sp), GREEN);
                        }
                        if let Some(ep) = self.end_point {
                            draw_pin(&painter, to_screen(ep), RED);
                        }

                        // Floating top-center status notice pill (keeps top-left map corner unobstructed)
                        if let Some((text, tone)) = &self.status_notice {
                            let dot = match tone {
                                NoticeTone::Neutral => PATH_CORE,
                                NoticeTone::Success => GREEN,
                                NoticeTone::Warning => AMBER,
                                NoticeTone::Error => RED,
                            };
                            let text_color = match tone {
                                NoticeTone::Error => RED_SOFT_TEXT,
                                _ => TEXT_PRIMARY,
                            };
                            let galley = painter.layout_no_wrap(
                                text.clone(),
                                FontId::proportional(11.5),
                                text_color,
                            );
                            let pill_w = (galley.size().x + 32.0).min(canvas_rect.width() - 24.0);
                            let pill_h = 28.0_f32;
                            let pill_rect = Rect::from_min_size(
                                Pos2::new(
                                    canvas_rect.center().x - pill_w * 0.5,
                                    canvas_rect.min.y + 12.0,
                                ),
                                Vec2::new(pill_w, pill_h),
                            );
                            painter.rect_filled(pill_rect, CornerRadius::same(7), BG_HUD);
                            painter.rect_stroke(
                                pill_rect,
                                CornerRadius::same(7),
                                Stroke::new(1.0_f32, BORDER_INPUT),
                                StrokeKind::Inside,
                            );
                            painter.circle_filled(
                                Pos2::new(pill_rect.min.x + 12.0, pill_rect.center().y),
                                3.5_f32,
                                dot,
                            );
                            painter.galley(
                                Pos2::new(
                                    pill_rect.min.x + 22.0,
                                    pill_rect.center().y - galley.size().y * 0.5,
                                ),
                                galley,
                                text_color,
                            );
                        }

                        // Floating bottom-left coordinate / hint HUD pill (each part centered on midline)
                        let hover_info = response
                            .hover_pos()
                            .filter(|_| !pointer_on_hud)
                            .and_then(to_grid)
                            .map(|pt| {
                                let cell = grid.cell(pt.x, pt.y).unwrap_or(255);
                                (pt, cell)
                            });

                        let pill_h = 30.0_f32;
                        if let Some((pt, cell)) = hover_info {
                            let (dot_color, state_label, state_color) = match cell {
                                255 => (TEXT_MUTED, "障碍".to_string(), TEXT_SECONDARY),
                                0 => (GREEN, "可通行".to_string(), GREEN),
                                cost => (AMBER, format!("地形代价 {cost}"), AMBER),
                            };
                            let coord_galley = painter.layout_no_wrap(
                                format!("X {:>4}   Y {:>4}", pt.x, pt.y),
                                FontId::monospace(11.5),
                                TEXT_PRIMARY,
                            );
                            let state_galley = painter.layout_no_wrap(
                                state_label,
                                FontId::proportional(11.5),
                                state_color,
                            );
                            let pill_w = 12.0
                                + 7.0
                                + 8.0
                                + coord_galley.size().x
                                + 18.0
                                + state_galley.size().x
                                + 12.0;
                            let pill_rect = Rect::from_min_size(
                                Pos2::new(
                                    canvas_rect.min.x + 12.0,
                                    canvas_rect.max.y - pill_h - 12.0,
                                ),
                                Vec2::new(pill_w, pill_h),
                            );
                            painter.rect_filled(pill_rect, CornerRadius::same(7), BG_HUD);
                            painter.rect_stroke(
                                pill_rect,
                                CornerRadius::same(7),
                                Stroke::new(1.0_f32, BORDER_INPUT),
                                StrokeKind::Inside,
                            );
                            let cy = pill_rect.center().y;
                            let mut x = pill_rect.min.x + 12.0;
                            painter.circle_filled(Pos2::new(x + 3.5, cy), 3.5_f32, dot_color);
                            x += 15.0;
                            painter.galley(
                                Pos2::new(x, cy - coord_galley.size().y * 0.5),
                                coord_galley.clone(),
                                TEXT_PRIMARY,
                            );
                            x += coord_galley.size().x + 9.0;
                            painter.vline(
                                x,
                                (cy - 6.0)..=(cy + 6.0),
                                Stroke::new(1.0_f32, BORDER_INPUT),
                            );
                            x += 9.0;
                            painter.galley(
                                Pos2::new(x, cy - state_galley.size().y * 0.5),
                                state_galley,
                                state_color,
                            );
                        } else {
                            let galley = painter.layout_no_wrap(
                                "左键起点  ·  右键终点  ·  滚轮缩放  ·  Shift 拖拽".to_string(),
                                FontId::proportional(11.5),
                                TEXT_MUTED,
                            );
                            let pill_w = galley.size().x + 22.0;
                            let pill_rect = Rect::from_min_size(
                                Pos2::new(
                                    canvas_rect.min.x + 12.0,
                                    canvas_rect.max.y - pill_h - 12.0,
                                ),
                                Vec2::new(pill_w, pill_h),
                            );
                            painter.rect_filled(pill_rect, CornerRadius::same(7), BG_HUD);
                            painter.rect_stroke(
                                pill_rect,
                                CornerRadius::same(7),
                                Stroke::new(1.0_f32, BORDER_INPUT),
                                StrokeKind::Inside,
                            );
                            painter.galley(
                                Pos2::new(
                                    pill_rect.min.x + 11.0,
                                    pill_rect.center().y - galley.size().y * 0.5,
                                ),
                                galley,
                                TEXT_MUTED,
                            );
                        }

                        // Outer viewport crisp border (drawn above map edges)
                        painter.rect_stroke(
                            canvas_rect,
                            CornerRadius::same(10),
                            Stroke::new(1.0_f32, BORDER_SUBTLE),
                            StrokeKind::Inside,
                        );

                        // Interactive floating zoom pill (bottom-right, strictly centered vertically)
                        painter.rect_filled(zoom_hud_rect, CornerRadius::same(7), BG_HUD);
                        painter.rect_stroke(
                            zoom_hud_rect,
                            CornerRadius::same(7),
                            Stroke::new(1.0_f32, BORDER_INPUT),
                            StrokeKind::Inside,
                        );
                        ui.scope_builder(
                            UiBuilder::new()
                                .max_rect(zoom_hud_rect)
                                .layout(Layout::left_to_right(Align::Center)),
                            |ui| {
                                ui.add_space(6.0);
                                ui.spacing_mut().item_spacing.x = 2.0;
                                if hud_icon_btn(ui, "−", 24.0).clicked() {
                                    self.zoom = (self.zoom / 1.25).clamp(0.4, 16.0);
                                }
                                ui.allocate_ui_with_layout(
                                    Vec2::new(46.0, 24.0),
                                    Layout::centered_and_justified(egui::Direction::LeftToRight),
                                    |ui| {
                                        ui.label(
                                            RichText::new(format!("{:.0}%", self.zoom * 100.0))
                                                .size(11.5)
                                                .color(TEXT_PRIMARY),
                                        );
                                    },
                                );
                                if hud_icon_btn(ui, "+", 24.0).clicked() {
                                    self.zoom = (self.zoom * 1.25).clamp(0.4, 16.0);
                                }
                                if hud_icon_btn(ui, "适配", 38.0).clicked() {
                                    self.zoom = 1.0;
                                    self.pan = Vec2::ZERO;
                                }
                            },
                        );
                    });
            });
    }

    fn draw_diff_window(&mut self, ctx: &egui::Context) {
        if !self.show_diff_window {
            return;
        }
        let mut open = self.show_diff_window;
        egui::Window::new("差分对拍验收")
            .open(&mut open)
            .resizable(true)
            .default_width(520.0)
            .frame(
                egui::Frame::window(&ctx.style())
                    .fill(BG_CARD)
                    .stroke(Stroke::new(1.0_f32, BORDER_INPUT))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(16)),
            )
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("对比基准服务与当前服务的批量寻路结果，验证一致性与耗时差异。")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.add_space(10.0);

                egui::Grid::new("diff_grid")
                    .num_columns(2)
                    .spacing([10.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("基准地址").color(TEXT_SECONDARY));
                        ui.add(styled_singleline(&mut self.diff_ref_url, 360.0));
                        ui.end_row();

                        ui.label(RichText::new("用例条数").color(TEXT_SECONDARY));
                        ui.add(styled_singleline(&mut self.diff_count_input, 100.0));
                        ui.end_row();
                    });

                ui.add_space(12.0);
                let running = matches!(
                    *self.diff_state.lock().unwrap_or_else(|e| e.into_inner()),
                    DiffTaskState::Running
                );
                let cand_addr = self.controller.running_addr();
                ui.horizontal(|ui| {
                    let start_btn = egui::Button::new(
                        RichText::new("开始对拍")
                            .color(if !running && cand_addr.is_some() {
                                TEXT_ON_ACCENT
                            } else {
                                TEXT_MUTED
                            })
                            .strong(),
                    )
                    .fill(if !running && cand_addr.is_some() {
                        ACCENT
                    } else {
                        BG_BTN
                    })
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(8))
                    .min_size(Vec2::new(104.0, 32.0));

                    if ui.add_enabled(!running && cand_addr.is_some(), start_btn).clicked()
                        && let Some(addr) = cand_addr
                    {
                        let ref_url = self.diff_ref_url.trim().to_string();
                        let cand_url = format!("http://{addr}/");
                        let count = self
                            .diff_count_input
                            .trim()
                            .parse::<usize>()
                            .unwrap_or(100)
                            .clamp(1, 2000);
                        let store = self
                            .controller
                            .state()
                            .maps
                            .read()
                            .map(|m| m.clone())
                            .unwrap_or_default();
                        let diff_state = self.diff_state.clone();
                        if let Ok(mut g) = diff_state.lock() {
                            *g = DiffTaskState::Running;
                        }
                        self.runtime.spawn(async move {
                            let cases = generate_diff_cases(&store, count, 2026);
                            if cases.is_empty() {
                                if let Ok(mut g) = diff_state.lock() {
                                    *g = DiffTaskState::Failed(
                                        "当前未加载任何地图层，无法生成用例".to_string(),
                                    );
                                }
                                return;
                            }
                            let report = run_diff_suite(&ref_url, &cand_url, &cases).await;
                            if let Ok(mut g) = diff_state.lock() {
                                *g = DiffTaskState::Done(report);
                            }
                        });
                    }

                    if cand_addr.is_none() {
                        ui.label(
                            RichText::new("请先在左侧启动本机 HTTP 服务")
                                .color(AMBER)
                                .size(12.0),
                        );
                    }
                });

                ui.add_space(10.0);
                let guard = self.diff_state.lock().unwrap_or_else(|e| e.into_inner());
                match &*guard {
                    DiffTaskState::Idle => {}
                    DiffTaskState::Running => {
                        recessed_box(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label(RichText::new("正在批量对拍…").color(TEXT_SECONDARY));
                            });
                        });
                    }
                    DiffTaskState::Failed(msg) => {
                        egui::Frame::default()
                            .fill(RED_BG)
                            .stroke(Stroke::new(1.0_f32, RED_BORDER))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.label(RichText::new(msg).color(RED_SOFT_TEXT));
                            });
                    }
                    DiffTaskState::Done(rep) => {
                        let rate = if rep.total > 0 {
                            (rep.matched as f64) * 100.0 / (rep.total as f64)
                        } else {
                            0.0
                        };
                        let speedup = if rep.cand_avg_ms > 0.0 {
                            rep.ref_avg_ms / rep.cand_avg_ms
                        } else {
                            0.0
                        };
                        recessed_box(ui, |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "总计 {} 条 · 一致 {} ({:.2}%) · 差异 {} · 错误 {}",
                                    rep.total, rep.matched, rate, rep.mismatched, rep.errors
                                ))
                                .strong()
                                .color(if rep.mismatched == 0 && rep.errors == 0 {
                                    GREEN
                                } else {
                                    AMBER
                                }),
                            );
                            ui.add_space(3.0);
                            ui.label(
                                RichText::new(format!(
                                    "基准均值 {:.2} ms (P95 {:.2} ms)  vs  新版均值 {:.2} ms (P95 {:.2} ms)  ·  {:.1}x",
                                    rep.ref_avg_ms,
                                    rep.ref_p95_ms,
                                    rep.cand_avg_ms,
                                    rep.cand_p95_ms,
                                    speedup
                                ))
                                .size(11.5)
                                .color(TEXT_SECONDARY),
                            );
                            if !rep.mismatches.is_empty() {
                                ui.add_space(8.0);
                                egui::ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                                    for m in rep.mismatches.iter().take(20) {
                                        ui.label(
                                            RichText::new(format!(
                                                "#{} [{}] ref='{}' vs cand='{}'\n  {}",
                                                m.index,
                                                m.label,
                                                m.reference_response,
                                                m.candidate_response,
                                                m.payload
                                            ))
                                            .monospace()
                                            .size(11.0)
                                            .color(TEXT_SECONDARY),
                                        );
                                    }
                                });
                            }
                        });
                    }
                }
            });
        self.show_diff_window = open;
    }
}

impl eframe::App for PathfinderApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_latest_http_visual();
        if self.controller.is_running() {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
        }

        self.draw_sidebar(ctx);
        self.draw_bottom_logs(ctx);
        self.draw_map_canvas(ctx);
        self.draw_diff_window(ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.controller.stop();
        let _ = self.config.save(&self.config_path);
    }
}

fn section_card(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    let outer_w = ui.available_width();
    egui::Frame::default()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 11))
        .show(ui, |ui| {
            let inner_w = (outer_w - 24.0).max(160.0);
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            add_contents(ui);
        });
}

fn stat_pair(ui: &mut egui::Ui, label: &str, value: u64, value_color: Color32) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(RichText::new(label).size(11.0).color(TEXT_MUTED));
        ui.label(
            RichText::new(value.to_string())
                .monospace()
                .size(11.0)
                .color(value_color),
        );
    });
}

fn recessed_box(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::default()
        .fill(BG_INPUT)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(9, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

fn styled_singleline(text: &mut String, width: f32) -> egui::TextEdit<'_> {
    egui::TextEdit::singleline(text)
        .desired_width(width)
        .vertical_align(Align::Center)
        .margin(Margin::symmetric(8, 4))
}

fn status_dot(ui: &mut egui::Ui, color: Color32, radius: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(radius * 2.0 + 4.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), radius, color);
}

fn status_pill(ui: &mut egui::Ui, running: bool) {
    let (bg, border, fg, label) = if running {
        (GREEN_BG, GREEN_BORDER, GREEN, "运行中")
    } else {
        (BG_CARD, BORDER_SUBTLE, TEXT_MUTED, "已停止")
    };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(11.5), fg);
    let pad_x = 9.0_f32;
    let dot_r = 3.5_f32;
    let dot_gap = 6.0_f32;
    let size = Vec2::new(
        pad_x * 2.0 + dot_r * 2.0 + dot_gap + galley.size().x,
        (galley.size().y + 8.0).max(22.0),
    );
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let corner = CornerRadius::same((rect.height() * 0.5).round() as u8);
    let p = ui.painter();
    p.rect_filled(rect, corner, bg);
    p.rect_stroke(
        rect,
        corner,
        Stroke::new(1.0_f32, border),
        StrokeKind::Inside,
    );
    p.circle_filled(
        Pos2::new(rect.min.x + pad_x + dot_r, rect.center().y),
        dot_r,
        fg,
    );
    p.galley(
        Pos2::new(
            rect.min.x + pad_x + dot_r * 2.0 + dot_gap,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
}

fn subtle_chip(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), FontId::proportional(11.0), fg);
    let size = Vec2::new(galley.size().x + 14.0, 20.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(5), bg);
    p.galley(
        Pos2::new(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        ),
        galley,
        fg,
    );
}

fn ghost_action(ui: &mut egui::Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).size(12.0).color(PATH_CORE))
            .fill(Color32::TRANSPARENT)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(5))
            .min_size(Vec2::new(0.0, 22.0)),
    )
}

fn hud_icon_btn(ui: &mut egui::Ui, label: &str, width: f32) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 24.0), Sense::click());
    if ui.is_rect_visible(rect) {
        if response.hovered() {
            ui.painter()
                .rect_filled(rect, CornerRadius::same(5), BG_BTN);
        }
        let color = if response.hovered() {
            TEXT_PRIMARY
        } else {
            TEXT_SECONDARY
        };
        let galley =
            ui.painter()
                .layout_no_wrap(label.to_string(), FontId::proportional(11.5), color);
        ui.painter().galley(
            Pos2::new(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            color,
        );
    }
    response
}

fn toggle_row(ui: &mut egui::Ui, label: &str, on: &mut bool) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.5).color(TEXT_SECONDARY));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            changed = toggle_switch(ui, on).changed();
        });
    });
    changed
}

fn toggle_switch(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let desired_size = Vec2::new(34.0, 19.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let how_on = ui.ctx().animate_bool_responsive(response.id, *on);
        let track_color = if *on {
            if response.hovered() {
                ACCENT_HOVER
            } else {
                ACCENT
            }
        } else if response.hovered() {
            BG_BTN_HOVER
        } else {
            BG_BTN
        };
        let border_color = if *on { ACCENT } else { BORDER_INPUT };
        let radius = rect.height() * 0.5;
        let corner = CornerRadius::same(radius.round() as u8);
        ui.painter().rect_filled(rect, corner, track_color);
        ui.painter().rect_stroke(
            rect,
            corner,
            Stroke::new(1.0_f32, border_color),
            StrokeKind::Inside,
        );
        let thumb_color = if *on { TEXT_ON_ACCENT } else { TEXT_PRIMARY };
        let thumb_r = radius - 2.5;
        let thumb_x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), how_on);
        ui.painter()
            .circle_filled(Pos2::new(thumb_x, rect.center().y), thumb_r, thumb_color);
    }
    response
}

fn draw_canvas_dot_grid(painter: &egui::Painter, rect: Rect) {
    let step = 28.0_f32;
    let start_x = rect.min.x + 14.0;
    let start_y = rect.min.y + 14.0;
    let mut y = start_y;
    while y < rect.max.y - 6.0 {
        let mut x = start_x;
        while x < rect.max.x - 6.0 {
            painter.circle_filled(Pos2::new(x, y), 1.0_f32, CANVAS_DOT);
            x += step;
        }
        y += step;
    }
}

fn draw_pin(painter: &egui::Painter, pos: Pos2, color: Color32) {
    painter.circle_filled(pos, 11.5_f32, color.gamma_multiply(0.28));
    painter.circle_filled(pos, 6.8_f32, BG_CANVAS);
    painter.circle_filled(pos, 4.8_f32, color);
}

fn apply_studio_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();

    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.interact_size = Vec2::new(32.0, 26.0);
    style.spacing.combo_height = 200.0;
    style.spacing.scroll = egui::style::ScrollStyle::thin();

    style
        .text_styles
        .insert(TextStyle::Heading, FontId::proportional(16.0));
    style
        .text_styles
        .insert(TextStyle::Body, FontId::proportional(13.0));
    style
        .text_styles
        .insert(TextStyle::Button, FontId::proportional(12.5));
    style
        .text_styles
        .insert(TextStyle::Small, FontId::proportional(11.5));
    style
        .text_styles
        .insert(TextStyle::Monospace, FontId::monospace(12.0));

    let mut visuals = egui::Visuals::dark();
    visuals.dark_mode = true;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.hyperlink_color = PATH_CORE;

    visuals.panel_fill = BG_PANEL;
    visuals.window_fill = BG_CARD;
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_INPUT);
    visuals.extreme_bg_color = BG_INPUT;
    visuals.faint_bg_color = Color32::from_rgb(26, 26, 40);
    visuals.code_bg_color = BG_INPUT;

    visuals.selection.bg_fill = Color32::from_rgba_premultiplied(34, 45, 62, 64);
    visuals.selection.stroke = Stroke::new(1.5_f32, ACCENT);

    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.noninteractive.weak_bg_fill = BG_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(7);

    visuals.widgets.inactive.bg_fill = BG_BTN;
    visuals.widgets.inactive.weak_bg_fill = BG_BTN;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_INPUT);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(7);
    visuals.widgets.inactive.expansion = 0.0;

    visuals.widgets.hovered.bg_fill = BG_BTN_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_BTN_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_HOVER);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(7);
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.active.bg_fill = ACCENT;
    visuals.widgets.active.weak_bg_fill = ACCENT;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT_HOVER);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT_ON_ACCENT);
    visuals.widgets.active.corner_radius = CornerRadius::same(7);
    visuals.widgets.active.expansion = 0.0;

    visuals.widgets.open.bg_fill = BG_BTN_HOVER;
    visuals.widgets.open.weak_bg_fill = BG_BTN_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(7);

    style.visuals = visuals;
    ctx.set_style(style);
}

/// Load a native OS CJK font and install it as the primary Proportional font so CJK, Latin,
/// and digits share one unified baseline across Windows, macOS (including AssetsV2 PingFang), and Linux.
fn install_system_cjk_font(ctx: &egui::Context) {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(target_os = "windows") {
        candidates.extend(
            [
                r"C:\Windows\Fonts\msyh.ttc",
                r"C:\Windows\Fonts\msyh.ttf",
                r"C:\Windows\Fonts\simhei.ttf",
                r"C:\Windows\Fonts\simsun.ttc",
            ]
            .into_iter()
            .map(PathBuf::from),
        );
    } else if cfg!(target_os = "macos") {
        candidates.push(PathBuf::from("/System/Library/Fonts/PingFang.ttc"));
        // Modern macOS (Sonoma/Sequoia/Tahoe) stores PingFang.ttc under MobileAsset Font7/Font8
        for root in [
            "/System/Library/AssetsV2/com_apple_MobileAsset_Font8",
            "/System/Library/AssetsV2/com_apple_MobileAsset_Font7",
        ] {
            if let Ok(entries) = std::fs::read_dir(root) {
                for entry in entries.flatten() {
                    let p = entry.path().join("AssetData").join("PingFang.ttc");
                    if p.is_file() {
                        candidates.push(p);
                    }
                }
            }
        }
        candidates.push(PathBuf::from("/System/Library/Fonts/Hiragino Sans GB.ttc"));
        candidates.push(PathBuf::from("/System/Library/Fonts/STHeiti Medium.ttc"));
        candidates.push(PathBuf::from(
            "/System/Library/Fonts/Supplemental/Songti.ttc",
        ));
    } else {
        candidates.extend(
            [
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            ]
            .into_iter()
            .map(PathBuf::from),
        );
    }

    let preferred_faces: &[&str] = &[
        "PingFang SC Regular",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Hiragino Sans GB W3",
        "Heiti SC Medium",
    ];

    for path in candidates {
        if let Ok(bytes) = std::fs::read(&path) {
            let face_index = find_ttc_face_index(&bytes, preferred_faces).unwrap_or(0);
            let mut font_data = FontData::from_owned(bytes);
            font_data.index = face_index;

            let mut fonts = FontDefinitions::default();
            fonts
                .font_data
                .insert("system_cjk".to_owned(), Arc::new(font_data));
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
                // Make native OS CJK font primary so Chinese + Latin + digits share one baseline
                fam.insert(0, "system_cjk".to_owned());
            }
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
                fam.push("system_cjk".to_owned());
            }
            ctx.set_fonts(fonts);
            return;
        }
    }
}

/// Inspect a TrueType Collection (`.ttc`) `name` table in pure safe Rust to find the face index
/// matching one of `preferred_names` (e.g., `PingFang SC Regular` -> face index 3).
fn find_ttc_face_index(bytes: &[u8], preferred_names: &[&str]) -> Option<u32> {
    if bytes.len() < 16 || &bytes[0..4] != b"ttcf" {
        return None;
    }
    let num_fonts = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if num_fonts == 0 || bytes.len() < 12 + num_fonts * 4 {
        return None;
    }
    let mut face_names: Vec<(u32, String)> = Vec::with_capacity(num_fonts);
    for idx in 0..num_fonts {
        let off_pos = 12 + idx * 4;
        let font_off = u32::from_be_bytes([
            bytes[off_pos],
            bytes[off_pos + 1],
            bytes[off_pos + 2],
            bytes[off_pos + 3],
        ]) as usize;
        if let Some(full_name) = read_ttf_full_name(bytes, font_off) {
            face_names.push((idx as u32, full_name));
        }
    }
    for target in preferred_names {
        if let Some((idx, _)) = face_names
            .iter()
            .find(|(_, name)| name.eq_ignore_ascii_case(target))
        {
            return Some(*idx);
        }
    }
    for target in preferred_names {
        if let Some((idx, _)) = face_names.iter().find(|(_, name)| {
            name.to_ascii_lowercase()
                .contains(&target.to_ascii_lowercase())
        }) {
            return Some(*idx);
        }
    }
    None
}

fn read_ttf_full_name(bytes: &[u8], font_off: usize) -> Option<String> {
    if font_off + 12 > bytes.len() {
        return None;
    }
    let num_tables = u16::from_be_bytes([bytes[font_off + 4], bytes[font_off + 5]]) as usize;
    let table_dir = font_off + 12;
    if table_dir + num_tables * 16 > bytes.len() {
        return None;
    }
    let mut name_off = None;
    for i in 0..num_tables {
        let rec = table_dir + i * 16;
        if &bytes[rec..rec + 4] == b"name" {
            let off = u32::from_be_bytes([
                bytes[rec + 8],
                bytes[rec + 9],
                bytes[rec + 10],
                bytes[rec + 11],
            ]) as usize;
            name_off = Some(off);
            break;
        }
    }
    let name_off = name_off?;
    if name_off + 6 > bytes.len() {
        return None;
    }
    let count = u16::from_be_bytes([bytes[name_off + 2], bytes[name_off + 3]]) as usize;
    let str_storage =
        name_off + u16::from_be_bytes([bytes[name_off + 4], bytes[name_off + 5]]) as usize;
    if name_off + 6 + count * 12 > bytes.len() {
        return None;
    }
    let mut fallback_mac = None;
    for i in 0..count {
        let rec = name_off + 6 + i * 12;
        let platform_id = u16::from_be_bytes([bytes[rec], bytes[rec + 1]]);
        let encoding_id = u16::from_be_bytes([bytes[rec + 2], bytes[rec + 3]]);
        let lang_id = u16::from_be_bytes([bytes[rec + 4], bytes[rec + 5]]);
        let name_id = u16::from_be_bytes([bytes[rec + 6], bytes[rec + 7]]);
        let length = u16::from_be_bytes([bytes[rec + 8], bytes[rec + 9]]) as usize;
        let offset = u16::from_be_bytes([bytes[rec + 10], bytes[rec + 11]]) as usize;
        if name_id != 4 {
            continue;
        }
        let start = str_storage.checked_add(offset)?;
        let end = start.checked_add(length)?;
        if end > bytes.len() {
            continue;
        }
        let slice = &bytes[start..end];
        if platform_id == 3 && encoding_id == 1 && lang_id == 0x0409 && length.is_multiple_of(2) {
            let units: Vec<u16> = slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_be_bytes(*c))
                .collect();
            if let Ok(s) = String::from_utf16(&units) {
                return Some(s);
            }
        } else if platform_id == 1 && encoding_id == 0 && lang_id == 0 && fallback_mac.is_none() {
            fallback_mac = Some(String::from_utf8_lossy(slice).into_owned());
        }
    }
    fallback_mac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_pingfang_sc_regular_index_when_present() {
        let mut found = None;
        for root in [
            "/System/Library/AssetsV2/com_apple_MobileAsset_Font8",
            "/System/Library/AssetsV2/com_apple_MobileAsset_Font7",
        ] {
            if let Ok(entries) = std::fs::read_dir(root) {
                for entry in entries.flatten() {
                    let p = entry.path().join("AssetData").join("PingFang.ttc");
                    if p.is_file() {
                        found = Some(p);
                        break;
                    }
                }
            }
        }
        let Some(path) = found else {
            return;
        };
        let bytes = std::fs::read(path).expect("read PingFang.ttc");
        let idx = find_ttc_face_index(&bytes, &["PingFang SC Regular"]);
        assert_eq!(idx, Some(3));
    }
}
