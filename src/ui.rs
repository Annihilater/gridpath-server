use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use eframe::egui::{
    self, Align, Align2, Color32, ColorImage, CornerRadius, FontData, FontDefinitions, FontFamily,
    FontId, Layout, Margin, PointerButton, Pos2, Rect, RichText, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};

use crate::astar::{
    AStarScratch, CandidateEval, HeuristicMode, PathResult, SearchOptions, find_path,
};
use crate::config::AppConfig;
use crate::diff::{DiffReport, generate_diff_cases, run_diff_suite};
use crate::map::{MapGrid, MapStore, Point};
use crate::server::{ServerController, SharedServerState, format_eval_summary};

const ACCENT: Color32 = Color32::from_rgb(59, 130, 246);
const GREEN: Color32 = Color32::from_rgb(34, 197, 94);
const RED: Color32 = Color32::from_rgb(239, 68, 68);
const AMBER: Color32 = Color32::from_rgb(245, 158, 11);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);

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
    last_status_note: String,
    last_synced_http_seq: u64,

    // Quick legacy protocol tester
    test_payload: String,
    test_output: Option<String>,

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
        apply_clean_theme(&cc.egui_ctx);

        let config_path = PathBuf::from("config.toml");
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
        let state = SharedServerState::new(
            store,
            opts,
            config.capture_enabled,
            PathBuf::from(&config.capture_path),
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
            last_status_note: "左键设起点，右键设终点；滚轮缩放，中键或 Shift+左键拖拽。"
                .to_string(),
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
            self.last_status_note = warning_text;
        } else {
            self.last_status_note = "地图已重新加载。".to_string();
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
                self.last_status_note = format!(
                    "已找到路径：{} 步 | 代价 {} | 扩展 {} 节点 | 耗时 {:.2} ms",
                    pr.steps,
                    pr.total_cost,
                    pr.expanded_nodes,
                    (pr.elapsed_us as f64) / 1000.0
                );
                self.last_path = Some(pr);
            }
            None => {
                self.last_path = None;
                self.last_status_note = format!(
                    "不可达：({}, {}) -> ({}, {})",
                    start.x, start.y, end.x, end.y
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
        self.last_status_note = format!(
            "HTTP 同步 | T{} | 返回: {} | 耗时 {:.2} ms",
            ev.layer,
            ev.selection
                .winner_label
                .as_deref()
                .unwrap_or("(无可达目标)"),
            (ev.selection.total_elapsed_us as f64) / 1000.0
        );
    }

    fn draw_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("control_panel")
            .resizable(false)
            .exact_width(304.0)
            .frame(
                egui::Frame::side_top_panel(&ctx.style())
                    .inner_margin(Margin::symmetric(14, 12)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        // Header
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("GridPath Server").strong().size(16.0));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let running = self.controller.is_running();
                                let (dot, text) = if running {
                                    (GREEN, "运行中")
                                } else {
                                    (TEXT_MUTED, "已停止")
                                };
                                ui.label(RichText::new(text).color(dot).size(12.0));
                                ui.label(RichText::new("●").color(dot).size(10.0));
                            });
                        });
                        ui.add_space(10.0);

                        // Section 1: HTTP Server
                        ui.label(RichText::new("HTTP 服务").strong().size(13.0));
                        ui.add_space(4.0);
                        let is_running = self.controller.is_running();
                        egui::Grid::new("server_grid")
                            .num_columns(2)
                            .spacing([8.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("监听地址");
                                ui.add_enabled(
                                    !is_running,
                                    egui::TextEdit::singleline(&mut self.config.bind_addr)
                                        .desired_width(185.0),
                                );
                                ui.end_row();

                                ui.label("服务端口");
                                ui.add_enabled(
                                    !is_running,
                                    egui::TextEdit::singleline(&mut self.port_input)
                                        .desired_width(185.0),
                                );
                                ui.end_row();
                            });

                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            let btn_w = (ui.available_width() - 8.0) / 2.0;
                            let start_btn = egui::Button::new(
                                RichText::new("启动服务").color(Color32::WHITE),
                            )
                            .fill(if is_running {
                                Color32::from_gray(55)
                            } else {
                                ACCENT
                            })
                            .min_size(Vec2::new(btn_w, 30.0));

                            if ui.add_enabled(!is_running, start_btn).clicked() {
                                match self.port_input.trim().parse::<u16>() {
                                    Ok(port) if port > 0 => {
                                        self.config.port = port;
                                        match self.controller.start(&self.config.bind_addr, port) {
                                            Ok(addr) => {
                                                self.server_error = None;
                                                self.last_status_note =
                                                    format!("HTTP 服务已启动: http://{addr}/");
                                            }
                                            Err(err) => {
                                                self.server_error = Some(err);
                                            }
                                        }
                                    }
                                    _ => {
                                        self.server_error =
                                            Some("端口必须为 1–65535 之间的整数".to_string());
                                    }
                                }
                            }

                            let stop_btn = egui::Button::new("停止服务")
                                .min_size(Vec2::new(btn_w, 30.0));
                            if ui.add_enabled(is_running, stop_btn).clicked() {
                                self.controller.stop();
                                self.server_error = None;
                                self.last_status_note = "HTTP 服务已停止。".to_string();
                            }
                        });

                        if let Some(addr) = self.controller.running_addr() {
                            let (total, ok, err, avg_ms) =
                                self.controller.state().stats.snapshot();
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(format!(
                                    "http://{addr}/  ·  请求 {total} (成功 {ok} / 异常 {err})  ·  均值 {avg_ms:.2} ms"
                                ))
                                .size(11.5)
                                .color(TEXT_MUTED),
                            );
                        }
                        if let Some(err) = &self.server_error {
                            ui.add_space(4.0);
                            ui.label(RichText::new(err).color(RED).size(12.0));
                        }

                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(8.0);

                        // Section 2: Maps
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("地图管理").strong().size(13.0));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.link("加载单图").clicked()
                                    && let Some(file) = rfd::FileDialog::new()
                                        .add_filter(
                                            "地图文件",
                                            &["bmp", "BMP", "png", "dat", "cmap", "amap"],
                                        )
                                        .pick_file()
                                    {
                                        match MapGrid::load_auto(&file, None) {
                                            Ok(grid) => {
                                                self.last_status_note = format!(
                                                    "已打开单图 {} ({}×{})",
                                                    grid.source_name, grid.width, grid.height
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
                                                self.last_status_note =
                                                    format!("加载单图失败: {err}");
                                            }
                                        }
                                    }
                            });
                        });
                        ui.add_space(4.0);

                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.config.map_dir)
                                    .desired_width(184.0),
                            );
                            if ui.button("目录").clicked()
                                && let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                    self.config.map_dir = dir.to_string_lossy().into_owned();
                                    self.reload_maps_from_config();
                                }
                            if ui.button("重载").clicked() {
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

                        ui.add_space(6.0);
                        if loaded_layers.is_empty() {
                            ui.label(
                                RichText::new("当前目录未检测到 T1.bmp～T6.BMP")
                                    .color(AMBER)
                                    .size(12.0),
                            );
                        } else {
                            ui.horizontal_wrapped(|ui| {
                                for layer in &loaded_layers {
                                    let selected = self.custom_grid.is_none()
                                        && self.active_layer == Some(*layer);
                                    let label = format!("T{layer}");
                                    let btn = egui::Button::new(RichText::new(label).color(
                                        if selected {
                                            Color32::WHITE
                                        } else {
                                            ui.visuals().text_color()
                                        },
                                    ))
                                    .fill(if selected {
                                        ACCENT
                                    } else {
                                        Color32::from_gray(42)
                                    })
                                    .min_size(Vec2::new(40.0, 26.0));
                                    if ui.add(btn).clicked() {
                                        self.custom_grid = None;
                                        self.active_layer = Some(*layer);
                                        self.cached_texture_key = None;
                                        self.recompute_manual_path();
                                    }
                                }
                            });
                        }

                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(8.0);

                        // Section 3: Algorithm & Capture
                        ui.label(RichText::new("算法与录包").strong().size(13.0));
                        ui.add_space(4.0);
                        let mut changed = false;
                        egui::ComboBox::from_id_salt("heuristic_select")
                            .width(272.0)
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

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            if ui
                                .checkbox(&mut self.early_stop_enabled, "早停兼容 (≤ 步数)")
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .add_enabled(
                                    self.early_stop_enabled,
                                    egui::TextEdit::singleline(&mut self.early_stop_limit_input)
                                        .desired_width(48.0),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        });
                        if changed {
                            self.sync_search_options();
                            self.recompute_manual_path();
                        }

                        if ui
                            .checkbox(
                                &mut self.config.sync_canvas_with_http,
                                "画布同步显示最新 HTTP 请求",
                            )
                            .changed()
                        {
                            self.controller
                                .state()
                                .sync_visual
                                .store(self.config.sync_canvas_with_http, Ordering::Relaxed);
                        }

                        if ui
                            .checkbox(&mut self.config.capture_enabled, "录制原始 HTTP 请求 (JSONL)")
                            .changed()
                        {
                            self.controller.state().capture.set_enabled(
                                self.config.capture_enabled,
                                Some(PathBuf::from(&self.config.capture_path)),
                            );
                        }
                        if self.config.capture_enabled {
                            let (_, path, count, err) = self.controller.state().capture.status();
                            ui.label(
                                RichText::new(format!(
                                    "已录 {} 条 → {}",
                                    count,
                                    path.display()
                                ))
                                .size(11.5)
                                .color(TEXT_MUTED),
                            );
                            if let Some(e) = err {
                                ui.label(RichText::new(e).color(AMBER).size(11.5));
                            }
                        }

                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(8.0);

                        // Section 4: Protocol Quick Test & Diff Verifier
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("快捷协议测试").strong().size(13.0));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.link("差分对拍…").clicked() {
                                    self.show_diff_window = true;
                                }
                            });
                        });
                        ui.add_space(4.0);
                        ui.add(
                            egui::TextEdit::multiline(&mut self.test_payload)
                                .desired_rows(2)
                                .desired_width(272.0)
                                .font(egui::TextStyle::Monospace),
                        );
                        ui.add_space(4.0);
                        if ui
                            .add(egui::Button::new("执行 AA 协议测试").min_size(Vec2::new(272.0, 28.0)))
                            .clicked()
                        {
                            match self.controller.run_local_legacy_test(&self.test_payload) {
                                Ok((layer, start, sel)) => {
                                    self.custom_grid = None;
                                    self.active_layer = Some(layer);
                                    self.start_point = Some(start);
                                    self.end_point = sel.winner_target;
                                    let winner = sel
                                        .winner_label
                                        .clone()
                                        .unwrap_or_else(|| "(空 / 无可达)".to_string());
                                    let detail = format_eval_summary(&sel.evaluations);
                                    self.test_output = Some(format!(
                                        "返回: {winner}  ({:.2} ms)\n{detail}",
                                        (sel.total_elapsed_us as f64) / 1000.0
                                    ));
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
                                    self.last_status_note = format!("本地协议测试完成 → {winner}");
                                }
                                Err(err) => {
                                    self.test_output = Some(format!("错误: {err}"));
                                }
                            }
                        }
                        if let Some(out) = &self.test_output {
                            ui.add_space(4.0);
                            ui.label(
                                RichText::new(out)
                                    .size(11.5)
                                    .color(TEXT_MUTED)
                                    .monospace(),
                            );
                        }
                    });
            });
    }

    fn draw_bottom_logs(&mut self, ctx: &egui::Context) {
        if !self.show_logs {
            return;
        }
        egui::TopBottomPanel::bottom("log_panel")
            .resizable(true)
            .default_height(165.0)
            .min_height(90.0)
            .max_height(360.0)
            .frame(
                egui::Frame::side_top_panel(&ctx.style())
                    .inner_margin(Margin::symmetric(12, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("实时请求日志").strong().size(13.0));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.link("收起").clicked() {
                            self.show_logs = false;
                        }
                        ui.add_space(8.0);
                        if ui.link("清空日志").clicked() {
                            self.controller.state().clear_logs();
                            self.controller.state().stats.reset();
                        }
                    });
                });
                ui.add_space(4.0);

                let logs = self.controller.state().logs_snapshot();
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if logs.is_empty() {
                            ui.label(
                                RichText::new("暂无 HTTP 请求。启动服务后，所有进入的寻路请求会实时显示在这里。")
                                    .color(TEXT_MUTED)
                                    .size(12.0),
                            );
                            return;
                        }
                        for entry in logs.iter().rev().take(200).rev() {
                            let layer_tag = entry
                                .layer
                                .map(|l| format!("T{l}"))
                                .unwrap_or_else(|| "-".to_string());
                            let steps_tag = entry
                                .steps
                                .map(|s| format!("{s}步"))
                                .unwrap_or_else(|| "-".to_string());
                            let color = if entry.ok {
                                ui.visuals().text_color()
                            } else {
                                AMBER
                            };
                            ui.label(
                                RichText::new(format!(
                                    "[{}] {:15} | {:3} | {} → {} ({}, {:.2} ms)",
                                    entry.timestamp,
                                    entry.remote_addr,
                                    layer_tag,
                                    entry.summary,
                                    entry.response,
                                    steps_tag,
                                    (entry.elapsed_us as f64) / 1000.0
                                ))
                                .monospace()
                                .size(11.5)
                                .color(color),
                            );
                        }
                    });
            });
    }

    fn draw_map_canvas(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(&ctx.style()).inner_margin(Margin::same(10)))
            .show(ctx, |ui| {
                let grid = self.current_grid();

                // Top toolbar strip
                ui.horizontal(|ui| {
                    if let Some(g) = &grid {
                        let title = match g.layer_id {
                            Some(id) => {
                                format!("层 T{} · {} ({}×{})", id, g.source_name, g.width, g.height)
                            }
                            None => format!("{} ({}×{})", g.source_name, g.width, g.height),
                        };
                        ui.label(RichText::new(title).strong().size(13.0));
                    } else {
                        ui.label(RichText::new("未加载地图").color(AMBER).strong());
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if !self.show_logs && ui.link("展开日志").clicked() {
                            self.show_logs = true;
                        }
                        ui.add_space(6.0);
                        if ui.link("清除标点").clicked() {
                            self.start_point = None;
                            self.end_point = None;
                            self.last_path = None;
                            self.candidate_evals.clear();
                        }
                        ui.add_space(6.0);
                        if ui.link("重置视图").clicked() {
                            self.zoom = 1.0;
                            self.pan = Vec2::ZERO;
                        }
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(format!("{:.0}%", self.zoom * 100.0))
                                .size(11.5)
                                .color(TEXT_MUTED),
                        );
                    });
                });

                ui.add_space(4.0);
                ui.label(
                    RichText::new(&self.last_status_note)
                        .size(12.0)
                        .color(TEXT_MUTED),
                );
                ui.add_space(6.0);

                let Some(grid) = grid else {
                    ui.centered_and_justified(|ui| {
                        ui.label(
                            "请在左侧选择包含 T1.bmp～T6.BMP 的地图目录，或点击「加载单图」。",
                        );
                    });
                    return;
                };

                self.ensure_texture(ctx, &grid);

                let available = ui.available_size();
                let (canvas_rect, response) = ui.allocate_exact_size(
                    available.max(Vec2::new(200.0, 200.0)),
                    Sense::click_and_drag(),
                );

                let painter = ui.painter_at(canvas_rect);
                painter.rect_filled(
                    canvas_rect,
                    CornerRadius::same(4),
                    Color32::from_rgb(13, 17, 23),
                );

                let img_w = grid.width as f32;
                let img_h = grid.height as f32;
                let base_scale = (canvas_rect.width() / img_w)
                    .min(canvas_rect.height() / img_h)
                    .max(0.05);

                // Zoom towards mouse cursor
                if response.hovered() {
                    let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
                    if scroll_y.abs() > 0.1 {
                        let factor = (1.0 + scroll_y * 0.0025).clamp(0.75, 1.35);
                        let new_zoom = (self.zoom * factor).clamp(0.5, 16.0);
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
                if response.dragged_by(PointerButton::Middle)
                    || (shift_held && response.dragged_by(PointerButton::Primary))
                {
                    self.pan += response.drag_delta();
                }

                let scale = base_scale * self.zoom;
                let display_size = Vec2::new(img_w * scale, img_h * scale);
                let img_rect =
                    Rect::from_center_size(canvas_rect.center() + self.pan, display_size);

                // Coordinate conversions between grid pixels and screen positions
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

                // Draw map texture
                if let Some(tex) = &self.map_texture {
                    painter.image(
                        tex.id(),
                        img_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }

                // Handle left/right clicks (when not shift-panning)
                if !shift_held
                    && response.clicked_by(PointerButton::Primary)
                    && let Some(pt) = response.interact_pointer_pos().and_then(to_grid)
                {
                    if grid.is_walkable(pt.x, pt.y) {
                        self.start_point = Some(pt);
                        self.last_status_note = format!("起点已设置: ({}, {})", pt.x, pt.y);
                        self.recompute_manual_path();
                    } else {
                        self.last_status_note =
                            format!("({}, {}) 为障碍区，无法设为起点。", pt.x, pt.y);
                    }
                }
                if response.clicked_by(PointerButton::Secondary)
                    && let Some(pt) = response.interact_pointer_pos().and_then(to_grid)
                {
                    if grid.is_walkable(pt.x, pt.y) {
                        self.end_point = Some(pt);
                        if self.start_point.is_some() {
                            self.recompute_manual_path();
                        } else {
                            self.last_status_note =
                                format!("终点已设置: ({}, {})，请左键设置起点。", pt.x, pt.y);
                        }
                    } else {
                        self.last_status_note =
                            format!("({}, {}) 为障碍区，无法设为终点。", pt.x, pt.y);
                    }
                }

                // Draw path polyline
                if let Some(pr) = &self.last_path
                    && pr.path.len() >= 2
                {
                    // Subsample slightly only for screen drawing when huge & zoomed out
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
                    painter.add(egui::Shape::line(
                        screen_pts,
                        Stroke::new((scale * 1.4).clamp(2.0, 4.5), ACCENT),
                    ));
                }

                // Draw multi-target candidate markers
                for eval in &self.candidate_evals {
                    let pos = to_screen(eval.target);
                    let is_winner = self.end_point == Some(eval.target);
                    let color = if is_winner {
                        RED
                    } else if eval.steps.is_some() {
                        AMBER
                    } else {
                        Color32::from_gray(120)
                    };
                    painter.circle_stroke(pos, 6.0, Stroke::new(1.8, color));
                    let badge = if eval.skipped {
                        format!("#{} 跳过", eval.index + 1)
                    } else if let Some(s) = eval.steps {
                        format!("#{} {}步", eval.index + 1, s)
                    } else {
                        format!("#{} 不可达", eval.index + 1)
                    };
                    painter.text(
                        pos + Vec2::new(8.0, -8.0),
                        Align2::LEFT_BOTTOM,
                        badge,
                        FontId::proportional(11.0),
                        color,
                    );
                }

                // Draw start (green) and end (red) markers
                if let Some(sp) = self.start_point {
                    let pos = to_screen(sp);
                    painter.circle_filled(pos, 5.5, GREEN);
                    painter.circle_stroke(pos, 7.5, Stroke::new(1.5, Color32::WHITE));
                }
                if let Some(ep) = self.end_point {
                    let pos = to_screen(ep);
                    painter.circle_filled(pos, 5.5, RED);
                    painter.circle_stroke(pos, 7.5, Stroke::new(1.5, Color32::WHITE));
                }

                // Cursor coordinate HUD
                if let Some(hover) = response.hover_pos()
                    && let Some(pt) = to_grid(hover)
                {
                    let cell = grid.cell(pt.x, pt.y).unwrap_or(255);
                    let state_text = if cell == 255 { "障碍" } else { "可通行" };
                    let hud = format!("X: {}  Y: {}  ·  {}", pt.x, pt.y, state_text);
                    let hud_pos = Pos2::new(canvas_rect.min.x + 10.0, canvas_rect.max.y - 10.0);
                    painter.text(
                        hud_pos,
                        Align2::LEFT_BOTTOM,
                        hud,
                        FontId::monospace(12.0),
                        Color32::from_rgb(226, 232, 240),
                    );
                }
            });
    }

    fn draw_diff_window(&mut self, ctx: &egui::Context) {
        if !self.show_diff_window {
            return;
        }
        let mut open = self.show_diff_window;
        egui::Window::new("差分对拍验收 (对比基准服务)")
            .open(&mut open)
            .resizable(true)
            .default_width(500.0)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("同时启动基准服务端与当前服务，自动批量回放随机+边界用例并比对返回一致性。")
                        .size(12.0)
                        .color(TEXT_MUTED),
                );
                ui.add_space(6.0);

                egui::Grid::new("diff_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                    ui.label("基准地址 (原版)");
                    ui.add(egui::TextEdit::singleline(&mut self.diff_ref_url).desired_width(320.0));
                    ui.end_row();

                    ui.label("用例条数");
                    ui.add(egui::TextEdit::singleline(&mut self.diff_count_input).desired_width(100.0));
                    ui.end_row();
                });

                ui.add_space(8.0);
                let running = matches!(
                    *self.diff_state.lock().unwrap_or_else(|e| e.into_inner()),
                    DiffTaskState::Running
                );
                let cand_addr = self.controller.running_addr();
                if ui
                    .add_enabled(!running && cand_addr.is_some(), egui::Button::new("开始对拍"))
                    .clicked()
                    && let Some(addr) = cand_addr {
                        let ref_url = self.diff_ref_url.trim().to_string();
                        let cand_url = format!("http://{addr}/");
                        let count = self.diff_count_input.trim().parse::<usize>().unwrap_or(100).clamp(1, 2000);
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
                                    *g = DiffTaskState::Failed("当前未加载任何地图层，无法生成用例".to_string());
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
                    ui.label(RichText::new("请先在左侧启动本机 HTTP 服务再开始对拍。").color(AMBER).size(12.0));
                }

                ui.add_space(8.0);
                let guard = self.diff_state.lock().unwrap_or_else(|e| e.into_inner());
                match &*guard {
                    DiffTaskState::Idle => {}
                    DiffTaskState::Running => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("正在批量对拍…");
                        });
                    }
                    DiffTaskState::Failed(msg) => {
                        ui.label(RichText::new(msg).color(RED));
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
                        ui.label(
                            RichText::new(format!(
                                "总计 {} 条 | 一致 {} ({:.2}%) | 差异 {} | 错误 {}",
                                rep.total, rep.matched, rate, rep.mismatched, rep.errors
                            ))
                            .strong()
                            .color(if rep.mismatched == 0 && rep.errors == 0 {
                                GREEN
                            } else {
                                AMBER
                            }),
                        );
                        ui.label(format!(
                            "基准均值 {:.2} ms (P95 {:.2} ms)  vs  新版均值 {:.2} ms (P95 {:.2} ms)  ·  {:.1}x",
                            rep.ref_avg_ms, rep.ref_p95_ms, rep.cand_avg_ms, rep.cand_p95_ms, speedup
                        ));
                        if !rep.mismatches.is_empty() {
                            ui.add_space(6.0);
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
                                        .size(11.0),
                                    );
                                }
                            });
                        }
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

fn apply_clean_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.selection.bg_fill = ACCENT;
    visuals.widgets.active.bg_fill = ACCENT;
    visuals.panel_fill = Color32::from_rgb(20, 24, 31);
    visuals.extreme_bg_color = Color32::from_rgb(13, 17, 23);
    ctx.set_visuals(visuals);
}

/// Load a native OS CJK font so Chinese UI labels and logs render cleanly on Windows, macOS, and Linux.
fn install_system_cjk_font(ctx: &egui::Context) {
    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &[
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
    } else if cfg!(target_os = "macos") {
        &[
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Supplemental/Songti.ttc",
        ]
    } else {
        &[
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]
    };

    for path_str in candidates {
        let path = Path::new(path_str);
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = FontDefinitions::default();
            fonts.font_data.insert(
                "system_cjk".to_owned(),
                Arc::new(FontData::from_owned(bytes)),
            );
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
                fam.push("system_cjk".to_owned());
            }
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
                fam.push("system_cjk".to_owned());
            }
            ctx.set_fonts(fonts);
            return;
        }
    }
}
