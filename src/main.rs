#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use gridpath_server::ui::PathfinderApp;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("GridPath Server · 跨平台 A* 寻路服务")
            .with_inner_size([1280.0, 820.0])
            .with_min_inner_size([900.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "GridPath Server",
        options,
        Box::new(|cc| Ok(Box::new(PathfinderApp::new(cc)))),
    )
}
