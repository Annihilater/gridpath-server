#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;

use gridpath_server::astar::{HeuristicMode, SearchOptions};
use gridpath_server::config::AppConfig;
use gridpath_server::map::MapStore;
use gridpath_server::server::{ServerController, SharedServerState};

fn print_usage() {
    println!(
        "gridpath-headless - 跨平台 A* 寻路 HTTP 服务端（无图形界面模式）\n\
         用法:\n\
           gridpath-headless [选项]\n\
         选项:\n\
           --bind <IP>         监听地址（默认读取 config.toml 或 0.0.0.0）\n\
           --port <PORT>       监听端口（默认读取 config.toml 或 8080）\n\
           --maps <DIR>        地图目录（包含 T1.bmp..T6.BMP）\n\
           --octile            使用标准八方向 Octile 启发式（默认 Manhattan×10 兼容模式）\n\
           --no-early-stop     禁用 50 步早停，始终搜索全部候选目标\n\
           --capture <FILE>    开启原始 HTTP 请求录制（JSONL）\n\
           --help              显示帮助"
    );
}

fn main() {
    let config_path = PathBuf::from("config.toml");
    let mut cfg = AppConfig::load_or_default(&config_path);

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_usage();
                return;
            }
            "--bind" => {
                if let Some(v) = args.next() {
                    cfg.bind_addr = v;
                }
            }
            "--port" => {
                if let Some(v) = args.next() {
                    match v.parse::<u16>() {
                        Ok(p) => cfg.port = p,
                        Err(_) => {
                            eprintln!("无效端口号: {v}");
                            std::process::exit(2);
                        }
                    }
                }
            }
            "--maps" => {
                if let Some(v) = args.next() {
                    cfg.map_dir = v;
                }
            }
            "--octile" => cfg.heuristic = HeuristicMode::Octile,
            "--no-early-stop" => cfg.early_stop_steps = None,
            "--capture" => {
                if let Some(v) = args.next() {
                    cfg.capture_enabled = true;
                    cfg.capture_path = v;
                }
            }
            other => {
                eprintln!("未知参数: {other}");
                print_usage();
                std::process::exit(2);
            }
        }
    }

    let map_dir = PathBuf::from(&cfg.map_dir);
    let store = MapStore::load_directory(&map_dir);
    println!(
        "[gridpath-headless] 地图目录: {} | 已加载层: {:?}",
        store.directory.display(),
        store.layer_ids()
    );
    for w in &store.warnings {
        eprintln!("[warn] {w}");
    }

    let rt = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("create tokio runtime"),
    );

    let opts = SearchOptions {
        heuristic: cfg.heuristic,
        early_stop_steps: cfg.early_stop_steps,
        ..SearchOptions::default()
    };
    let state = SharedServerState::new(
        store,
        opts,
        cfg.capture_enabled,
        PathBuf::from(&cfg.capture_path),
        false,
    );
    let mut controller = ServerController::new(rt.clone(), state);

    match controller.start(&cfg.bind_addr, cfg.port) {
        Ok(addr) => {
            println!(
                "[gridpath-headless] 监听中: http://{addr}/ | 启发式: {} | 早停阈值: {:?} | 录包: {}",
                cfg.heuristic.label(),
                cfg.early_stop_steps,
                if cfg.capture_enabled {
                    cfg.capture_path.as_str()
                } else {
                    "关"
                }
            );
            println!("按 Ctrl+C 退出。");
        }
        Err(err) => {
            eprintln!("[error] {err}");
            std::process::exit(1);
        }
    }

    rt.block_on(async {
        let _ = tokio::signal::ctrl_c().await;
    });
    println!("\n[gridpath-headless] 正在停止服务...");
    controller.stop();
}
