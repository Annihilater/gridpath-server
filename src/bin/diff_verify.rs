#![forbid(unsafe_code)]

use std::path::PathBuf;

use gridpath_server::capture::load_captured_exchanges;
use gridpath_server::config::detect_default_map_dir;
use gridpath_server::diff::{DiffCase, generate_diff_cases, run_diff_suite};
use gridpath_server::map::MapStore;

fn print_usage() {
    println!(
        "gridpath-diff - 差分对拍验收工具（对比基准服务端与 gridpath-server）\n\
         用法:\n\
           gridpath-diff --ref <URL> --cand <URL> [选项]\n\
         示例:\n\
           gridpath-diff --ref http://127.0.0.1:8081/ --cand http://127.0.0.1:8080/ --maps ./maps --count 200\n\
           gridpath-diff --ref http://127.0.0.1:8081/ --cand http://127.0.0.1:8080/ --replay capture.jsonl\n\
         选项:\n\
           --ref <URL>       基准服务端地址\n\
           --cand <URL>      待验证服务端地址（如 gridpath-server）\n\
           --maps <DIR>      用于自动生成随机用例的地图目录\n\
           --count <N>       自动生成用例数（默认 100）\n\
           --seed <N>        随机种子（默认 2026）\n\
           --replay <JSONL>  直接回放 capture.jsonl 中录制的真实客户端请求\n\
           --help            显示帮助"
    );
}

#[tokio::main]
async fn main() {
    let mut ref_url: Option<String> = None;
    let mut cand_url: Option<String> = None;
    let mut map_dir = detect_default_map_dir();
    let mut count: usize = 100;
    let mut seed: u64 = 2026;
    let mut replay_path: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_usage();
                return;
            }
            "--ref" => ref_url = args.next(),
            "--cand" => cand_url = args.next(),
            "--maps" => {
                if let Some(v) = args.next() {
                    map_dir = PathBuf::from(v);
                }
            }
            "--count" => {
                if let Some(v) = args.next() {
                    count = v.parse().unwrap_or(100);
                }
            }
            "--seed" => {
                if let Some(v) = args.next() {
                    seed = v.parse().unwrap_or(2026);
                }
            }
            "--replay" => replay_path = args.next().map(PathBuf::from),
            other => {
                eprintln!("未知参数: {other}");
                print_usage();
                std::process::exit(2);
            }
        }
    }

    let (Some(ref_url), Some(cand_url)) = (ref_url, cand_url) else {
        eprintln!("错误：必须同时指定 --ref 和 --cand");
        print_usage();
        std::process::exit(2);
    };

    let cases: Vec<DiffCase> = if let Some(path) = replay_path {
        match load_captured_exchanges(&path) {
            Ok(records) => records
                .into_iter()
                .enumerate()
                .filter(|(_, r)| {
                    r.method.eq_ignore_ascii_case("POST") && !r.raw_body_utf8.is_empty()
                })
                .map(|(i, r)| DiffCase {
                    label: format!("replay#{i} ({})", r.timestamp),
                    payload: r.raw_body_utf8,
                })
                .collect(),
            Err(err) => {
                eprintln!("读取录包文件 '{}' 失败: {err}", path.display());
                std::process::exit(1);
            }
        }
    } else {
        let store = MapStore::load_directory(&map_dir);
        if store.layers.is_empty() {
            eprintln!("地图目录 '{}' 下未找到 T1.bmp..T6.BMP", map_dir.display());
            std::process::exit(1);
        }
        generate_diff_cases(&store, count, seed)
    };

    if cases.is_empty() {
        eprintln!("没有可执行的对拍用例");
        std::process::exit(1);
    }

    println!(
        "开始差分对拍: {} 条用例 | 基准={} vs 候选={}",
        cases.len(),
        ref_url,
        cand_url
    );

    let report = run_diff_suite(&ref_url, &cand_url, &cases).await;
    let rate = if report.total > 0 {
        (report.matched as f64) * 100.0 / (report.total as f64)
    } else {
        0.0
    };
    let speedup = if report.cand_avg_ms > 0.0 {
        report.ref_avg_ms / report.cand_avg_ms
    } else {
        0.0
    };

    println!("\n=== 差分对拍报告 ===");
    println!(
        "总用例: {} | 一致: {} ({:.2}%) | 不一致: {} | 传输错误: {}",
        report.total, report.matched, rate, report.mismatched, report.errors
    );
    println!(
        "基准耗时: avg={:.3} ms, p95={:.3} ms",
        report.ref_avg_ms, report.ref_p95_ms
    );
    println!(
        "候选耗时: avg={:.3} ms, p95={:.3} ms (加速比: {:.2}x)",
        report.cand_avg_ms, report.cand_p95_ms, speedup
    );

    if !report.mismatches.is_empty() {
        println!("\n前 {} 条差异明细:", report.mismatches.len().min(20));
        for m in report.mismatches.iter().take(20) {
            println!(
                "  [#{} {}] payload='{}'\n    ref ='{}'\n    cand='{}'",
                m.index, m.label, m.payload, m.reference_response, m.candidate_response
            );
        }
        std::process::exit(1);
    }
}
