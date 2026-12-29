# GridPath Server

跨平台 Rust **A\* 网格寻路 HTTP 服务端 + 可视化桌面调试工具**，纯 Rust 零 `unsafe` 实现，原生支持 macOS（Apple Silicon / Intel）与 Windows（x64）。

## 核心特性

- **高性能 8 方向 A\* 寻路引擎**：
  - 8 方向移动（W / NW / N / NE / E / SE / S / SW），严格禁止斜穿墙角（斜向移动要求相邻两个正交格均非 `0xFF` 障碍）；
  - 直线代价 `10`、斜线代价 `14`，并累加地形差值 `|grid[cur] - grid[next]|`；
  - 默认 `Manhattan × 10（兼容模式）` 启发式，并可随时切换标准八方向 `Octile`；
  - 二进制最小堆 + `O(1)` 代数戳复用工作区，单次 1920×1080 大图寻路微秒～毫秒级响应。
- **兼容原版 `AA` POST 协议 + 扩展 JSON 接口**：
  - 原版协议：`POST /`，请求体 `AA-<层数>-<起点x>-<起点y>-<目标1x>,<目标1y>|<目标2x>,<目标2y>|...`，响应纯文本 UTF-8 最优目标坐标 `x,y`（无可达目标或非法请求安全返回 HTTP 200 空串）；
  - 默认开启 `1..=50` 步早停兼容与同距离先到先胜平局规则，所有图层预加载到只读内存，多并发跨层无锁竞争；
  - 扩展接口：`GET /health`、`POST /api/path`、`POST /api/nearest`。
- **3 个可执行产物**：
  1. `gridpath-server`：`eframe`/`egui` 桌面一体化应用（HTTP 启停、6 层 1920×1080 地图缩放/点选画板、实时日志、快捷 `AA` 协议测试、内置差分对拍弹窗）；
  2. `gridpath-headless`：无图形界面命令行服务端，适合无显卡 Windows 虚拟机或后台常驻；
  3. `gridpath-diff`：差分对拍验收工具，支持自动生成多场景用例或 `--replay capture.jsonl` 回放真实录制请求。

## 快速使用（下载 Release 成品）

从 GitHub **Releases** 下载对应平台安装包：
- Windows：`gridpath-server-<tag>-windows-x64.zip`（解压后双击 `gridpath-server.exe`）
- macOS (Apple Silicon)：`gridpath-server-<tag>-macos-arm64.dmg`
- macOS (Intel)：`gridpath-server-<tag>-macos-x64.dmg`

macOS 双击 `.dmg` 挂载后，将 `GridPath Server.app` 拖入 `Applications` 即可像原生桌面应用一样双击启动；镜像内的 `cli/` 目录同时附带 `gridpath-headless` 与 `gridpath-diff` 命令行工具。

> macOS 首次打开未公证应用如遇系统拦截，请在终端执行一次：`xattr -dr com.apple.quarantine "/Applications/GridPath Server.app"`

将你的地图文件（`T1.bmp`～`T6.BMP` 或 `.png` / `.dat` / `.cmap` / `.amap`）放在程序同目录 / `.app` 同级 `maps/` 子目录，或启动后在左侧「地图图层」中选择目录：
- 桌面版：直接双击 `GridPath Server.app`（macOS）或 `gridpath-server.exe`（Windows）
- 无头版：`./gridpath-headless --port 8080 --maps ./maps`

## 本地源码构建

```bash
cargo build --release
cargo test --release
```

支持通过环境变量 `GRIDPATH_MAP_DIR` 指定地图目录，或复制 `config.example.toml` 为 `config.toml`（已被 `.gitignore` 忽略）自定义本地配置。默认按顺序自动探测：`./maps`、当前目录及可执行文件所在目录。

## HTTP 接口示例

```bash
# 健康检查
curl http://127.0.0.1:8080/health

# 原版兼容 POST 协议
curl -X POST http://127.0.0.1:8080/ -d "AA-1-700-540-1200,540|760,540|10,10"

# 扩展 JSON 单路径查询
curl -X POST http://127.0.0.1:8080/api/path \
  -H "Content-Type: application/json" \
  -d '{"layer":1,"start":[700,540],"end":[1200,540]}'
```

## 差分对拍与原始请求录包

```bash
# 对比旧版服务端 (8081) 与新版 gridpath-server (8080)
./gridpath-diff --ref http://127.0.0.1:8081/ --cand http://127.0.0.1:8080/ --maps ./maps --count 200

# 回放真实录制的 JSONL 请求
./gridpath-diff --ref http://127.0.0.1:8081/ --cand http://127.0.0.1:8080/ --replay capture.jsonl
```

## 自动发版流水线（GitHub Actions）

推送任意 `v*` 标签即自动并行编译 Windows x64、macOS arm64、macOS x64 并发布到 GitHub Releases（附带 `SHA256SUMS.txt`）：

```bash
git tag v0.1.0
git push origin v0.1.0
```
