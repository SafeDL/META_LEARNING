# Windows 本机 + Google Colab 高速协同实验工作流（R2 攻坚与公有仓库保密版）

本文档记录 `META_LEARNING`（`risk-manifold-transfer`）在 **Windows 本机（免 WSL2）** 下，面向**公有 GitHub 仓库保密要求**与大规模实验四目标（充分利用云端算力、极限压缩通信、释放本机压力、预防 12h / 24h 自动收回），采用 **全私有 Google Drive 单总线 + 原子分片断点续跑** 协同推进新版 [current_exp.md](current_exp.md)（v3：`Wave 1 → Wave 2 → Wave 3`）的完整工程规范。

---

## 1. 公有仓库保密边界与账号/目录隔离配置

> **公有仓库保密红线**：本项目远端 `https://github.com/SafeDL/META_LEARNING.git` 为**公有仓库**。未发表算法代码（`P0-1..P0-4`、`U1 v2`、`U2-A/B`、后续 `r2_upgrade`）、未发表实验计划（`docs/current_exp.md`）、论文草稿（`manuscript/`）与文献 PDF（`docs/references/`）**严禁推送到公有 `SafeDL/META_LEARNING`**；仅在论文定稿或准备开源发布时按清洁规范手工整理提交。

开发与实验期默认采用 **全私有 Google Drive 单总线** 传输代码快照、只读数据底座与实验输出，不依赖公有 GitHub，也无需配置 GitHub PAT（若未来有跨机协作需求，仅允许另建独立私有 GitHub 镜像库，并将 PAT 仅存于 **Colab Secrets**）。

| 配置项 | 取值 | 备查链接 / 说明 |
|---|---|---|
| **Google AI Pro / Colab / Drive 账号** | `jiangzm22@gmail.com` | https://colab.research.google.com/ · https://drive.google.com/ |
| **已建好的 GCP 项目** | `drivingvideo-460813` | https://console.cloud.google.com/home/dashboard?project=drivingvideo-460813 |
| **可复用 rclone OAuth 客户端** | `rclone-linux-crave`；Client ID：`482905200846-revfo9q6tcs2qr79hk8s9s6bve6scrng.apps.googleusercontent.com` | 查看/复制 Client Secret：https://console.cloud.google.com/auth/clients?project=drivingvideo-460813 |
| **OAuth 受众 / Drive API（已配好）** | 测试用户已含 `jiangzm22@gmail.com` | https://console.cloud.google.com/auth/audience?project=drivingvideo-460813 · https://console.cloud.google.com/apis/library/drive.googleapis.com?project=drivingvideo-460813 |
| **本项目 Drive 根目录** | `gdrive:meta-learning-av-testing` | Colab 内挂载路径：`/content/drive/MyDrive/meta-learning-av-testing` |
| **本项目实验命名前缀** | `rmt-win-`（本轮新增统一用 `rmt-win-r2-`，如 `rmt-win-r2-w1a`） | 区分项目与 Windows 工作站，严禁与另一台工作站混名 |
| **隔离禁止目录** | `gdrive:av-causal-risk` | 脚本层已硬拦截，严禁在本仓库中读写该目录 |

> **凭证安全边界**：本文档与仓库脚本仅保存非敏感的 `Client ID`。`Client Secret` 与长期 `refresh_token` 仅保存在本机 `%APPDATA%\rclone\rclone.conf` 中，**严禁贴入聊天、写入仓库文件、打进代码压缩包或提交到 Git**（`.gitignore` 已忽略 `rclone.conf` 与 `*.rclone.conf`）。

---

## 2. 本机环境、OAuth 初始化与通道自检

官方 `google-colab-cli` 依赖 POSIX 专属模块 `termios`/`tty`，**不支持原生 Windows PowerShell 直接运行**。本机免 WSL2，固定采用：

- **本地数据总线**：Windows 原生 `rclone`（`winget install --id Rclone.Rclone --exact`）。
- **远程计算**：浏览器 Colab（https://colab.research.google.com/）或 VS Code / Antigravity IDE 的 `Google.colab` 扩展。

### 2.1 初始化与状态检查

若本机已配通 `rclone` 且 `gdrive:meta-learning-av-testing` 下四个标准子目录已存在，直接执行状态检查即可跳过授权：

```powershell
# 检查本机 rclone 与云端隔离目录状态
.\scripts\colab_sync.ps1 -Action status
```

首次授权或迁移新机器时运行交互式初始化（若无图形浏览器可附加 `-NonInteractiveBrowser`）：

```powershell
.\scripts\colab_auth_init.ps1
```

按提示从 GCP 凭证页复制 `Client Secret` 粘贴（不回显、不落盘到仓库），登录 `jiangzm22@gmail.com` 完成 OAuth 授权，脚本会自动创建 `checkpoints`、`datasets`、`logs`、`metrics` 四个子目录。

### 2.2 端到端冒烟验证

1. 在浏览器或 VS Code 连接 Colab 运行时，新建 Notebook（命名以 `rmt-win-` 开头）。
2. 挂载 Drive 并设置隔离变量：

```python
import os
from google.colab import drive

drive.mount("/content/drive")
os.environ["COLAB_DRIVE_ROOT"] = "/content/drive/MyDrive/meta-learning-av-testing"
os.environ["COLAB_EXP_NAME"] = "rmt-win-smoke"
```

3. 运行 [scripts/colab_smoke_test.py](../scripts/colab_smoke_test.py)，确认输出 `[OK] Drive 挂载与写入校验通过` 及 GPU/CPU 规格。
4. 在本机拉回回执确认双向连通：

```powershell
.\scripts\colab_sync.ps1 -Action pull -Subdir logs -ExpName rmt-win-smoke -LocalPath .\cache\colab_pull\rmt-win-smoke
```

---

## 3. 云端现存无损底座盘点与 `< 5 MB` 增量代码策略（本轮零重传大底座）

> **核心原则（完整保真优先于传输体积 + 无损归档防 API 限流）：** 凡实验、复算或联合分布检验所需的封存输入，一律按仓库原目录结构与原字节无损打包为未压缩、确定性 `.tar` 分卷上传，确保 Colab 容器本地 SSD 解压后直接通过原生 `sha256_file` 校验，**严禁为省空间删字段、改格式或牺牲保真度**。仅排除完全不参与云端计算的无关内容（`cache/`、`manuscript/`、`figures/`、`docs/references/` 及确实不读取的航拍栅格/地图）。

### 3.1 2027-01-02 实测 Drive `datasets/` 已就绪资产清单（全部永久复用，无需重传）

| Drive `datasets/` 目录 | 内容与用途 | 状态 / 体积 |
|---|---|---|
| `rmt-win-base-history` | 历史专用只读底座（`32,249` 文件 / `442.8 MB`，1 卷 `488.3 MB`，零目标真值） | **已就绪**（永久复用） |
| `rmt-win-base-targets` | 目标真值与自然驾驶观测底座（`356,765` 文件 / `17.93 GB`，13 卷 `18.37 GB`） | **已就绪**（永久复用） |
| `rmt-win-sim-env` | MetaDrive `0.4.3`（git `85e5dadc`）物理仿真源码 + 已登记权重（`1,963` 文件 / `410.7 MB`，1 卷） | **已就绪**（已通过无头冒烟） |
| `rmt-win-sim-smoke` | `scripts/colab_sim_smoke.py` 仿真冒烟清单 | **已就绪** |
| `rmt-win-code` | 纯源码快照（`< 1 MB` `.tar.gz` + `code_manifest.json`） | **每次改码重推（数秒）** |
| `rmt-win-phase2a` · `rmt-win-phase2b` | 前序 `Phase 2A/2B` 任务清单归档 | **已完结保留** |
| `rmt-win-p31` · `rmt-win-p31-reg` | `E3` 全新互斥自然物理池（含 10 万步 `TD3-Fresh` 与盲筛登记，本轮 `R2-W2A` 直接挂载！） | **已就绪**（`W2A` 复用） |
| `rmt-win-p32` · `rmt-win-p33` · `rmt-win-p33-tight` | `E1` 四层重抽底座与 `E2` 12 维强耦合基准池 | **已就绪**（`W2C` 复用） |

> **本轮 `R2` 攻坚通信开销：** 上述 12 项大底座**零重传**；日常仅更新 `< 1 MB` 的 `rmt-win-code` 与 `< 100 KB` 的 `rmt-win-r2-*` 分片清单（仅当 `W1C` 需全量原生 25 Hz 航拍 CSV 或 `W1D` 需补挂 `side_encroachment` 逐帧轨迹时，按需各自新增 1 个轻量只读 `.tar` 附加包 `datasets/rmt-win-r2-natcsv/`、`datasets/rmt-win-r2-pa-traj/`）。严格禁止上传 `cache/`、`manuscript/`、`figures/`、`docs/`、`rclone.conf` 与任何敏感密钥。

### 3.2 Drive 标准四子目录与命名约束

| Drive 路径 | 职责与内容 | 上传 / 拉取频次 |
|---|---|---|
| `datasets/rmt-win-*/` | 只读无损 `.tar` 底座、代码快照与轻量任务清单（`manifest.json`） | 大底座永久复用；`code`/清单按需秒传 |
| `checkpoints/rmt-win-r2-<mod>/` | 本轮云端原子断点分片 `shard_k.json.gz`、`shard_k.done.json` 与 `progress.json` | 过闸门后按需 `pull` 归档 |
| `metrics/rmt-win-r2-<mod>/` | 紧凑聚合指标 JSON / CSV 摘要（通常 `< 5 MB`） | 每模块完成后优先 `pull` 决策 |
| `logs/rmt-win-r2-<mod>/` | 冒烟回执、运行日志与硬件/环境指纹元数据 | 按需 `pull` 核验与排障 |

### 3.3 仿真底座使用方法（Linux Python 3.10 无头环境）

`R2-W1A..W1D` 纯数值/轨迹解析分片遵循**零 `gym/metadrive` 兼容原则**，直接运行于 Colab 现役系统 Python/PyTorch 镜像。仅 `R2-W2A / R2-W2B`（及可选 `W2C` 的 `MD-S3` 重抽）须挂载 `rmt-win-sim-env`（`colab_launcher.ipynb` 置 `MOUNT_SIM_ENV = True`，`HighwayEnv` 不上传由 `pip` 锁 `1.9.1`）：

```bash
uv venv --python 3.10 /content/venv_sim
uv pip install --python /content/venv_sim/bin/python panda3d==1.10.16 panda3d-gltf==0.13 gymnasium==0.29.1 gym==0.26.0 highway-env==1.9.1 stable-baselines3==2.3.0 torch numpy scipy pyyaml pillow opencv-python-headless shapely requests matplotlib yapf tqdm progressbar lxml psutil filelock Pygments mediapy pygame
# 暂存底座后（runner.stage_sim_env：SHA-256 校验 -> 安全解包）
uv pip install --python /content/venv_sim/bin/python --no-deps -e /content/work/_sim/metadrive
```

`colab_runner.py run --mount-sim-env --sim-python /content/venv_sim/bin/python` 自动解压 `sim_src/metadrive/` 至 `work/_sim/metadrive`、权重至暂存仓库 `cache/metadrive_agents/` 并加入 `PYTHONPATH`。物理分片输出须含 `nonfinite`/`new_physical_calls`，回拉验核须加 `verify-pull --allow-physical`。

**已通过之 Colab 无头冒烟校准记录（2027-01-01，供本轮直接参照）：** Colab 高 RAM CPU 运行时（`Ubuntu 24.04.5 LTS`、`8 vCPU`、`Python 3.10.22`、`Panda3D 1.10.16`、`MetaDrive 0.4.3`）一次完成 4 回合 / 234 步冒烟（`exit 0`，`64.17 s`），`8/8` 登记权重 SHA-256 一致，`4/4` 布尔碰撞/离路/步数 `100%` 一致，`233/234` 步满足 `rtol=1e-4, atol=1e-4`；仅撞击帧因 Windows MSVC vs Linux GCC Bullet 3D 冲量舍入差 `0.26 mm`。实测吞吐 **`176.5 steps/s`**（本机 `380.9 steps/s`），**单进程系统峰值 RAM `29.74 GB / 50.99 GB`**。

### 3.4 非破坏性同步命令模板（仅 `rclone copy`）

[scripts/colab_sync.ps1](../scripts/colab_sync.ps1) 硬性禁止 `sync --delete`、`purge`、`move`，并拦截非 `rmt-win-` 前缀与 `av-causal-risk`。大包或新清单先加 `-DryRun`：

```powershell
# 1. 推送本轮纯源码快照与任务清单（先 DryRun 演练再实传）
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-code -LocalPath .\cache\colab_bundle\rmt-win-code -DryRun
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-r2-w1a -LocalPath .\cache\colab_bundle\rmt-win-r2-w1a -DryRun

# 2. 按需拉回本轮各模块产物（先小体积 metrics，过闸门后再拉 checkpoints）
.\scripts\colab_sync.ps1 -Action pull -Subdir metrics     -ExpName rmt-win-r2-w1a -LocalPath .\cache\colab_pull\rmt-win-r2-w1a\metrics
.\scripts\colab_sync.ps1 -Action pull -Subdir checkpoints -ExpName rmt-win-r2-w1a -LocalPath .\cache\colab_pull\rmt-win-r2-w1a\checkpoints
```

---

## 4. 主动调动减负、MetaDrive 内存纪律与防 12h / 24h 收回协议

### 4.1 主动调动云端算力与短冒烟净加速门槛

1. **开启新重活前优先探测云端：** 按 **`A100 / L4 → High-RAM CPU / T4`** 顺序优先检查可用 Colab 机型与并发余量；只要端到端净效率为正，**优先将 100% 独立分片卸载到 Colab**，释放本机 `i9-14900K + RTX 4090 D`。
2. **短冒烟净加速门槛 + 果断回退：** 新机型首次接活先跑 1 个短分片（如 `--shard-mod 0/12`），将暂存解压、执行与拉回一并计入总墙钟；若仅剩 2 核弱机致 CPU 密集分片慢 `4×–12×` 且本机未满载，立即停止派发并释放运行时，避免空耗算力单元。
3. **MetaDrive 内存与同构环境硬纪律（基于 2027-01-01 实测）：**
   - 凡 `MetaDrive` 物理仿真任务（`R2-W2A`、`R2-W2B`），**单容器并发 worker 封顶 `<= 2–3`**（防止单进程 `~30 GB` 峰值引发 `51 GB` 高 RAM 容器 OOM），改用 **`2–4` 台 Colab 实例传 `--shard-mod 0/K..(K-1)/K` 横向并发**提速；
   - **同构采集原则：** 单个全新物理池（`W2A` 10 单元、`W2B` `MD-S4` 均匀池、`W2B` `MD-S2` 历史重标）全部分片均在 Linux Colab 同构环境内完成采集，消除跨 OS 撞击帧 `0.26 mm` 舍入边界。

### 4.2 已放宽的工程复现锁（支持混机/混卡高效协同）

1. **默认允许跨设备 / 跨 GPU 族 / 跨 OS 混跑与混拼：** 本机 Windows 与 Colab Linux（`A100 / L4 / T4 / High-RAM CPU`）可共同分担同一零仿真实验的不同分片；`hardware` 仅作溯源记录（`colab_runner.py verify-pull` 默认 `allow_mixed_hardware=True`，仅显式传 `--strict-same-hardware` 才阻断）。
2. **跨硬件浮点放宽为数值近似：** 不同 OS / CUDA / PyTorch 间浮点轨迹或重训权重按 **`np.allclose(rtol=1e-4, atol=1e-4)`** 校验（布尔碰撞标签、查询互斥、单分片内独立 `NumPy < 1e-12` 复算与整块统计 `< 1e-12` 仍刚性执行）。
3. **唯一单硬件例外：** 论文声明硬件强绑定的受控单线程墙钟测速基准（含本轮 `R2-W1B` 的 3 种子锁单线程 `RQ1` 复核与 `Ours-Lite` 8 进程并发 `RQ1` 墙钟）**仍须在本机固定硬件完成**。

### 4.3 防 12h / 24h 自动收回的“零白跑”执行协议

1. **高速本地盘计算（杜绝 FUSE 小文件 I/O）：** 启动后一次性将 `rmt-win-code` 与当次所需 `.tar` 分卷拷入容器 SSD `/content/work/_stage/`，逐卷校验 SHA-256、安全解包至 `/content/work/` 后立即删临时 `.tar`，再按 `inputs_sha256.json` 核验。严禁在 `/content/drive/` 上高频读写零散小文件。
2. **声明式原子分片 + 幂等断点续跑：** 将任务切分为 `15–30 min/片` 的独立分片 `shard_000..shard_N`。重启自动扫描 Drive `checkpoints/rmt-win-r2-<mod>/shards/` 中已带有效 `.done.json` 的分片直接跳过，断连重连执行同一命令即可自动续跑。
3. **原子提交防半截文件：** `/content/work/out/` 算 `sha256` → 写入 Drive `shard_k.json.gz.tmp` → 校验一致后 `os.replace` 原子重命名 → 最后落盘 `shard_k.done.json`（含 `sha256`、`paid_feedback_hash`、硬件指纹与耗时）。异常断连残留的 `*.tmp` 下次自动忽略重跑。
4. **贴顶软超时优雅自停：** 12h 档运行时建议 `--max-wall-hours 11.2`，24h 档 Pro/Pro+ 建议 `--max-wall-hours 23.0`。每完成一片检查剩余时间，超限或不足下一片则刷新 `progress.json`、执行 `drive.flush_and_unmount()` 并打印 `[CHECKPOINT_STOP]`。
5. **多实例无锁静态并发：** 大任务可同时开 `K` 台实例各自传入 `--shard-mod 0/K..(K-1)/K` 无锁并发；完成后立即断开并删除闲置运行时防空耗配额。

---

## 5. 面向 `docs/current_exp.md`（v3）的 R2 攻坚协同执行剧本

> **前序归档：** 原 `v2` 方案的 `Phase 1 (P0-1..P0-4, P0-1b)`、`Phase 2A (U1 v2/U2)`、`Phase 2B (P2-1..P2-3)` 与 `Phase 3 (E1–E3)` 已全部完结验核入库，精简记录见 [EXPERIMENTS.md](EXPERIMENTS.md) 第 11 节。以下为本轮面向 Reviewer 2 突破的 **`Wave 1 → Wave 2 → Wave 3`** 卸载剧本。

| 波次 / 模块 | `ExpName` | 云端挂载底座（全部已就绪或轻量附加） | 推荐机型与并行分片 | 本机分工与验核参数 |
|---|---|---|---|---|
| **Wave 1 · `R2-W1A`**（`C-SK32`、`C-ARD`、`B0-MatchedAmp`、`J2` 全对照） | `rmt-win-r2-w1a` | `base-history`, `base-targets`, `code`（零物理仿真） | `L4 / A100` 或 `High-RAM CPU`；`6–12` 片，`--max-wall-hours 11.2` | **零计算**；仅回拉与标准 `verify-pull` |
| **Wave 1 · `R2-W1B`**（`Ours-Lite` `RQ2`/并发 + 多种子计时 + $10^5$ 内存原型） | `rmt-win-r2-w1b` | `base-history`, `base-targets`, `code`（零物理仿真） | 云端 `High-RAM CPU` `4–6` 片跑 `RQ2` 回放与 $10^5$ 原型 | **唯一本机计算：** 3 种子锁核单线程 `RQ1` 与 `Ours-Lite` 8 进程并发 `RQ1` 墙钟 + 平台 A 真实变长早撞回放 |
| **Wave 1 · `R2-W1C`**（`1/5/25 Hz` 混叠、`rounD` 圆弧偏差、GMM 敏感性） | `rmt-win-r2-w1c` | `base-targets`, `code`（按需补传 `r2-natcsv` 轻量原生 CSV 卷） | `High-RAM CPU` `1–2` 片 | **零计算**；标准 `verify-pull` |
| **Wave 1 · `R2-W1D`**（对称 RSS/`TTC-PET`、`3A-asym`、`MD-S2` `(q,ρ)`） | `rmt-win-r2-w1d` | `base-history`, `base-targets`, `code` + 轻量 `r2-pa-traj`（`side_encroachment` 逐帧轨迹） | `L4` 或 `High-RAM CPU` `2–4` 片 | **零计算**；标准 `verify-pull` |
| **Wave 2 · `R2-W2A`**（`E3` 6 新架构 10 过闸单元，12,000 次仿真） | `rmt-win-r2-w2a` | `sim-env`, `p31-reg`, `base-history`, `code` | `2–4` 台 `High-RAM CPU`，`10` 片，`worker<=2–3`（同构 Linux Colab） | **零计算**；`verify-pull --allow-physical` |
| **Wave 2 · `R2-W2B`**（`MD-S4` 均匀域池 + `Stratum-First` + `MD-S2` 对向 RSS 重放） | `rmt-win-r2-w2b` | `sim-env`, `base-history`, `base-targets`, `code` | `2–4` 台 `High-RAM CPU`，`12` 片，`worker<=2–3`（同构 Linux Colab） | **零计算**；`verify-pull --allow-physical` |
| **Wave 2 · `R2-W2C`**（可选：`E1` 补 `B2/B4/B2FB`；按配额补 `MD-S3` 重抽） | `rmt-win-r2-w2c` | `p32`, `base-history`, `code`（可选 `sim-env`） | `High-RAM CPU` `2–4` 片 | **零计算**；按需加 `--allow-physical` |
| **Wave 3**（收口融合与盲审） | — | 不再依赖云端算力 | 本机 | 四道验核入库 → `EXPERIMENTS.md` §12 → 增量融合文稿 → 五道门禁 → 三路互盲复审 |

---

## 6. 本机四道入库验核与永不放宽的硬底线

任何来自 Colab 的产物**严禁直接覆盖本地 `results/` 既有封存目录**，须先 `rclone copy` 拉回至隔离暂存区 `cache/colab_pull/rmt-win-r2-<mod>/`，按顺序通过四道验核后方可原子晋升至 **`results/manifold_transfer/r2_upgrade/<mod>/`**：

1. **来源、隔离与硬件溯源核验（默认放宽混机）：** 检查 `code_manifest.json`、`inputs_sha256.json`、`paid_feedback_hash` 完整无篡改；收集各分片 `hardware` 写入 `hardware_provenance`（默认 `allow_mixed_hardware=True`，跨机/跨卡仅记录告警，仅显式传 `--strict-same-hardware` 才阻断）。
2. **隔离与数值红线核验（硬底线不放宽）：** 断言 `Wave 1` 各模块 `new_physical_calls == 0`、`Wave 2` 带 `--allow-physical` 并逐笔核对仿真账目；全局 `nonfinite == 0`、纯二值通道 `RSS` 泄露为 `0`、布尔标签与互斥约束零违背。
3. **本机独立 `NumPy` 复算（分片内严格 + 跨机近似）：** 单分片内部逐步独立复算保持 `< 1e-12`；跨 OS / 跨卡 / 跨 PyTorch 版本的浮点重放对比采用 `np.allclose(rtol=1e-4, atol=1e-4)`。
4. **回归测试与临时清理：** 运行对应 `pytest` 契约测试并更新汇总报告；正式归档确认无误后按 `docs/CLEAN.md` 清理本地 `cache/colab_pull/` 与 `cache/colab_bundle/` 中可再生成的中转包（云端 Google Drive 大底座永久保留，严禁擅自删除）。

> **永不放宽的硬底线汇总：** ① 科研诚信与隔离（`docs/INVARIANTS.md` 零目标泄露、外部基线原貌冻结、全量正负结果透明、`new_physical_calls` 记账边界、`nonfinite == 0`、单分片复算及统计聚合 `< 1e-12`）；② 账号、目录与保密隔离（`gdrive:meta-learning-av-testing`、`rmt-win-` 前缀、禁 `av-causal-risk`、禁推公有 `SafeDL/META_LEARNING`、禁明文 OAuth/PAT、禁止 `rclone sync --delete/purge/move`、暂存区验核后再晋升）。

---

## 7. 多工作站配额管理与未来 WSL2 扩展

- **共享算力单元管理：** 两台工作站共享 `jiangzm22@gmail.com` 的 Colab 算力单元，启动 Wave 2 多实例横向并行前先留意配额余额；阶段完成或触发 `[CHECKPOINT_STOP]` 落盘后及时断开并删除闲置运行时，避免空耗。所有本项目输出严格使用 `rmt-win-` 前缀，与 `av-causal-risk` 完全隔离。
- **未来扩展（WSL2 + `google-colab-cli`）：** 若后续希望无浏览器命令行直调 Colab GPU，可在 Windows 安装 WSL2 Ubuntu 后安装 `uv`、`rclone` 与 `uv tool install --python 3.12 google-colab-cli`，继续复用同一 Drive 根目录 `gdrive:meta-learning-av-testing` 并在创建会话时加 `-s rmt-win-r2-<mod>` 前缀。
