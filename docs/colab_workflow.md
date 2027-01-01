# Windows 本机 + Google Colab 高速协同实验工作流（公有仓库保密版）

本文档记录 `META_LEARNING`（`risk-manifold-transfer`）在 **Windows 本机（免 WSL2）** 下，面向**公有 GitHub 仓库保密要求**与大规模实验四目标（充分利用云端算力、极限压缩通信、释放本机压力、预防 12h / 24h 自动收回），采用 **全私有 Google Drive 单总线 + 原子分片断点续跑** 运行远程 Colab 实验的完整工程规范。

---

## 1. 公有仓库保密边界与账号/目录隔离配置

> **公有仓库保密红线**：本项目远端 `https://github.com/SafeDL/META_LEARNING.git` 为**公有仓库**。未发表算法代码（`P0-1..P0-4`、`U1 v2`、`U2-A/B`）、未发表实验计划（`docs/current_exp.md`）、论文草稿（`manuscript/`）与文献 PDF（`docs/references/`）**严禁推送到公有 `SafeDL/META_LEARNING`**；仅在论文定稿或准备开源发布时按清洁规范手工整理提交。

开发与实验期默认采用 **全私有 Google Drive 单总线** 传输代码快照、只读数据底座与实验输出，不依赖公有 GitHub，也无需配置 GitHub PAT（若未来有跨机协作需求，仅允许另建独立私有 GitHub 镜像库，并将 PAT 仅存于 **Colab Secrets**）。

| 配置项 | 取值 | 备查链接 / 说明 |
|---|---|---|
| **Google AI Pro / Colab / Drive 账号** | `jiangzm22@gmail.com` | https://colab.research.google.com/ · https://drive.google.com/ |
| **已建好的 GCP 项目** | `drivingvideo-460813` | https://console.cloud.google.com/home/dashboard?project=drivingvideo-460813 |
| **可复用 rclone OAuth 客户端** | `rclone-linux-crave`；Client ID：`482905200846-revfo9q6tcs2qr79hk8s9s6bve6scrng.apps.googleusercontent.com` | 查看/复制 Client Secret：https://console.cloud.google.com/auth/clients?project=drivingvideo-460813 |
| **OAuth 受众 / Drive API（已配好）** | 测试用户已含 `jiangzm22@gmail.com` | https://console.cloud.google.com/auth/audience?project=drivingvideo-460813 · https://console.cloud.google.com/apis/library/drive.googleapis.com?project=drivingvideo-460813 |
| **本项目 Drive 根目录** | `gdrive:meta-learning-av-testing` | Colab 内挂载路径：`/content/drive/MyDrive/meta-learning-av-testing` |
| **本项目实验命名前缀** | `rmt-win-`（例如 `rmt-win-smoke`、`rmt-win-p01`） | 区分项目与 Windows 工作站，严禁与另一台工作站混名 |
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

1. 在浏览器或 VS Code 连接 Colab GPU 运行时，新建 Notebook（命名以 `rmt-win-` 开头）。
2. 挂载 Drive 并设置隔离变量：

```python
import os
from google.colab import drive

drive.mount("/content/drive")
os.environ["COLAB_DRIVE_ROOT"] = "/content/drive/MyDrive/meta-learning-av-testing"
os.environ["COLAB_EXP_NAME"] = "rmt-win-smoke"
```

3. 运行 [scripts/colab_smoke_test.py](../scripts/colab_smoke_test.py)，确认输出 `[OK] Drive 挂载与写入校验通过` 及 GPU 型号/显存。
4. 在本机拉回回执确认双向连通：

```powershell
.\scripts\colab_sync.ps1 -Action pull -Subdir logs -ExpName rmt-win-smoke -LocalPath .\cache\colab_pull\rmt-win-smoke
```

---

## 3. 完整保真无损 `.tar` 分卷底座与 `< 5 MB` 轻量代码快照（必要数据不打折扣，一次上传永久复用）

> **核心原则（完整保真优先于传输体积 + 无损归档防 API 限流）：** 凡实验、复算或联合分布检验所需的封存输入——包括历史档案、冻结权重、完整目标原生真值库与自然驾驶实际读取数据——**一律按仓库原目录结构与原字节无损打包为未压缩、确定性 `.tar` 分卷上传**（避免 Drive API 对数十万散装小文件 `~1.4 文件/秒` 限流），确保 Colab 容器本地 SSD 解压后直接通过原生 `sha256_file` 校验，**严禁为省空间删字段、改格式或牺牲保真度**。仅排除完全不参与云端计算的无关内容（`cache/`、`manuscript/`、`figures/`、`docs/references/` 及确实不读取的航拍栅格/地图）。

实测本机工程目录与已上云无损分卷体量如下：

| 对象 / 目录 | 文件数与源体积 | 分卷归档（已上传校验） | 处理策略 |
|---|---:|---:|---|
| `rmt-win-base-history`（历史专用底座） | `32,249` 文件 / `442.8 MB` | **1 卷** `488.3 MB`（`21.74 MB/s`） | 物理零目标真值，`assert_history_only` 100% 通过 |
| `rmt-win-base-targets`（目标与自然驾驶底座） | `356,765` 文件 / `17.93 GB` | **13 卷** `18.37 GB`（`68.80 MB/s`，约 `267 s`） | 含 `natural_dataset/` 实读 `455` 文件（`10.90 GB`）与完整 `results/` 现存登记原件；零航拍栅格 |
| `cache/` · `manuscript/` · `figures/` · `docs/` | `673 / 162 / 159 / 108 MB` | **禁止上传** | 本地缓存、未发表草稿、大图与文献 PDF |
| `rmt-win-code`（纯源码快照） | `434+` 文件 / `~3.1 MB` | **`< 1 MB` `.tar.gz`** | 每次改代码打包更新（数秒） |
| `rmt-win-sim-env`（MetaDrive 物理仿真底座） | `1,963` 文件 / `410.7 MB`（`391.6 MiB`） | **1 卷** 未压缩 `.tar` 约 `0.4 GiB` | MetaDrive `0.4.3`（git `85e5dadc`）源码 + 已登记权重；仅 Phase 3 等需物理仿真的任务挂载 |

> **零 `gym/metadrive` 纯数值云端兼容原则：** 面向 Colab 现役 Python/PyTorch 镜像（如 `Python 3.13 + PyTorch 2.14`），纯数值算法与历史留一分片脚本（如 `Phase 2A`）应零依赖 `gym`、`highway_env`、`metadrive`、`torch_geometric`，仅用标准库 + `numpy` + `scipy` + `torch` 与 POSIX 相对路径即可直接全速执行。

> **仿真底座例外条款（`rmt-win-sim-env`）：** 上条“零 `gym/metadrive`”仅约束纯数值分片。需要 MetaDrive 物理仿真的任务（Phase 3 新物理池与 RL 替补）另挂 `rmt-win-sim-env`，在 **Python 3.10 独立 venv** 中**无头**（`use_render=False`，无需显示设备）运行，不改动 Colab 系统 Python。`HighwayEnv` **不上传**，由 `pip` 锁定 `highway-env==1.9.1`。

### 3.1 Drive 标准四子目录与固定命名对象

| Drive 路径 | 职责与内容 | 上传 / 拉取频次 |
|---|---|---|
| `datasets/rmt-win-base-history/` | **完整保真只读底座 1（历史专用）：** 按原路径原字节无损上传全部必需的互斥历史档案、离线冻结模型与注册文件（`results/lifelong_transfer/joint_likelihood/models/*/`、`results/low_rate/*/models/`、`results/manifold_transfer/history/` 等），**物理不含任何目标真值**，从根源确保 `Phase 2A` 历史留一零目标泄露与原生 `sha256` 校验通过 | **全局仅上传 1 次**，永久复用 |
| `datasets/rmt-win-base-targets/` | **完整保真只读底座 2（目标真值与自然驾驶观测底座）：** 按原路径原字节无损上传 `Phase 1 / 2B` 必需的完整目标原生真值库、共享前缀、注册摘要以及必要 `natural_dataset/*/prepared/` 观测数组，**不删字段、不改格式、直接通过原生 `sha256` 校验**；仅排除无关过程产物 | **全局仅上传 1 次**，永久复用 |
| `datasets/rmt-win-code/` | **轻量开发态代码快照：** 仅含纯源码与 `pyproject.toml`（`< 5 MB`）及 `code_manifest.json`（本地 `git HEAD` + 逐文件 SHA-256）；**严禁包含 `manuscript/`、`docs/current_exp.md`、`rclone.conf`、`results/`、`natural_dataset/`** | 每次代码更新推送 1 次（数秒） |
| `datasets/rmt-win-sim-env/` | **MetaDrive 物理仿真底座（只读）：** ① `sim_src/metadrive/`：本机 `F:\PyCharm 2024.3.2\work\metadrive` 源码树（`MetaDrive 0.4.3`，git `85e5dadc`，剔除 `.git/.idea/__pycache__/*.pyc/*.pyd/*.dll/*.exe/*.egg-info`，`283 MiB`）；② `cache/metadrive_agents/` 白名单：`AIM`、`decisionforce_CoPO`、`OSRL`、`osrl_weights`、`TS2C`、`weight_audit` 以及旧 clone 中唯一的 `metadrive/metadrive/examples/ppo_expert/expert_weights.npz`，并核对 `controllers/metadrive/sources.json` 登记权重 SHA-256；**硬拦截** `runtime/`、`physics_runtime/`、Windows 二进制与敏感密钥正则。含 `inputs_sha256.json` 与 `volumes/`（单卷 `.tar` + `volume_manifest.json`） | **全局仅上传 1 次**；生成：`python scripts/colab_bundle.py build-sim-env` → `pack-sim-env` |
| `datasets/rmt-win-sim-smoke/` | 仿真冒烟清单 `manifest.json`（`colab_runner` 分片格式，指向 `scripts/colab_sim_smoke.py`） | 按需 |
| `checkpoints/rmt-win-<exp>/` | 云端原子断点分片 `shard_k.json.gz`、`shard_k.done.json`、进度表 `progress.json` 与 RL 滚动权重 | 确认过闸门后按需 `pull` 归档 |
| `metrics/rmt-win-<exp>/` | 紧凑聚合指标 JSON / CSV 摘要（通常 `< 5 MB`） | 每阶段完成后优先 `pull` 决策 |
| `logs/rmt-win-<exp>/` | 冒烟回执、运行日志与硬件/环境指纹元数据 | 按需 `pull` 核验与排障 |

#### 3.1.1 仿真底座使用方法（Linux Python 3.10 无头环境）

`colab_launcher.ipynb` 中置 `MOUNT_SIM_ENV = True`，notebook 依次执行（等价命令）：

```bash
uv venv --python 3.10 /content/venv_sim
uv pip install --python /content/venv_sim/bin/python panda3d==1.10.16 panda3d-gltf==0.13 gymnasium==0.29.1 gym==0.26.0 highway-env==1.9.1 stable-baselines3==2.3.0 torch numpy scipy pyyaml pillow opencv-python-headless shapely requests matplotlib yapf tqdm progressbar lxml psutil filelock Pygments mediapy pygame
# 暂存底座后（runner.stage_sim_env：SHA-256 校验 -> 安全解包）
uv pip install --python /content/venv_sim/bin/python --no-deps -e /content/work/_sim/metadrive
```

`colab_runner.py run --mount-sim-env --sim-python /content/venv_sim/bin/python` 会把 `sim_src/metadrive/` 解到 `work/_sim/metadrive`、权重解到暂存仓库 `cache/metadrive_agents/`（与 `controllers/metadrive/published.py` 的 `CACHE` 一致），并用该解释器执行分片、把 `work/_sim/metadrive` 加入 `PYTHONPATH`。分片输出须含 `nonfinite`/`new_physical_calls`，回拉验核需加 `verify-pull --allow-physical`。

**先冒烟再放量：** `scripts/colab_sim_smoke.py` 无头跑 4 组固定种子 `MetaDrive` 短回合（`IDM`、`md_ppo_expert` ×2、满油门对撞），输出 `sim_smoke.json`（布尔 `crash`、步数、终态 `(x,y)`、速度序列、`steps/s`、版本与 `Panda3D` 指纹、登记权重 SHA-256/可加载性）。本机与 Colab 的回执用 `python scripts/colab_sim_smoke.py --compare local.json colab.json` 比对：布尔碰撞与步数须 100% 一致，浮点满足 `np.allclose(rtol=1e-4, atol=1e-4)`。本机参考回执存于 `cache/colab_pull/rmt-win-sim-smoke/local_ref.json`。

**实测 Colab 无头冒烟校准记录（2027-01-01，已验通并释放运行时）：** Colab 高 RAM CPU 运行时（`Ubuntu 24.04.5 LTS`、`8 vCPU`、`Python 3.10.22`、`Panda3D 1.10.16`、`MetaDrive 0.4.3`、`cv2 5.1.0`、`numpy 2.2.6`）一次性完成 `rmt-win-sim-env` 暂存解压、依赖安装与 4 回合 / 234 步冒烟（`exit 0`，`elapsed_s=64.17`，回拉 `verify-pull --allow-physical` 通过）；8/8 登记权重 SHA-256 全部一致（4 项即测加载通过），4/4 回合布尔碰撞 `crash`、离路 `out_of_road` 与终止步数（`60/60/60/54`）100% 逐位一致。浮点对照中，3 组非碰撞回合（`180/180` 步）及碰撞回合撞击前 `53/53` 步（合计 **`233/234` 步**，其中碰撞回合前 53 步 `|Δv| = 0.00e+00`）均满足 `rtol=1e-4, atol=1e-4`；仅第 4 回合刚体撞击帧（第 54 步）因 Bullet 3D 跨编译器（Windows MSVC vs Linux GCC）瞬时冲量舍入产生 `max|Δv| = 0.02242 km/h`（相对差 `7.25e-4`）、终态 `|Δxy| = 2.56e-4 m`（`0.26 mm`）。故保持 `colab_sim_smoke.py` 的 `1e-4` 严格检查不变，但**建议 Phase 3 单个全新物理池尽量在 Linux Colab 同构环境内完成采集以消除跨 OS 撞击舍入边界**；实测吞吐为 `176.5 steps/s`（对比本机 `380.9 steps/s`），单进程冒烟期间系统峰值 RAM 达 `29.74 GB / 50.99 GB`，后续云端并发 worker 须控制并发数并关注内存余量。

### 3.2 非破坏性同步命令（`rclone copy`）

[scripts/colab_sync.ps1](../scripts/colab_sync.ps1) 强制仅使用 **非破坏性 `rclone copy`**（严禁 `sync --delete`、`purge`、`move`），并硬校验 `-ExpName` 的 `rmt-win-` 前缀及禁止目录拦截。大包传输一律先加 `-DryRun` 演练核对：

```powershell
# 上传只读底座（全局仅一次；先 DryRun 演练再去掉参数实传）
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-base-history -LocalPath .\cache\colab_bundle\rmt-win-base-history -DryRun
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-base-targets -LocalPath .\cache\colab_bundle\rmt-win-base-targets -DryRun

# 上传 MetaDrive 仿真底座（全局一次，同样先 DryRun）
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-sim-env -LocalPath .\cache\colab_bundle\rmt-win-sim-env -DryRun

# 推送轻量代码快照（每次改代码几秒完成）
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-code -LocalPath .\cache\colab_bundle\rmt-win-code

# 实验结束后分层下行：先拉 MB 级 metrics 做闸门判断，过闸门后再按需拉 checkpoints 归档
.\scripts\colab_sync.ps1 -Action pull -Subdir metrics     -ExpName rmt-win-p01 -LocalPath .\cache\colab_pull\rmt-win-p01\metrics
.\scripts\colab_sync.ps1 -Action pull -Subdir checkpoints -ExpName rmt-win-p01 -LocalPath .\cache\colab_pull\rmt-win-p01\checkpoints
```

---

## 4. 主动调动减负、放宽混机约束与防 12h / 24h 收回协议

### 4.1 主动调动云端算力与短冒烟净加速门槛（减轻本机负担）

1. **开启新重活前优先探测云端：** 每次启动新的多分片搜索、批量重训、回归补齐或独立新物理池前，按 **`A100 / L4 → High-RAM CPU / T4`** 顺序优先检查可用 Colab 机型与并发余量；只要端到端净效率为正，**优先将独立任务或高比例分片（甚至 100% 多实例分片）卸载到 Colab**，切实释放本机 `i9-14900K + RTX 4090 D` 算力负担。
2. **短冒烟净加速门槛 + 果断回退：** 新机型首次接活先跑 1 个短分片（如 `SHARD_MOD="0/24"`），将打包/暂存解压、执行与拉回一并计入总墙钟；若仅剩单台 2 核弱机致 CPU 密集任务慢 `4×–12×` 且本机未满载，立即停止派发并断开释放运行时，避免空耗算力单元。

### 4.2 已放宽的工程复现锁（支持混机/混卡高效协同）

为切实减轻本机压力、避免过度苛求跨平台比特级复现导致云端闲置，本项目明确放宽以下**工程级**限制：

1. **默认允许跨设备 / 跨 GPU 族 / 跨 OS 混跑与混拼：** 本机 Windows（`i9-14900K + RTX 4090 D`）与 Colab Linux（`A100 / L4 / T4 / High-RAM CPU`）可共同分担同一实验、同一队列的不同分片或批次；`hardware`（`os / cpu / gpu_name / torch_version`）仅作溯源记录与告警提示（`scripts/colab_runner.py verify-pull` 默认 `allow_mixed_hardware=True`，仅显式传 `--strict-same-hardware` 才硬阻断），汇总资源表如实拼接实际设备名。
2. **跨硬件浮点轨迹与权重放宽为数值近似：** 不同 OS / CUDA / PyTorch 构建之间比对浮点轨迹、预测输出或重训权重时，采用 **`np.allclose(rtol=1e-4, atol=1e-4)`** 替代逐位 `array_equal`（布尔碰撞标签、查询互斥、等价类归并一致性，以及**单分片内**独立 `NumPy < 1e-12` 复算与整块统计复算 `< 1e-12` 仍刚性执行）。
3. **唯一单硬件例外：** 仅论文声明硬件强绑定的受控单线程延迟/墙钟测速基准（`P2-3`，`OMP_NUM_THREADS=1`）仍须在本机单机固定硬件完成。

### 4.3 防 12h / 24h 自动收回的“零白跑”执行协议

1. **高速本地盘计算（杜绝 FUSE 小文件 I/O）：** Colab 启动后一次性将 `rmt-win-code` 与当次任务所需无损 `.tar` 分卷拷入容器本地 SSD `/content/work/_stage/`，逐卷校验 SHA-256、安全解包至 `/content/work/` 后立即删临时 `.tar`，再按 `inputs_sha256.json` 核验。严禁直接在 `/content/drive/` 上高频读写零散小文件。
2. **声明式原子分片 + 幂等断点续跑：** 本机预生成确定性 `manifest.json`，将任何大实验切分为 `15–30 min/片` 的独立分片 `shard_000..shard_N`。云端启动时自动扫描 Drive `checkpoints/rmt-win-<exp>/shards/` 中已带有效 `.done.json` 校验标记的分片并直接跳过，断连重连执行同一命令即可自动续跑。
3. **原子提交防写坏半截文件：** 分片在 `/content/work/out/` 完成后计算 `sha256` → 写入 Drive `shard_k.json.gz.tmp` → 校验一致后 `os.replace` 原子重命名为正式名 → 最后落盘 `shard_k.done.json`（含 `sha256`、`paid_feedback_hash`、硬件指纹与耗时）。异常断连残留的 `*.tmp` 下次自动忽略重跑。
4. **可配置贴顶软超时优雅自停：** 按运行时实际时长上限预留 `0.5–1.0 h` 安全落盘缓冲，最大化利用有效算力同时避免被强杀：
   - **12h 档运行时：** 建议 `--max-wall-hours 11.2`；
   - **Pro / Pro+ 24h 档运行时：** 建议 `--max-wall-hours 23.0`（支持按需自定义）。
   每完成一片检查剩余时间：若已超限或不足以跑完下一片，立即停止派发、刷新 `progress.json`、调用 `drive.flush_and_unmount()` 强制落盘，并打印 `[CHECKPOINT_STOP]` 提示可直接重连续跑。
5. **多实例无锁静态并发与 RL 定时滚动断点：** 超大任务可同时开多台 Colab 实例（支持混机型）分别传入 `--shard-mod 0/2`、`1/2` 无锁并发跑互不重叠的分片；长时间 RL 替补训练每 15 分钟向 Drive `checkpoints/` 滚动原子保存权重与优化器状态，重连传 `--resume-checkpoint` 无缝续训。

---

## 5. 面向 `docs/current_exp.md` 的 Phase 1–4 协同快执行剧本（云端优先减负）

| 阶段 | 云端 / 本机算力分流与挂载底座 | 防超时与通信策略 | 本机压力 |
|---|---|---|---|
| **准备期（已完成）** | 无损 `.tar` 分卷已全部上云并校验：`rmt-win-base-history`（1 卷 `488 MB`）、`rmt-win-base-targets`（13 卷 `18.37 GB`）、`rmt-win-code`（`< 1 MB`） | 双底座一次上传永久零重传；日常代码包 `< 1 MB` | 已完成（磁盘临时 `.tar` 已清） |
| **Phase 1（零仿真全满配）** | 已完成 `P0-1 / P0-2`，`P0-3 / P0-4 + T1` 收尾中；后续如有同类补算按短冒烟结果优先卸载 Colab 分片 | 原子分片 + 放宽跨平台混跑 | 按需收尾 |
| **Phase 2A（`U1 v2 + U2-A/B` 96 折历史留一竞赛）** | **Colab 优先全包或双端并发（仅挂底座 1 `rmt-win-base-history`，零目标泄露）**：`A100/L4/High-RAM CPU` 先跑 `0/24` 短冒烟，净加速为正即用 `0/1`（单云端）或 `0/2 + 1/2`（双云端/云本混跑）扫完 24 片 | 从物理挂载层面杜绝目标数据泄露；跨机分片自动汇总溯源 | **极低至零** |
| **Phase 2B（`P2-1..P2-3`）** | `P2-2` 平台 A 5 种子与秩敏感性、`P2-1`（`HDR` / 等记录量 / `D3`）均**优先卸载 Colab 分片**（允许混机/混卡）；**唯一例外 `P2-3` 全量锁线程受控计时（`OMP_NUM_THREADS=1`）100% 留本机固定硬件执行** | Colab 分片照常软超时保护；本机 `P2-3` 独立产出同硬件墙钟与 `c_sim` 基准 | 极低（仅 `P2-3`） |
| **Phase 3（`P3-3 → P3-2 → 新 P3-1`）** | **所有需物理仿真的分片额外挂载 `rmt-win-sim-env`（`--mount-sim-env --sim-python`，Python 3.10 无头 venv；`HighwayEnv` 不上传、pip 锁 `1.9.1`），放量前必须先通过 `colab_sim_smoke.py` 本机/Colab 对齐。** `新 P3-1` 不合格缓存检查点的 RL 替补训练（`TD3 / PPO-Lag / SAC-Lag`）**100% 上 Colab GPU**（每 15 min 滚动断点，允许混卡）；<br>`P3-3`（12 维全新池）、`新 P3-1`（全新自然池）与 `P3-2` 重抽按短冒烟净加速决定优先云端分片或云本混跑（浮点比对按 `rtol=1e-4, atol=1e-4`，原生碰撞布尔标签严格核验，如实记录实际设备与镜像指纹） | 全新物理基准采集与 RL 训练均按分片/定期断点回写 Drive | 极低（仅按需补片） |
| **Phase 4（收尾与发布）** | 本机完成全量结果验核入库、重绘 `T-10` 源图、重构论文与三路纯文本盲审；仅在投稿或正式开源时由用户手工审核并向公有 `SafeDL/META_LEARNING` 同步公开内容 | 不再依赖云端算力；按 `docs/CLEAN.md` 清理本地临时 `cache/colab_bundle/` 与 `cache/colab_pull/` | 常规写作与绘图 |

---

## 6. 本机四道入库验核与永不放宽的硬底线

任何来自 Colab 的结果**严禁直接覆盖本地 `results/`**，须先 `rclone copy` 拉回至隔离暂存区 `cache/colab_pull/rmt-win-<exp>/`，按顺序通过四道验核后方可迁入 `results/manifold_transfer/` 新建子目录：

1. **来源、隔离与硬件溯源核验（默认放宽混机）：** 检查 `code_manifest.json`、`inputs_sha256.json`、`paid_feedback_hash` 完整无篡改；收集各分片 `hardware` 写入 `hardware_provenance`（默认 `allow_mixed_hardware=True`，跨机/跨卡仅记录告警，仅显式传 `--strict-same-hardware` 才阻断）。
2. **隔离与数值红线核验（硬底线不放宽）：** 断言 `new_physical_calls == 0`（零仿真实验）、`nonfinite == 0`、纯二值通道 `RSS` 泄露为 `0`、布尔标签与互斥约束零违背。
3. **本机独立 `NumPy` 复算（分片内严格 + 跨机近似）：** 单分片内部逐步独立复算保持 `< 1e-12`；跨 OS / 跨卡 / 跨 PyTorch 版本的浮点重放对比采用 `np.allclose(rtol=1e-4, atol=1e-4)`。
4. **回归测试与临时清理：** 运行对应 `pytest` 契约测试并更新汇总报告；正式归档确认无误后删除 `cache/colab_pull/` 与 `cache/colab_bundle/` 中可再生成的中转包（遵守 `docs/CLEAN.md`）。

> **永不放宽的硬底线汇总：** ① 科研诚信与隔离（`docs/INVARIANTS.md` 零目标泄露、历史留一先行、全量正负结果透明、`new_physical_calls == 0` 记账边界、`nonfinite == 0`、单分片复算及统计聚合 `< 1e-12`）；② 账号、目录与保密隔离（`gdrive:meta-learning-av-testing`、`rmt-win-` 前缀、禁 `av-causal-risk`、禁推公有 `SafeDL/META_LEARNING`、禁明文 OAuth/PAT、禁止 `rclone sync --delete/purge/move`、暂存区验核后再晋升）。

---

## 7. 多工作站配额管理与未来 WSL2 扩展

- **共享算力单元管理：** 两台工作站共享 `jiangzm22@gmail.com` 的 Colab 算力单元，运行前留意配额余额；阶段完成或触发 `[CHECKPOINT_STOP]` 落盘后及时断开并删除闲置运行时，避免空耗。所有本项目输出严格使用 `rmt-win-` 前缀，与 `av-causal-risk` 完全隔离。
- **未来扩展（WSL2 + `google-colab-cli`）：** 若后续希望无浏览器命令行直调 Colab GPU，可在 Windows 安装 WSL2 Ubuntu 后安装 `uv`、`rclone` 与 `uv tool install --python 3.12 google-colab-cli`，继续复用同一 Drive 根目录 `gdrive:meta-learning-av-testing` 并在创建会话时加 `-s rmt-win-<exp>` 前缀（如 `colab new --gpu L4 -s rmt-win-p03`）。
