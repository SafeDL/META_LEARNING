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

## 3. 完整保真只读底座与 `< 5 MB` 轻量代码快照（必要数据不打折扣，一次上传永久复用）

> **核心原则（完整保真优先于传输体积）：** 凡实验、复算或联合分布检验所需的封存输入——包括历史档案、冻结权重、完整目标原生真值库、`natural_dataset/*/prepared/` 预处理自然驾驶观测数组以及原始注册与哈希清单——**一律按仓库原目录结构与原字节无损上传**，确保 Colab 端直接复用仓库原生加载函数与 `sha256_file` 校验，**严禁为省空间删字段、改格式或牺牲保真度**。仅排除完全不参与云端计算的无关内容（`cache/`、`manuscript/`、`figures/`、`docs/references/` 及确实不读取的未预处理原始航拍栅格）。

实测本机工程目录体积如下：

| 目录 | 体积 | 是否上传 Drive | 处理策略 |
|---|---:|---|---|
| `natural_dataset/` | `18.06 GB` | **按需原样无损上传必要子集** | 如 `P2-1` 联合 `HDR` 与留出录像评估必需的 `prepared/` 观测数组，原样保哈希上传，不打折扣；仅排除无需读取的原始航拍大文件 |
| `results/` | `7.22 GB` | **按原路径原字节无损上传完整输入底座** | 完整保留所有实验必需的历史档案、冻结权重、目标原生真值库与注册清单，哪怕达数 GB 也如实原样一次上传，不删字段、不改格式，确保原生 `sha256` 校验 100% 通过；仅排除旧任务过程产物与无需读取的冗余目录 |
| `cache/` | `673 MB` | **禁止** | 本机临时运行缓存与锁定环境 |
| `manuscript/` · `figures/` · `docs/` | `162 / 159 / 108 MB` | **禁止** | 未发表草稿、大图与文献 PDF，不参与云端运算 |
| 纯源码（`testing_methods/`、`experiments/`、`driving_envs/`、`controllers/`、`scripts/`、`tests/`、`pyproject.toml`） | 约 `21 MB`（压缩后 **`3–6 MB`**） | **是（精简包）** | 每次改代码打包上传至 `datasets/rmt-win-code/` |

### 3.1 Drive 标准四子目录与固定命名对象

| Drive 路径 | 职责与内容 | 上传 / 拉取频次 |
|---|---|---|
| `datasets/rmt-win-base-history/` | **完整保真只读底座 1（历史专用）：** 按原路径原字节无损上传全部必需的互斥历史档案、离线冻结模型与注册文件（`results/lifelong_transfer/joint_likelihood/models/*/`、`results/low_rate/*/models/`、`results/manifold_transfer/history/` 等），**物理不含任何目标真值**，从根源确保 `Phase 2A` 历史留一零目标泄露与原生 `sha256` 校验通过 | **全局仅上传 1 次**，永久复用 |
| `datasets/rmt-win-base-targets/` | **完整保真只读底座 2（目标真值与自然驾驶观测底座）：** 按原路径原字节无损上传 `Phase 1 / 2B` 必需的完整目标原生真值库、共享前缀、注册摘要以及必要 `natural_dataset/*/prepared/` 观测数组，**不删字段、不改格式、直接通过原生 `sha256` 校验**；仅排除无关过程产物 | **全局仅上传 1 次**，永久复用 |
| `datasets/rmt-win-code/` | **轻量开发态代码快照：** 仅含纯源码与 `pyproject.toml`（`< 5 MB`）及 `code_manifest.json`（本地 `git HEAD` + 逐文件 SHA-256）；**严禁包含 `manuscript/`、`docs/current_exp.md`、`rclone.conf`、`results/`、`natural_dataset/`** | 每次代码更新推送 1 次（数秒） |
| `checkpoints/rmt-win-<exp>/` | 云端原子断点分片 `shard_k.json.gz`、`shard_k.done.json`、进度表 `progress.json` 与 RL 滚动权重 | 确认过闸门后按需 `pull` 归档 |
| `metrics/rmt-win-<exp>/` | 紧凑聚合指标 JSON / CSV 摘要（通常 `< 5 MB`） | 每阶段完成后优先 `pull` 决策 |
| `logs/rmt-win-<exp>/` | 冒烟回执、运行日志与硬件/环境指纹元数据 | 按需 `pull` 核验与排障 |

### 3.2 非破坏性同步命令（`rclone copy`）

[scripts/colab_sync.ps1](../scripts/colab_sync.ps1) 强制仅使用 **非破坏性 `rclone copy`**（严禁 `sync --delete`、`purge`、`move`），并硬校验 `-ExpName` 的 `rmt-win-` 前缀及禁止目录拦截。大包传输一律先加 `-DryRun` 演练核对：

```powershell
# 上传只读底座（全局仅一次；先 DryRun 演练再去掉参数实传）
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-base-history -LocalPath .\cache\colab_bundle\rmt-win-base-history -DryRun
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-base-targets -LocalPath .\cache\colab_bundle\rmt-win-base-targets -DryRun

# 推送轻量代码快照（每次改代码几秒完成）
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-code -LocalPath .\cache\colab_bundle\rmt-win-code

# 实验结束后分层下行：先拉 MB 级 metrics 做闸门判断，过闸门后再按需拉 checkpoints 归档
.\scripts\colab_sync.ps1 -Action pull -Subdir metrics     -ExpName rmt-win-p01 -LocalPath .\cache\colab_pull\rmt-win-p01\metrics
.\scripts\colab_sync.ps1 -Action pull -Subdir checkpoints -ExpName rmt-win-p01 -LocalPath .\cache\colab_pull\rmt-win-p01\checkpoints
```

---

## 4. 防 12h / 24h 自动收回的“零白跑”执行协议

1. **高速本地盘计算（杜绝 FUSE 小文件 I/O）：** Colab 启动后一次性将 `rmt-win-code` 与当次任务所需只读底座拷入容器本地 SSD `/content/work/` 解压并校验 `code_manifest.json` / `inputs_sha256.json`。严禁直接在 `/content/drive/` 上高频读写零散小文件。
2. **声明式原子分片 + 幂等断点续跑：** 本机预生成确定性 `manifest.json`，将任何大实验切分为 `15–30 min/片` 的独立分片 `shard_000..shard_N`。云端启动时自动扫描 Drive `checkpoints/rmt-win-<exp>/` 中已带有效 `.done.json` 校验标记的分片并直接跳过，断连重连执行同一命令即可自动续跑。
3. **原子提交防写坏半截文件：** 分片在 `/content/work/out/` 完成后计算 `sha256` → 写入 Drive `shard_k.json.gz.tmp` → 校验一致后 `os.replace` 原子重命名为正式名 → 最后落盘 `shard_k.done.json`（含 `sha256`、`paid_feedback_hash`、硬件指纹与耗时）。异常断连残留的 `*.tmp` 下次自动忽略重跑。
4. **可配置贴顶软超时优雅自停：** 按运行时实际时长上限预留 `0.5–1.0 h` 安全落盘缓冲，最大化利用有效算力同时避免被强杀：
   - **12h 档运行时：** 建议 `--max-wall-hours 11.2`；
   - **Pro / Pro+ 24h 档运行时：** 建议 `--max-wall-hours 23.0`（支持按需自定义）。
   每完成一片检查剩余时间：若已超限或不足以跑完下一片，立即停止派发、刷新 `progress.json`、调用 `drive.flush_and_unmount()` 强制落盘，并打印 `[CHECKPOINT_STOP]` 提示可直接重连续跑。
5. **多实例无锁静态并发与 RL 定时滚动断点：** 超大任务可同时开多台 Colab 实例分别传入 `--shard-mod 0/2`、`1/2` 无锁并发跑互不重叠的分片；长时间 RL 替补训练每 15 分钟向 Drive `checkpoints/` 滚动原子保存权重与优化器状态，重连传 `--resume-checkpoint` 无缝续训。

---

## 5. 面向 `docs/current_exp.md` 的 Phase 1–4 协同快执行剧本

| 阶段 | 云端 / 本机算力分流与挂载底座 | 防超时与通信策略 | 本机压力 |
|---|---|---|---|
| **准备期（一次性）** | 本机按原路径原字节无损上传完整必要底座 `rmt-win-base-history`、`rmt-win-base-targets` 与轻量代码包 `rmt-win-code` 至 Drive（零折扣、直接通过原生 `sha256` 校验） | 双底座一次上传永久零重传；日常代码包 `< 5 MB` | 极低（一次性无损上传） |
| **Phase 1（零仿真全满配）** | **实例 1（Colab GPU 24h 档，挂双底座）：** `P0-3` 四臂重训 + 5 维响应面、`P0-2` 平台 A 32 源端到端污染、`P0-4` 完整协方差大矩阵；<br>**实例 2（Colab CPU/GPU 分片，挂双底座）：** `P0-1`（先优先跑完 `155` 条 `embed_only` 过子闸门，再跑 `B0–B5`）与 `P0-2` 四级门控/复制矩阵（每 worker 强制 `OMP_NUM_THREADS=1`，同对比表各臂同端执行防浮点临界分叉） | 原子分片 + `--max-wall-hours 23.0`（或 `11.2`）；阶段末先 `pull` `< 5 MB` `metrics/` 过闸门再拉完整分片 | **近零**（仅本机编写代码、跑秒级单测与审阅汇总） |
| **Phase 2A（`U1 v2 + U2-A/B` 96 折历史留一竞赛）** | **Colab 双实例（仅挂底座 1 `rmt-win-base-history/`，物理不碰底座 2）**：`--shard-mod 0/2` 与 `1/2` 无锁并发扫完 96 折全量竞赛并冻结双闸门哈希 | 从物理挂载层面杜绝目标数据泄露；两实例并行缩短墙钟 | **零**（仅本机验核双闸门并记录冻结哈希） |
| **Phase 2B（`P2-1..P2-3`）** | `P2-2` 平台 A 5 种子与秩敏感性卸载 Colab 分片；`P2-1`（`HDR` / 等记录量 / `D3`）轻量执行；**`P2-3` 全量锁线程受控计时（`OMP_NUM_THREADS=1`）100% 留本机固定硬件夜间执行**（严禁上云，防虚拟化漂移） | Colab 分片照常软超时保护；本机 `P2-3` 独立产出同硬件墙钟与 `c_sim` 基准 | 低（仅夜间无人值守跑 `P2-3`） |
| **Phase 3（`P3-3 → P3-2 → 新 P3-1`）** | `新 P3-1` 不合格缓存检查点的 RL 替补训练（`TD3 / PPO-Lag / SAC-Lag`）**100% 上 Colab GPU**（每 15 min 滚动断点）；<br>`P3-3`（12 维全新池）与 `新 P3-1`（全新自然池）先做 10 分钟 Linux Colab `MetaDrive 0.4.3` 确定性冒烟校验（`replay_identical < 1e-12`），通过则整基准同镜像上云分片采集（**严禁跨 OS 混采**），否则回退本机低优先级夜间批跑；<br>`P3-2`（老池同源重抽）**100% 留本机锁定环境**（限核 + `BelowNormal` 优先级夜间跑） | 全新物理基准采集与 RL 训练均按分片/定期断点回写 Drive；本机老池同源重抽保 Bullet 物理二进制 100% 一致 | 极低或低（视冒烟通过情况） |
| **Phase 4（收尾与发布）** | 本机完成全量结果验核入库、重绘 `T-10` 源图、重构论文与三路纯文本盲审；仅在投稿或正式开源时由用户手工审核并向公有 `SafeDL/META_LEARNING` 同步公开内容 | 不再依赖云端算力；按 `docs/CLEAN.md` 清理本地临时 `cache/colab_bundle/` 与 `cache/colab_pull/` | 常规写作与绘图 |

---

## 6. 本机四道入库验核与安全红线

任何来自 Colab 的结果**严禁直接覆盖本地 `results/`**，须先 `rclone copy` 拉回至隔离暂存区 `cache/colab_pull/rmt-win-<exp>/`，按顺序通过四道验核后方可迁入 `results/manifold_transfer/` 新建子目录：

1. **来源与一致性核验：** 检查 `code_manifest.json`、`inputs_sha256.json`、`paid_feedback_hash` 与远端硬件/环境元数据完整无篡改。
2. **隔离与数值红线核验：** 断言 `new_physical_calls == 0`（零仿真实验）、`nonfinite == 0`、纯二值通道 `RSS` 泄露为 `0`。
3. **本机独立 `NumPy` 复算：** 对拉回的回执执行独立逐步复算，要求最大绝对误差 `< 1e-12`（同步核对跨平台浮点未引发并列分叉）。
4. **回归测试与临时清理：** 运行对应 `pytest` 契约测试并更新汇总报告；正式归档确认无误后删除 `cache/colab_pull/` 与 `cache/colab_bundle/` 中可再生成的中转包（遵守 `docs/CLEAN.md`）。

---

## 7. 多工作站配额管理与未来 WSL2 扩展

- **共享算力单元管理：** 两台工作站共享 `jiangzm22@gmail.com` 的 Colab 算力单元，运行前留意配额余额；阶段完成或触发 `[CHECKPOINT_STOP]` 落盘后及时断开并删除闲置运行时，避免空耗。所有本项目输出严格使用 `rmt-win-` 前缀，与 `av-causal-risk` 完全隔离。
- **未来扩展（WSL2 + `google-colab-cli`）：** 若后续希望无浏览器命令行直调 Colab GPU，可在 Windows 安装 WSL2 Ubuntu 后安装 `uv`、`rclone` 与 `uv tool install --python 3.12 google-colab-cli`，继续复用同一 Drive 根目录 `gdrive:meta-learning-av-testing` 并在创建会话时加 `-s rmt-win-<exp>` 前缀（如 `colab new --gpu L4 -s rmt-win-p03`）。
