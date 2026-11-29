# 来源身份凭据

本目录保存现有模型、执行档案与公共驾驶接口核验所需的来源身份凭据。

| 文件 | 用途 |
|---|---|
| [interface.json](interface.json) | 公共驾驶接口核验登记 |
| [source_changes.json](source_changes.json) | 已审核的源码修改身份 |
| [source_reorganization.json](source_reorganization.json)、[reorganization.json](reorganization.json) | 目录迁移前后仍需核验的源码身份 |

`source_changes.json`、`source_reorganization.json` 和 `reorganization.json` 由 [source_registration.py](../../experiments/source_registration.py) 读取，用于核对现有模型与执行档案。实验结果统一见[结果索引](../README.md)。
