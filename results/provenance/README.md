# 来源身份核验

[interface.json](interface.json) 保存公共驾驶接口验收记录。[source_changes.json](source_changes.json) 和 [reorganization.json](reorganization.json) 保存历次源码变更的登记摘要。

[目录迁移凭据](../../experiments/source_reorganization.json) 与 [核验逻辑](../../experiments/source_registration.py) 一起存放，允许在禁止访问目标结果的离线训练阶段核验源码。读取历史登记时必须核对文件集合、路径和迁移前后的摘要。冻结输入、验收记录与付费反馈保持原样。
