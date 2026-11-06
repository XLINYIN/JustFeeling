# 配套感知数据与模型

以下三个文件属于同一协议，训练时需要一起使用。没有附带已训练的五动作称量模型。

| 文件 | 内容 | SHA256 |
| --- | --- | --- |
| `0p3mm/powder_manifest.jsonl` | 2,000 个粉末参数，包含独立勺壁摩擦 | `9a7da99d04b89ce69104341fee8645305f94556c5b14781da81932bed6af71f6` |
| `0p3mm/feeling6_records.jsonl` | 与粉末匹配的 2,000 行感知记录 | `d1873da89a444eab709c2ca336faa5eacf0bf3739f028a1b3d78ce90a48eaaa7` |
| `0p3mm/feeling_dual_shake2_16_incline0_30_retrained_20261101_best.pt` | 冻结的 16 维潜变量感知模型 | `02066d19d3b34aa4094521f1dbfe70b7d21ac30033e6326e127ff174fbd0100f` |

JSONL 必须保留原始字节。感知加载器检查模型中的来源哈希，重排或转换换行符会使校验失败。`.gitattributes` 已禁止 Git 对这两份数据进行文本换行转换。

称量训练输出到 `0p3mm/weighing_action2_12_steps5_drop20_v1/`，该目录由 `.gitignore` 排除。历史权重不能替代当前新协议的称量 checkpoint。
