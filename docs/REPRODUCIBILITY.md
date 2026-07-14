# 复现约定

所有外部路径均在 `.env` 中声明，不需要修改 Python 源码。

| 变量 | 使用阶段 | 内容 |
| --- | --- | --- |
| `SEDD_MODEL_DIR` | SFT、评估、SEPO | 下载好的 SEDD Medium 目录 |
| `SFT_RAW_DATA` | `prepare-sft` | Alpaca JSON 文件 |
| `SFT_DATA_DIR` | SFT | 生成的 `train.pt`、`valid.pt`、`test.pt` |
| `HH_DATA_DIR` | `prepare-rl` | 完整下载的 HH-RLHF 原始目录 |
| `SEPO_DATA_DIR` | SEPO | 生成的 `sepo_prompts/{train,valid}/manifest.json` |
| `GPT2_TOKENIZER_DIR` | 数据处理、SEPO | 本地 GPT-2 Medium tokenizer/model 目录 |
| `HELPFUL_RM_DIR` | SEPO | 本地 Helpful GPT-2 Large reward model 目录 |
| `MMLU_FILE` | 评估 | MMLU 子集 JSON |
| `OUTPUT_DIR` | 训练、评估 | 可写的输出目录 |

训练和 SEDD 生成评估要求 CUDA BF16 与 FlashAttention；原始 SEDD `transformer.py` 顶层直接导入 `flash_attn`，因此这是强依赖。

本包明确排除：pytest、调试脚本、旧配置和旧 runner、独立 GPT-2 SFT/RM 训练、SEDD 参考训练脚本、W&B 状态、数据集、模型/tokenizer 目录和所有 checkpoint。
