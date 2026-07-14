# 基于 SEDD 的 SFT 与 SEPO 提交包

本包是本项目最终的可运行主链路：Alpaca 指令数据处理 -> SEDD SFT -> SFT 评估 -> HH-RLHF 数据处理 -> SEPO -> SEPO 评估。

包内不包含模型权重、数据集、处理后的张量、checkpoint、测试集、调试脚本或 W&B 缓存；`results/` 只保存可审阅的 JSON 结果和训练曲线。

## 外部资源

请先下载以下资源，并在 `.env` 中填写绝对路径：SEDD Medium、Alpaca JSON、HH-RLHF 原始数据、GPT-2 Medium tokenizer/model、Helpful GPT-2 Large reward model，以及 MMLU 子集 JSON。当前 SEDD Medium 运行时强依赖 FlashAttention。

先安装与机器 CUDA 匹配的 PyTorch，再安装其余依赖：

```bash
pip install -r requirements.txt
cp .env.example .env
# 只修改 .env 中的路径变量。
```

## 运行顺序

所有公开入口统一为：

```bash
bash scripts/run_pipeline.sh --stage check
bash scripts/run_pipeline.sh --stage prepare-sft
bash scripts/run_pipeline.sh --stage train-sft
bash scripts/run_pipeline.sh --stage eval-sft
bash scripts/run_pipeline.sh --stage prepare-rl
bash scripts/run_pipeline.sh --stage train-rl
bash scripts/run_pipeline.sh --stage eval-rl
```

`--stage all` 会按相同顺序执行。SEPO 固定使用 SFT 生成的
`$OUTPUT_DIR/sft/checkpoints/best_step_9000.pt`；最终 SFT 配置每 250 step 验证一次，因此该 checkpoint 会在 12,400 step 训练中生成。每一阶段都会先检查资源，缺失时会指出具体路径，且不会先占用显卡。

## 目录说明

- `third_party/sedd/`：最小 SEDD 运行时及许可证。
- `sedd_sft/`：SFT 数据读取、loss、训练和生成评估。
- `sepo_rl/`：SEPO actor-critic、冻结奖励模型适配器和分片数据读取。
- `configs/`：最终 SFT 与 SEPO 超参数。
- `scripts/`：数据处理、资源检查、训练、评估和总入口。
- `results/`：SFT/RL 的三组输出、MMLU 与训练曲线。

具体数学目标、资源约定和结果来源见 `docs/`。
