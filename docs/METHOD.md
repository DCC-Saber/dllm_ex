# 方法说明

## SFT

prompt 固定且不加噪；只对 answer token 扩散并计算监督信号。最终配置使用 `conditional_dwdse`、均匀时间采样、`time_weighting: none`、token-mean reduction 和 20% all-MASK corruption。由于没有逐样本 `dsigma` 权重，该设置对应本项目用于最终 Alpaca 实验的稳定、无权重条件 Score Entropy 估计。

模型为 SEDD Medium，序列长度 384、prompt 上限 128、micro-batch 8、梯度累积 4、余弦学习率 `2e-5 -> 2e-6`、总计 12,400 step。按 `valid_all_mask` 保留最优 3 个 checkpoint，其中 step 9000 初始化 SEPO。

## SEPO

SEPO 以 SFT step-9000 的 SEDD actor 初始化，completion 与 denoising 都为 128 step。外部 Helpful GPT-2 Large 分类模型冻结为 reward model；另一个独立副本加 rank-1 LoRA 后作为可训练 critic。critic 不是 actor，只在 `sepo_rl.train_sepo` 内训练。

配置采用 4 个 anchor SNIS sample、PPO epsilon 0.2、KL beta 0.02、2 个 PPO epoch、actor 学习率 `1e-6`、critic 学习率 `9e-6`，按 reward 保留最优 3 个 checkpoint。
