# 结果来源

SFT 三组输出分别来自远端的 `dse_full_8ep_step_8500_256.json`、`dse_full_8ep_step_9000_256.json` 和 `dse_full_8ep_step_10500_256.json`。`results/sft/top_k.json` 按 `valid_all_mask` 从小到大排序，step 9000 是选作 actor 初始化的 checkpoint。

RL 三组输出分别来自 `sepo_dse9000_step800_10q.json`、`sepo_dse9000_step1400_10q.json` 和 `sepo_dse9000_step1600_10q.json`。`results/rl/top_k.json` 按 held-out reward 从大到小排序；成功运行的 100-update smoke 报告单独保留。

MMLU 500 题生成结果保存在 `results/benchmarks/mmlu`：

| 模型 | Accuracy | 无效输出率 |
| --- | ---: | ---: |
| Base | 8.4% | 58.2% |
| SFT step 9000 | 18.4% | 16.0% |
| SEPO step 1400 | 17.0% | 14.4% |

本包不包含生成这些结果所用的任何 checkpoint。更详细的生成结果在\results文件夹中
