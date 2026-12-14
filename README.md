# OneReason 0.8B 用户兴趣建模与偏好优化

给定一段跨场景交互历史和一个兴趣主题，模型需要选出相关的观看、点击、购买或搜索记录，再按日期组织关键事件并解释兴趣变化。在初始模型的回答中，部分行为与主题无关，部分事件在历史中找不到对应记录。

在单张 RTX 4090 上复现 CornerCase I‑13，基于其 rank‑80 LoRA 做两阶段续训。推理时，核对模型输出的物料 ID 和搜索词，过滤历史中不存在的条目，全部被过滤时回退到原始输出。兴趣演化链按日期、历史证据覆盖率和候选间的一致性重排。

## 离线结果

公开复赛 OneReason Eval Benchmark v3.1，每项固定 128 题，共 896 题。使用官方分项评分器。表中均为百分数，推荐列是 PID Pass@64，通识列是 Pass@1。初赛线上榜分与此协议不可互换。

| 模型及推理方式 | 行为 F1 | 演化链 Combined F1 | 商品 | 短视频 | 广告 | 直播 | 通识 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 官方预训练基座 | 0.00 | 0.64 | 2.34 | 0.00 | 12.50 | 9.38 | 42.97 |
| 公开 Stage 1 | 25.40 | 4.06 | 4.69 | 0.00 | 12.50 | 14.06 | 39.84 |
| 公开 Stage 2 | 21.96 | 5.76 | 4.69 | 0.00 | 8.59 | 13.28 | 43.75 |
| 多任务 SFT step‑900 | 23.80 | 5.52 | 3.91 | 0.00 | 10.16 | 11.72 | 39.06 |
| I‑13 本地复现 | 40.70 | 8.80 | 2.34 | 0.00 | 10.94 | 12.50 | 42.19 |
| 两阶段续训 | 42.10 | 8.10 | 2.34 | 0.00 | 11.72 | 12.50 | 50.00 |
| I‑13 加历史核验和重排 | 43.50 | 8.93 | 2.34 | 0.00 | 10.94 | 12.50 | 42.19 |
| 两阶段续训加历史核验和重排 | **47.02** | **9.12** | 2.34 | 0.00 | 11.72 | 12.50 | 50.00 |

行为选择相对 I‑13 原流程提高 **6.31 个百分点**，逐题配对 bootstrap 的 95% 区间为 [+1.86, +10.89]。两套权重都用相同核验时，差值为 +3.51 个百分点，区间为 [−0.57, +7.64]。单看权重，差值为 +1.40 个百分点。当前证据支持完整流程在该子集上的行为选择收益，单独的训练贡献仍有不确定性。

行为核验只用一次生成。演化链使用原答案、四个新候选和一次独立行为选择，与同预算的 I‑13 相比提高 0.18 个百分点，区间为 [−2.37, +2.74]。四域命中较稀疏，短视频各组均为零。线上点击率、用户留存和比赛排名均未评估。

## 本地复核

使用 Python 3.11 或 3.12 和 NumPy 即可复核表中结果，无需下载模型。

```bash
python -m pip install "numpy>=1.24"
python -m onereason.report
python -m unittest discover -s tests -v
```

`report` 校验题单哈希与逐题覆盖，重算两个兴趣任务的平均分、胜负题数和置信区间，其余五项从评分汇总读取。原始题面、参考答案、模型输出与参数文件留在实验存储中。

## 训练配置

先按题面、行为历史和连续物料序列排查训练集与评测集的重叠。开发集再剔除与 I‑13 训练样本匹配的题目，保留行为选择和兴趣演化链各 64 题，用于比较两阶段权重和选择重排规则。

| 阶段 | 训练数据 | 目标 | 学习率 | 更新步数 |
|---|---|---|---:|---:|
| [行为偏好优化](results/preference.json) | 448 对行为偏好、448 条演化链、224 条推荐及通识回放 | 从同一历史中选取动作和领域相同的邻近条目构造难负例，行为偏好对采用交叉熵加 0.35 倍 SimPO 损失 | 1.2e-5 | 280 |
| [事件动作加权](results/chain.json) | 384 条新演化链、128 对行为偏好、128 条回放 | 将演化链中 `action` 字段值对应的 token 权重设为 2，其余为 1 | 8e-6 | 160 |

数据准备使用 [CPU 依赖](requirements.txt)，单卡续训和推理使用 [GPU 依赖](requirements-gpu.txt)。通过 [I‑13 上游脚本](https://github.com/tlysanhuo/llmrec_2026/blob/5eb182f83ec8a732d89b22bfb8a742a94bd2d6d1/scripts/reproduce/i13_highscore.sh)训练父适配器和残差适配器，合并后作为续训起点。`onereason.check_data` 对比训练文件和开发集的 SHA256，`onereason.train` 在加载前校验基座、适配器和训练文件。

## 代码入口

| 要查看的环节 | 入口 |
|---|---|
| 固定数据版本、构建历史索引与划分 | [数据清单](configs/onereason_sft_sources.json) · [划分](onereason/split.py) · [交叉审计](onereason/audit.py) |
| 构造偏好对、回放与事件掩码 | [行为负例](onereason/pairs.py) · [回放](onereason/replay.py) · [事件加权](onereason/focus.py) |
| 训练、合并与开发集选型 | [训练](onereason/train.py) · [合并](onereason/merge.py) · [开发集结果](results/dev.json) |
| 生成、核验与统计 | [生成](onereason/generate.py) · [核验](onereason/rerank.py) · [官方评分入口](onereason/evalkit.py) · [逐题数值](results/selection.json) |
| 评测协议与基线 | [生成配置](configs/protocol.json) · [固定题单](configs/official-v3.1-128x7.json) · [七项权重对照](results/checkpoints.json) |

## 来源

基座、训练样本和评测分别来自 [OneReason‑0.8B](https://huggingface.co/OpenOneRec/OneReason-0.8B-pretrain-competition)、[OneReasonSFT](https://huggingface.co/datasets/OpenOneRec/OneReasonSFT)、[公开题集](https://huggingface.co/datasets/OpenOneRec/OneReason-Eval-Benchmark)及[评测代码](https://github.com/Kuaishou-OneRec/OneReason_Eval_Benchmark)。外部代码、派生数据和模型按各自上游许可获取。

I‑13 沿用 [CornerCase 公开方案与数据包](https://github.com/tlysanhuo/llmrec_2026/tree/5eb182f83ec8a732d89b22bfb8a742a94bd2d6d1/assets/derived/releases/e3_userres_r80_retkl_v3_s875)。偏好目标参考 [SimPO](https://arxiv.org/abs/2405.14734) 及其[公开实现](https://github.com/princeton-nlp/SimPO)。两份 Stage 权重的作者与版本见[模型清单](configs/models.json)。
