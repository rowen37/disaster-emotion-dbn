# disaster-emotion-dbn

微博情绪分类 → 行为信号与证据片段抽取 → 四灾种时空潜变量模型。
仓库仅维护一套当前管线，覆盖地震、滑坡、泥石流和台风。

## 目录

```text
stage1-sentiment/             情绪分类器训练、预测和评估
stage2-behavior-extraction/   纯文本 RoBERTa + CRF 行为评分及多 span 抽取
stage3-dbn/                  网格聚合、Stan 拟合、补充模型、预测检查和图表
  model.json                 当前模型的唯一来源清单
  config/hazards.R            灾种、时间窗、路径与推断设置
  runs/run_pipeline.R        Stage 3 的统一入口
  docs/                      参数与常数说明
data/                        本地情绪预测、事件表、人口和 GDP 栅格，不入 Git
data_stage2/                 当前行为预测，每灾种一个 CSV 或 RDS，不入 Git
```

`stage3-dbn/model.json` 保留模型标识 `original_no_five`，其拟合函数和
Stan 文件均位于当前 `stage3-dbn/` 内。核心模型使用潜在 logit 状态的
AR(1) 动态、同期及滞后情绪–行为关联、事件随机截距、时间及距离样条和
灾种物理协变量；地震有灾后阶跃项，台风有风暴与路径点嵌套截距。
人口与 GDP 的联合主效应及交互项由独立补充模型估计。

## 环境与本地输入

Python 依赖分别见各阶段的 `requirements.txt`；R 依赖记录在
`stage3-dbn/renv.lock`，另外需要已安装的 CmdStan。
Stage 2 的模型只接收文本，不使用情绪概率作为输入。

Stage 1 训练与推理路径通过环境变量配置：

```bash
export STAGE1_MODEL=/path/to/chinese-roberta-wwm-ext
export STAGE1_WEIGHT=/path/to/best_cls_1.pt
export STAGE1_TRAIN=/path/to/usual_train.txt
export STAGE1_EVAL=/path/to/usual_eval_labeled.txt
export STAGE2_MODEL=/path/to/chinese-roberta-wwm-ext
```

默认预训练底座为 `hfl/chinese-roberta-wwm-ext`。未设置 `STAGE1_WEIGHT`
时，训练和预测使用 `stage1-sentiment/checkpoints/best_cls_1.pt`。
Stage 2 的本地标注和分组文件为 `stage2-behavior-extraction/data/` 下的
`behavior_training.csv` 与 `folds.csv`，部署权重位于该阶段的
`outputs/checkpoints/final_model.pth`。训练数据、帖子文本与模型权重不再分发。

Stage 3 需要 `data/eventlist.csv`、`data/chn_pd_2020_1km.tif` 和
`data/gdp2020.tif`。栅格可通过 `POP_RASTER`、`GDP_RASTER` 指定；行为预测
目录可通过 `STAGE2_OUTPUT_DIR` 指定，默认 `data_stage2/`。
同一灾种在输入目录中须恰好存在一个 CSV 或 RDS，避免混用不同预测版本。

## 运行

以下命令在仓库根目录执行。已有当前预测和后验结果时，可按阶段运行。

```bash
# Stage 1：训练可选；对原始 CSV/RDS 生成情绪标签和六类概率
python stage1-sentiment/train.py
python stage1-sentiment/predict.py --input /path/to/raw-posts --output data

# Stage 2：检查、训练并对 Stage 1 结果生成连续行为分数和证据片段
python stage2-behavior-extraction/train.py --check-only
python stage2-behavior-extraction/train.py --mode final
python stage2-behavior-extraction/predict.py

# Stage 3：先检查输入或查看运行计划，再执行所需阶段
Rscript stage3-dbn/runs/run_pipeline.R --check
Rscript stage3-dbn/runs/run_pipeline.R --dry-run
Rscript stage3-dbn/runs/run_pipeline.R

# 分阶段执行，避免重复训练和拟合
Rscript stage3-dbn/runs/run_pipeline.R aggregate fit
Rscript stage3-dbn/runs/run_pipeline.R context report evaluate figures
```

Stage 2 的分组五折交叉验证使用 `train.py --mode cv`，结果由
`evaluate.py` 汇总。完整 Stage 3 会依次执行网格聚合、四灾种核心拟合、
联合人口/GDP 补充拟合、曲线报告、后验预测检查和图表，失败时立即停止。
`--check` 只检查依赖、文件和已有网格的数据契约，不重新拟合。

## 当前数据契约与产物

- 情绪得分为 `EMO_probs` 中 anger/fear/sadness 对应类别概率之和；
  数据中的类别名为 `angry`、`fear`、`sad`。
- 行为得分固定使用未经校准的 `behavior_prob`，不使用阈值或 span 是否存在替代。
- 时间窗为 −72 至 +168 小时，20 个 12 小时格；前三个灾种为十个
  5 km 距离环，台风为二十个 10 km 环。
- 距离使用 Haversine；同一台风内重复帖子归属最近路径点，跨风暴重叠保留。
- 情绪观测标准差为 `sigma_obs_e / sqrt(N)`，行为 Beta 精度为 `phi * N`；
  空格保留潜在状态，并跳过缺失通道的观测似然。
- ADVI 配置为上限 30,000 次、1,000 个抽样、种子 123，详见配置文件。

聚合网格位于 `stage3-dbn/data/`，每灾种后验位于
`stage3-dbn/output/current/<hazard>/`；报告、预测检查、图表和联合补充模型
位于 `stage3-dbn/output/current/four_hazard/`。可选敏感性分析入口为
`runs/sensitivity_nojump_earthquake.R` 与 `runs/sensitivity_theta_current.R`；
后者是固定后验的参数扰动，不是移除耦合后重新拟合。
所有生成物均忽略，不随源码提交。
