# 信贷客户逾期风险预测 · 竞赛级数据建模项目

高度模拟“数据建模赛道”真实比赛环境：从银行数据湖 7 张 ODS 原始表出发，
经过取数、清洗、特征工程、时间切分、LightGBM 建模调参、A/B 榜评估、
稳定性检测到建模报告素材生成，覆盖真实生产环境数据挖掘的完整流程。

## 项目结构

```
datalake/
├── main.py                  # 一键主流程：按顺序调用 1~5 号脚本
├── config.py                # 全局配置：路径 / 日期口径 / 参数
├── 1_build_datalake.py      # 构建数据湖 7 张 ODS 表（含数据质量问题）
├── 2_etl_feature.py         # 取数 / 清洗 / 特征工程 / 目标变量 / 宽表
├── 3_train_model.py         # LightGBM 5 折 CV + 早停 + SMOTE + 调参
├── 4_evaluate.py            # A/B 榜评估（KS/AUC/F1）、PSI、ROC/KS 图
├── 5_report_utils.py        # 单变量分析、K-S 分档表、校准曲线、报告框架
├── utils/
│   └── helpers.py           # 公共工具：KS / PSI / 时间切分 / 绘图字体
├── requirements.txt         # 依赖清单
└── output/                  # 运行产物（自动生成）
    ├── datalake/            # 7 张原始表
    ├── modeling_wide_table.csv
    ├── model/               # 模型 / 预测 / 评估汇总
    ├── charts/              # 全部图表（PNG）
    └── report/              # 报告素材（CSV / MD）
```

## 环境依赖与运行

```bash
pip install -r requirements.txt
python main.py               # 一键跑通全部 5 步
```

也可以分步运行（观察每步日志）：

```bash
python 1_build_datalake.py   # 步骤 1：7 张原始表
python 2_etl_feature.py      # 步骤 2：清洗 + 特征工程 + 宽表
python 3_train_model.py      # 步骤 3：模型训练
python 4_evaluate.py         # 步骤 4：评估 + 稳定性
python 5_report_utils.py     # 步骤 5：报告素材
```

> 本机示例：`& 'C:\Users\qddcq\Anaconda3\python.exe' main.py`
> 若未安装 imbalanced-learn，第 3 步会自动降级为正样本加权（scale_pos_weight）。

## 数据湖 7 张原始表

| 表 | 内容 | 注入的数据质量问题 |
| --- | --- | --- |
| ods_customer_info | 客户基本信息 | 年龄 2% 缺失、3% 异常；学历 1% 乱码 |
| ods_credit_query_detail | 征信查询明细 | 30% 白户；1.5% 未来日期错误 |
| ods_transaction_log | 交易流水 | 极端大额（疑似企业主）；余额负值（透支） |
| ods_balance_sheet | 资产负债表 | 多期/单期并存；收入利润极端离群值 |
| ods_company_info | 工商信息 | 注册资本 0/空；成立日期早于出生日期 |
| ods_overdue_history | 逾期表现记录 | 历史逾期 + 表现期逾期（泄露防范重点） |
| ods_cust_relation | 客户关联关系 | 循环关联（A-B 与 B-A 并存） |

## 关键设计（防泄露 / 防过拟合）

1. **时间口径**：观察点 2024-12-31，特征只用观察点前数据；
   表现期 2025-01-01 ~ 2025-06-30 只用于构造目标变量。
2. **历史逾期特征**：由观察点前历史逾期构造（最大天数/次数/标志），
   与目标同源、存在泄露风险，默认不纳入模型（`config.USE_HIST_OVERDUE_FEATURES=False`）。
3. **时间切分**：按开户日期升序，训练 70% / A榜 15% / B榜 15%，
   模拟"用历史预测未来"；同一天开户用客户ID哈希稳定排序，保证可复现。
4. **样本不平衡**：SMOTE 只作用于训练折（交叉验证前整体过采样会造成泄露），
   不可用时降级为正样本加权。
5. **过拟合检测**：5 折交叉验证 + 早停；B榜相对A榜指标下降超 5% 打印预警；
   PSI 检测特征分布时间漂移。

## 交付物

| 产物 | 位置 |
| --- | --- |
| 7 张原始表 | output/datalake/*.csv |
| 建模宽表（65 特征） | output/modeling_wide_table.csv |
| 最终模型 | output/model/lgb_final_model.pkl |
| 预测结果 | output/model/predictions.csv |
| 调参与评估汇总 | output/model/cv_results.csv、evaluation_summary.csv |
| ROC / KS / 特征重要性 / 校准曲线 | output/charts/*.png |
| 单变量分析 / K-S 表 / PSI 表 | output/report/*.csv |
| 业务解读 / 报告框架 | output/report/*.md |
