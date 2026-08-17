# UDP 平台信贷逾期风险预测 · 练习方案

模拟“数据建模赛道”真实比赛：在 UDP 数据平台上用 **纯 SQL** 完成数据加工与特征
衍生，再用 **IV/WOE + 逻辑回归评分卡** 建模，按 A 榜 10% + B 榜 90% 加权计分
（KS 与 AUC）。

## 交付物

| 文件 | 说明 |
| --- | --- |
| `feature_engineering.sql` | 核心交付物：MySQL 8.0 语法，建表装载 + 45 个候选特征 + 目标变量宽表，按业务域分块注释 |
| `model_training.py` | 本地练习脚本：数据生成（模拟数据湖）→ SQL 逻辑的 pandas 镜像 → IV 筛选 → WOE 分箱 → 逻辑回归 → A/B 榜评估 → PSI → 分档表 |
| `feature_selection_report.txt` | 特征筛选报告（生成）：每个候选特征的 IV、缺失率、是否入模及理由 |
| `data/*.csv` | 6 张原始表（生成）：customer_info / credit_query / transaction_log / balance_sheet / company_info / overdue_history |
| `output/*` | 宽表、WOE 表、系数表、评估汇总、PSI、分档表、报告素材（生成） |

## 快速开始

```bash
python model_training.py
```

本机示例：`& 'C:\Users\qddcq\Anaconda3\python.exe' model_training.py`

真实比赛中：在 UDP 平台执行 `feature_engineering.sql` 得到 `modeling_wide_table`，
导出 CSV 后，把 `model_training.py` 中的宽表读取改为该文件即可（脚本内置了同口径的
pandas 镜像，用于无数据库环境练习）。

## 时间口径（严格一致）

- 观察点：`2024-12-31`，所有特征只允许使用观察点之前的数据；
- 表现期：`2025-01-01 ~ 2025-06-30`，发生逾期 >= 30 天即 `is_overdue = 1`；
- 逾期表现表 `overdue_history.csv` 中的 2025 年记录**只用于构造目标变量**，
  观察点前的历史逾期仅生成候选特征（泄露风险，默认不入模）。

## 特征筛选规则（严格按顺序）

1. 剔除 IV < 0.02 的特征（无预测力）；
2. 剔除缺失率 > 80% 的特征（数据不可靠）；
3. 高度相关（|r| > 0.7）的特征保留 IV 更高者，并给出业务理由；
4. 剩余特征按业务维度（征信/交易/资产/工商/基础）精选 12 个，
   确保覆盖各维度、避免单一维度特征过多。

## 建模方法

- 等频分箱（10 箱）→ WOE 编码（分箱规则只在训练集学习，防泄露）；
- 逻辑回归；系数方向与业务预期逐一校验，异常者标记讨论；
- 按开户日期时间切分：训练 70% / A榜 15% / B榜 15%；
- 评估：A/B 榜 KS、AUC；最终得分 = A×10% + B×90%；
- 稳定性：入模特征 PSI（A榜→B榜），PSI > 0.25 标记风险。

## 依赖

`pandas numpy scikit-learn joblib`（SQL 脚本需 MySQL 8.0+ 或兼容 UDP 引擎）。
