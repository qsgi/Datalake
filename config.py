# -*- coding: utf-8 -*-
"""
全局配置模块：集中管理路径、随机种子、日期窗口、数据生成与建模参数。

为什么用独立配置文件？
  - 真实项目里不同团队/阶段（取数、建模、评估、报告）共用同一套参数，
    避免魔法数字散落各处导致口径不一致；
  - 观察点、表现期、切分比例、随机种子等一旦确定，全流程必须严格一致，
    统一配置是最容易保证这一点的方式。
"""
from pathlib import Path

import pandas as pd

# ---------------- 路径 ----------------
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"
DATALAKE_DIR = OUTPUT_DIR / "datalake"                  # 7 张 ODS 原始表
WIDE_TABLE_PATH = OUTPUT_DIR / "modeling_wide_table.csv"  # 建模宽表
MODEL_DIR = OUTPUT_DIR / "model"                        # 模型 / 预测输出
MODEL_FILE = MODEL_DIR / "lgb_final_model.pkl"          # 最终模型
PREDICTIONS_PATH = MODEL_DIR / "predictions.csv"        # 预测结果
SPLIT_ASSIGN_PATH = MODEL_DIR / "split_assignments.csv" # 切分归属表
CV_RESULTS_PATH = MODEL_DIR / "cv_results.csv"          # 调参过程记录
FEATURE_IMPORTANCE_CSV = MODEL_DIR / "feature_importance.csv"
CHARTS_DIR = OUTPUT_DIR / "charts"                      # 图表
ROC_PLOT = CHARTS_DIR / "roc_curve.png"
KS_PLOT = CHARTS_DIR / "ks_curve.png"
FEATURE_IMPORTANCE_PLOT = CHARTS_DIR / "feature_importance_top20.png"
CALIBRATION_PLOT = CHARTS_DIR / "calibration_curve.png"
REPORT_DIR = OUTPUT_DIR / "report"                      # 报告素材
UNIVARIATE_CSV = REPORT_DIR / "univariate_analysis.csv"
DECILE_CSV = REPORT_DIR / "decile_table.csv"
PSI_CSV = REPORT_DIR / "psi_table.csv"
REPORT_FRAMEWORK_MD = REPORT_DIR / "report_framework.md"

# ---------------- 随机性与样本规模 ----------------
RANDOM_SEED = 42            # 所有随机过程的统一种子，保证全流程可复现
N_CUSTOMERS = 10000         # 客户数

# ---------------- 时间口径（竞赛关键，必须严格一致） ----------------
START_DATE = pd.Timestamp("2022-01-01")   # 数据湖最早日期
END_DATE = pd.Timestamp("2024-12-31")     # 数据湖数据截止日
OBS_DATE = pd.Timestamp("2024-12-31")     # 观察点：特征只能使用该日之前的数据
TARGET_START = pd.Timestamp("2025-01-01") # 表现期起点（观察点之后）
TARGET_END = pd.Timestamp("2025-06-30")   # 表现期终点
OVERDUE_THRESHOLD_DAYS = 30               # 目标口径：逾期天数 >= 30 视为"实质逾期"
TARGET_RATE_MIN, TARGET_RATE_MAX = 0.08, 0.12   # 目标逾期率控制区间

# ---------------- 样本切分与最终得分 ----------------
SPLIT_RATIOS = (0.70, 0.15, 0.15)         # 训练 / A榜 / B榜
FINAL_A_WEIGHT, FINAL_B_WEIGHT = 0.10, 0.90   # 最终得分权重
STABILITY_DROP_THRESHOLD = 0.05           # B榜较A榜下降超 5% 视为过拟合风险

# ---------------- 数据生成参数（1_build_datalake.py 使用） ----------------
AGE_MISSING_RATE = 0.02            # 年龄缺失率 2%
AGE_ANOMALY_RATE = 0.03            # 年龄异常率 3%（<18 或 >80）
EDU_GARBLED_RATE = 0.01            # 学历乱码率 1%
CREDIT_WHITE_RATE = 0.30           # 征信白户占比 30%
QUERY_FUTURE_DATE_RATE = 0.015     # 征信查询未来日期错误率
BALANCE_SHEET_COVERAGE = 0.70      # 有资产负债表的客户占比
COMPANY_COVERAGE = 0.60            # 有工商信息的客户占比
RELATION_COVERAGE = 0.35           # 有关联关系的客户占比
RELATION_CIRCULAR_RATE = 0.20      # 循环关联（A-B 与 B-A 同时存在）比例
TRANS_AMT_CAP_QUANTILE = 0.99      # 交易金额截断分位（清洗用）

# ---------------- 特征工程参数 ----------------
# 历史逾期特征：由表现期之前的历史逾期记录构造。
# 注意：这类特征在真实比赛中通常被判定为"泄露"（目标与特征同源），
# 因此生成后默认不进入模型，仅保留在宽表中供人工决定。
HIST_OVERDUE_FEATURES = ["hist_overdue_max_days", "hist_overdue_count", "hist_overdue_flag"]
USE_HIST_OVERDUE_FEATURES = False   # 是否把历史逾期特征纳入模型（默认否）

# ---------------- 建模参数（3_train_model.py 使用） ----------------
IMBALANCE_METHOD = "smote"          # 不平衡处理："smote" 或 "scale_pos_weight"
CV_FOLDS = 5                        # 交叉验证折数
RANDOM_SEARCH_ITER = 24             # 随机搜索参数组合数（网格太大，随机搜索更高效）
EARLY_STOPPING_ROUNDS = 50          # 早停轮数：验证集指标连续 N 轮不提升即停止
MAX_N_ESTIMATORS = 1000             # 最大树数量（早停通常远小于此值）

# LightGBM 调参空间（RandomizedSearch 采样范围）
LGB_PARAM_SPACE = {
    "num_leaves": [15, 31, 63],          # 叶子节点数：越大越容易过拟合
    "max_depth": [3, 5, 7],              # 树的深度：限制深度是防过拟合常规手段
    "learning_rate": [0.02, 0.05, 0.1],  # 学习率：越小越稳但需要更多树
    "min_child_samples": [20, 50, 100],  # 叶子最小样本数：越大越保守
    "subsample": [0.7, 0.85, 1.0],       # 行采样：小于1引入随机性、防过拟合
    "colsample_bytree": [0.6, 0.8, 1.0], # 列采样：每棵树只用部分特征
    "reg_alpha": [0, 0.1, 1.0, 10.0],    # L1 正则
    "reg_lambda": [0, 0.1, 1.0, 10.0],   # L2 正则
}
# 不参与调参的固定参数
LGB_FIXED_PARAMS = {
    "random_state": RANDOM_SEED,
    "n_jobs": 1,                          # 单线程，避免嵌套并行导致资源争抢
    "verbose": -1,                        # 不打印每轮训练日志
    "importance_type": "gain",            # 特征重要性按分裂增益计算
}
