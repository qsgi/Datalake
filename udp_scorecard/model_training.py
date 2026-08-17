# -*- coding: utf-8 -*-
"""
============================================================================
信贷客户逾期风险预测 · UDP 平台练习方案（model_training.py）
============================================================================
本脚本包含四部分，模拟 UDP 平台外的本地练习环境：

  Part 1  数据生成：用 Python 生成 6 张原始表 CSV（模拟 UDP 平台底层数据库表）
  Part 2  SQL 特征工程的 pandas 镜像：与 feature_engineering.sql 完全同口径，
          在无数据库环境下产出同样的宽表（真实比赛中直接跑 SQL 导出即可）
  Part 3  特征筛选：IV 值、缺失率、相关性去重、分维度精选 10-15 个特征
  Part 4  评分卡建模：等频分箱 -> WOE 编码 -> 逻辑回归 -> A/B 榜评估 ->
          PSI 稳定性 -> 分档表 -> 报告素材

运行：python model_training.py
依赖：pandas numpy scikit-learn joblib
============================================================================
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ===================== 0. 全局配置 =====================
RANDOM_SEED = 42
N_CUSTOMERS = 10000

START_DATE = pd.Timestamp("2022-01-01")
END_DATE = pd.Timestamp("2024-12-31")
OBS_DATE = pd.Timestamp("2024-12-31")        # 观察点：特征只用该日之前的数据
TARGET_START = pd.Timestamp("2025-01-01")    # 表现期起点
TARGET_END = pd.Timestamp("2025-06-30")      # 表现期终点
OVERDUE_DAYS = 30                            # 目标口径：逾期 >= 30 天

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

SPLIT_RATIOS = (0.70, 0.15, 0.15)            # 训练 / A榜 / B榜
FINAL_A_WEIGHT, FINAL_B_WEIGHT = 0.10, 0.90  # 最终得分权重

# ---- 特征筛选参数 ----
IV_MIN = 0.02          # 第一步：IV 低于此值剔除
MISSING_MAX = 0.80     # 第二步：缺失率高于此值剔除
CORR_THRESHOLD = 0.70  # 第三步：相关性阈值
FINAL_FEATURE_COUNT = 12  # 第四步：最终入模特征数（10~15）
SELECT_HIST_OVERDUE = False  # 历史逾期特征与目标同源（泄露风险），默认不入模
DIM_CAP = {"征信": 4, "交易": 4, "资产": 2, "工商": 2, "基础": 1, "历史逾期": 0}

# ---- WOE 分箱 ----
WOE_BINS = 10

# ===================== 特征字典 =====================
# (维度, 业务含义, 预期风险方向)：方向 1=值越大风险越高(系数应为正)，
# -1=值越大风险越低(系数应为负)，0=方向不确定(不强制校验)
FEATURE_DICT = {
    # 基础类
    "age": ("基础", "年龄", 0),
    "gender": ("基础", "性别（男=1）", 0),
    "education_code": ("基础", "学历编码（越高学历越高）", -1),
    "marriage_code": ("基础", "婚姻状态编码", 0),
    "hukou_code": ("基础", "户籍类型编码", 0),
    "cust_source_code": ("基础", "获客渠道编码", 0),
    # 征信类
    "is_credit_white": ("征信", "征信白户标志（无征信记录）", 0),
    "query_cnt_1m": ("征信", "近1个月征信查询次数", 1),
    "query_cnt_3m": ("征信", "近3个月征信查询次数", 1),
    "query_cnt_6m": ("征信", "近6个月征信查询次数", 1),
    "query_cnt_12m": ("征信", "近12个月征信查询次数", 1),
    "bank_query_3m": ("征信", "近3个月银行类查询次数", 1),
    "bank_query_6m": ("征信", "近6个月银行类查询次数", 1),
    "nonbank_query_3m": ("征信", "近3个月非银（小贷/消金）查询次数", 1),
    "nonbank_query_6m": ("征信", "近6个月非银（小贷/消金）查询次数", 1),
    "days_since_last_query": ("征信", "距最近一次查询的天数", -1),
    "query_org_nunique_6m": ("征信", "近6个月查询机构类型个数", 1),
    # 交易类
    "trans_count_1m": ("交易", "近1个月交易笔数", 1),
    "trans_count_3m": ("交易", "近3个月交易笔数", 1),
    "trans_count_6m": ("交易", "近6个月交易笔数", 1),
    "trans_sum_3m": ("交易", "近3个月交易金额合计", 0),
    "trans_mean_3m": ("交易", "近3个月交易金额均值", 0),
    "trans_std_3m": ("交易", "近3个月交易金额标准差（波动）", 1),
    "trans_sum_6m": ("交易", "近6个月交易金额合计", 0),
    "trans_mean_6m": ("交易", "近6个月交易金额均值", 0),
    "trans_std_6m": ("交易", "近6个月交易金额标准差（波动）", 1),
    "trans_sum_mom_3m": ("交易", "近3个月交易金额环比增长率", 0),
    "in_out_ratio_6m": ("交易", "近6个月入金/出金比例", -1),
    "night_ratio_3m": ("交易", "近3个月夜间交易（22-06点）占比", 1),
    "channel_nunique_6m": ("交易", "近6个月交易渠道多样性", 0),
    "trans_neg_balance_count_3m": ("交易", "近3个月透支（负余额）次数", 1),
    # 资产类
    "total_asset": ("资产", "最新总资产", -1),
    "debt_ratio": ("资产", "最新资产负债率", 1),
    "current_ratio": ("资产", "流动比率", -1),
    "quick_ratio": ("资产", "速动比率", -1),
    "net_margin": ("资产", "净利润率", -1),
    "debt_ratio_change": ("资产", "近两期资产负债率变化", 1),
    # 工商类
    "has_company": ("工商", "是否有工商信息", -1),
    "is_sole_proprietor": ("工商", "是否个体工商户", 1),
    "company_date_err": ("工商", "成立日期早于出生日期（数据错误）", 1),
    "company_age_years": ("工商", "公司经营年限", -1),
    "reg_capital_bucket": ("工商", "注册资本分档（0=缺失档）", -1),
    # 历史逾期类（泄露风险，默认不入模）
    "hist_overdue_max_days": ("历史逾期", "历史最大逾期天数", 1),
    "hist_overdue_count": ("历史逾期", "历史逾期次数", 1),
    "hist_overdue_flag": ("历史逾期", "是否有历史逾期", 1),
}

# 相关性去重时的业务理由（对常见嵌套窗口/同源特征给出解释，其余用通用理由）
CORR_REASON = {
    ("query_cnt_6m", "query_cnt_12m"): "12个月窗口包含6个月，天然高度相关；6个月窗口更贴近近期行为且 IV 更高，保留6个月",
    ("query_cnt_3m", "query_cnt_6m"): "3个月窗口被6个月包含，高度相关；保留 IV 更高的窗口",
    ("trans_count_3m", "trans_count_6m"): "嵌套时间窗口导致的同源高相关，保留 IV 更高的窗口",
    ("trans_std_6m", "trans_std_3m"): "同一交易波动的不同窗口口径，保留 IV 更高的口径",
    ("trans_sum_6m", "trans_mean_6m"): "总额与均值同源（笔数不同导致），保留 IV 更高的口径",
    ("debt_ratio", "quick_ratio"): "负债率与流动性比率同源于资产负债表，保留 IV 更高且业务更常用者",
}


# ============================================================================
# Part 1：数据生成（仅用于模拟 UDP 平台底层表，生成后存为 CSV）
# ============================================================================
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_data():
    """生成 6 张原始表，模拟真实数据质量问题。"""
    np.random.seed(RANDOM_SEED)
    n = N_CUSTOMERS
    print("\n===== Part 1：模拟数据湖生成 =====")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    cust_ids = np.array([f"C{10000 + i}" for i in range(n)])
    latent = np.random.normal(0, 1, n)
    high_risk = latent > 0.5

    # ---- 1. 客户信息表：年龄 2% 缺失、3% 异常；学历 1% 乱码 ----
    age = np.random.normal(38, 9, n).round(0)
    idx = np.random.choice(n, int(n * 0.03), replace=False)
    age[idx] = np.where(np.random.random(len(idx)) < 0.5,
                        np.random.randint(10, 18, len(idx)),
                        np.random.randint(81, 96, len(idx)))
    age[np.random.choice(n, int(n * 0.02), replace=False)] = np.nan
    edu = np.random.choice(["小学", "初中", "高中", "大专", "本科", "硕士", "博士"],
                           n, p=[0.08, 0.18, 0.25, 0.25, 0.18, 0.05, 0.01]).astype(object)
    edu[np.random.choice(n, int(n * 0.01), replace=False)] = "x#@!"
    open_days = np.random.randint(0, (pd.Timestamp("2024-09-30") - START_DATE).days + 1, n)
    open_date = pd.Series(START_DATE + pd.to_timedelta(open_days, unit="D"))
    customer_info = pd.DataFrame({
        "cust_id": cust_ids,
        "age": age,
        "gender": np.random.choice(["男", "女"], n, p=[0.5, 0.5]),
        "education": edu,
        "marriage": np.random.choice(["未婚", "已婚", "离异", "丧偶"], n, p=[0.28, 0.60, 0.09, 0.03]),
        "hukou_type": np.random.choice(["本地城镇", "本地农村", "外地城镇", "外地农村"], n, p=[0.35, 0.20, 0.28, 0.17]),
        "open_date": open_date,
        "cust_source": np.random.choice(["网点自然增长", "线上APP", "客户转介", "广告投放", "合作渠道"],
                                        n, p=[0.30, 0.25, 0.20, 0.15, 0.10]),
    })
    age_filled = np.clip(np.where(np.isnan(age), np.nanmedian(age), age), 18, 80)
    birth_date = pd.Series(open_date - pd.to_timedelta((age_filled * 365.25).round(), unit="D"))

    # ---- 2. 征信查询表：30% 白户、未来日期错误、重复记录 ----
    is_white = np.random.random(n) < 0.30
    months = ((END_DATE - open_date).dt.days / 30.44).clip(1, 40)
    q_rate = 0.20 + np.where(high_risk, 0.80, 0.0) + np.random.uniform(-0.06, 0.06, n)
    n_q = np.random.poisson(months * q_rate).clip(0, 80)
    n_q[is_white] = 0
    q_cust = np.repeat(cust_ids, n_q)
    q_open = np.repeat(open_date.values, n_q)
    q_days = (END_DATE - pd.to_datetime(q_open)).days + 1
    q_date = (pd.to_datetime(q_open) + pd.to_timedelta(np.random.randint(0, q_days, len(q_cust)), unit="D")).to_numpy()
    future = np.random.random(len(q_cust)) < 0.015
    q_date[future] = q_date[future] + pd.to_timedelta(np.random.randint(1, 90, int(future.sum())), unit="D")
    q_risk = np.repeat(high_risk, n_q)
    bank_p = np.where(q_risk, 0.18, 0.60)
    org = np.where(np.random.random(len(q_cust)) < bank_p, "银行",
                   np.where(np.random.random(len(q_cust)) < 0.6, "小贷", "消金"))
    credit_query = pd.DataFrame({
        "cust_id": q_cust,
        "query_date": q_date,
        "query_org_type": org,
        "query_reason": np.random.choice(["贷款审批", "贷后管理", "信用卡审批", "担保资格审查", "本人查询"],
                                         len(q_cust), p=[0.45, 0.20, 0.18, 0.10, 0.07]),
        "query_cnt": (1 + np.random.poisson(np.where(q_risk, 1.0, 0.6), len(q_cust))).clip(1, 4),
    })
    dup_q = credit_query.sample(n=int(len(credit_query) * 0.002), random_state=RANDOM_SEED)
    credit_query = pd.concat([credit_query, dup_q], ignore_index=True)  # 重复记录

    # ---- 3. 交易流水表：极端大额、负余额、重复记录 ----
    t_rate = 0.80 + np.random.uniform(-0.20, 0.35, n) + np.where(high_risk, 0.70, 0.0)
    n_t = np.random.poisson(months * t_rate).clip(5, 300)
    t_cust = np.repeat(cust_ids, n_t)
    t_open = np.repeat(open_date.values, n_t)
    t_risk = np.repeat(high_risk, n_t)
    t_days = (END_DATE - pd.to_datetime(t_open)).days + 1
    trans_date = pd.to_datetime(t_open) + pd.to_timedelta(np.random.randint(0, t_days, len(t_cust)), unit="D")
    night_p = np.where(t_risk, 0.50, 0.08)
    is_night = np.random.random(len(t_cust)) < night_p
    hour = np.where(is_night, np.random.choice([22, 23, 0, 1, 2, 3, 4, 5], len(t_cust)),
                    np.random.randint(8, 22, len(t_cust)))
    trans_time = (pd.Series(hour).astype(str).str.zfill(2) + ":"
                  + pd.Series(np.random.randint(0, 60, len(t_cust))).astype(str).str.zfill(2) + ":"
                  + pd.Series(np.random.randint(0, 60, len(t_cust))).astype(str).str.zfill(2))
    in_p = np.where(t_risk, 0.30, 0.40)
    is_in = np.random.random(len(t_cust)) < in_p
    irregular = np.where(t_risk, 1.2, 0.15)
    amt = np.random.lognormal(np.where(is_in, 8.6, 6.2) + np.random.normal(0, irregular, len(t_cust)),
                              np.where(is_in, 0.5, 1.0), len(t_cust))
    is_biz = np.repeat(np.random.random(n) < 0.01, n_t)
    amt = np.where(is_biz & (np.random.random(len(t_cust)) < 0.10),
                   amt * np.random.uniform(20, 200, len(t_cust)), amt)
    trans_amt = np.where(is_in, amt, -amt).round(2)
    trans_type = np.where(is_in, np.random.choice(["转账", "理财"], len(t_cust), p=[0.7, 0.3]),
                          np.random.choice(["消费", "转账", "取现"], len(t_cust), p=[0.5, 0.3, 0.2]))
    trans_channel = np.random.choice(["网银", "POS", "ATM", "柜台"], len(t_cust), p=[0.40, 0.25, 0.20, 0.15])
    bal_map = pd.Series(np.random.lognormal(9.5, 0.6, n).round(2), index=cust_ids)
    tmp = pd.DataFrame({"cust_id": t_cust, "trans_amt": trans_amt})
    tmp["_cum"] = tmp.groupby("cust_id")["trans_amt"].cumsum()
    bal = bal_map.reindex(t_cust).to_numpy() + tmp["_cum"].to_numpy()
    neg = t_risk & (np.random.random(len(t_cust)) < 0.04)
    bal = np.where(neg, bal - np.random.randint(1000, 10000, len(t_cust)), bal)
    transaction_log = pd.DataFrame({
        "cust_id": t_cust, "trans_date": trans_date, "trans_time": trans_time,
        "trans_amt": trans_amt, "trans_type": trans_type,
        "trans_channel": trans_channel,
        "balance_after_trans": np.clip(bal, -50000, 5_000_000).round(2),
    })
    dup_t = transaction_log.sample(n=int(len(transaction_log) * 0.004), random_state=RANDOM_SEED)
    transaction_log = pd.concat([transaction_log, dup_t], ignore_index=True)

    # ---- 4. 资产负债表：多期/单期、极端离群值 ----
    has_bs = np.random.random(n) < 0.70
    n_rep = 1 + np.random.choice([0, 1, 2], n, p=[0.50, 0.35, 0.15])
    base_asset = np.random.lognormal(12.8, 0.75, n)
    target_ratio = np.where(high_risk, np.random.beta(3, 2, n), np.random.beta(2, 6, n))
    target_ratio[np.random.random(n) < np.where(high_risk, 0.05, 0.15)] = 0.0
    is_huge = np.random.random(n) < 0.02
    bs_rows = []
    for i in range(n):
        if not has_bs[i]:
            continue
        first = min(open_date[i] + pd.Timedelta(days=int(np.random.randint(30, 121))), OBS_DATE)
        for k in range(n_rep[i]):
            rpt = first + pd.Timedelta(days=int(k * np.random.randint(150, 210)))
            if rpt > OBS_DATE:
                break
            asset = base_asset[i] * (1.04 ** k) * np.random.uniform(0.85, 1.15)
            if is_huge[i]:
                asset *= np.random.uniform(10, 100)
            ratio = np.clip(target_ratio[i] + np.random.normal(0, 0.06), 0.0, 1.3)
            liab = asset * ratio
            cur_a = asset * np.random.uniform(0.35, 0.6)   # 流动资产占比相对稳定
            cur_l = liab * np.random.uniform(0.7, 1.0)     # 流动负债与总负债强相关
            inv = cur_a * np.random.uniform(0.1, 0.5)
            rev = asset * np.random.uniform(0.3, 1.5)
            margin = np.random.normal(0.08, 0.08) + np.where(high_risk[i], -0.06, 0.0)
            bs_rows.append((cust_ids[i], rpt, round(asset, 2), round(liab, 2),
                            round(cur_a, 2), round(cur_l, 2), round(inv, 2),
                            round(rev, 2), round(rev * margin, 2),
                            round(rev * margin + np.random.normal(0, rev * 0.05), 2)))
    balance_sheet = pd.DataFrame(bs_rows, columns=[
        "cust_id", "report_date", "total_asset", "total_liability",
        "current_asset", "current_liability", "inventory",
        "revenue", "net_profit", "cash_flow_operating"])

    # ---- 5. 工商信息表：注册资本缺失/为0、成立日期早于出生日期 ----
    has_co = np.random.random(n) < 0.60
    co_type = np.random.choice(["个体工商户", "有限责任公司", "股份有限公司", "合伙企业"],
                               n, p=[0.45, 0.40, 0.08, 0.07])
    # 业务画像：高风险客户更可能是抗风险能力弱的个体工商户
    co_type = np.where(high_risk & (np.random.random(n) < 0.35), "个体工商户", co_type)
    reg = np.random.lognormal(np.where(co_type == "个体工商户", 12.5, 14.0),
                              np.where(co_type == "个体工商户", 1.2, 1.5))
    reg = np.where(high_risk, reg * np.random.uniform(0.4, 0.8, n), reg)  # 高风险客户注册资本更低
    indiv = co_type == "个体工商户"
    cap_miss = indiv & (np.random.random(n) < 0.15)
    reg[cap_miss] = np.nan
    reg[indiv & np.isnan(reg)] = 0.0
    est_delay = np.random.randint(0, 35 * 365, n)
    # 高风险客户公司成立更晚（经营年限更短、抗风险经验更少）
    est_delay = np.where(high_risk,
                         np.clip((est_delay * 1.6).astype(int), 0, 35 * 365), est_delay)
    est = pd.Series(birth_date + pd.to_timedelta(est_delay, unit="D"))
    err = np.random.random(n) < 0.015
    est[err] = birth_date[err] - pd.to_timedelta(np.random.randint(1, 20 * 365, int(err.sum())), unit="D")
    est = pd.Series(np.minimum(est.to_numpy(), np.datetime64(OBS_DATE)))
    company_info = pd.DataFrame({
        "cust_id": cust_ids, "company_type": co_type, "registered_capital": reg.round(2),
        "establish_date": est,
        "industry_code": np.random.choice(["制造业", "批发零售", "建筑业", "服务业", "农林牧渔", "信息技术"], n,
                                          p=[0.20, 0.25, 0.15, 0.25, 0.08, 0.07]),
        "annual_check_status": np.where(
            high_risk & (np.random.random(n) < 0.25), "异常",
            np.random.choice(["正常", "异常", "未年报"], n, p=[0.85, 0.10, 0.05])),
    })[has_co]

    # ---- 6. 逾期表现表：历史逾期（2022~2024）+ 表现期逾期（2025H1） ----
    intercept = 2.7
    for _ in range(30):
        cur = sigmoid(1.45 * latent - intercept).mean()
        intercept += 0.02 if cur > 0.10 else -0.02
    is_default = np.random.random(n) < sigmoid(1.45 * latent - intercept)
    hist_flag = np.random.random(n) < sigmoid(1.0 * latent - 1.6)
    rows = []
    hist_idx = np.arange(n)[hist_flag]
    h_ev = np.random.poisson(1.2, len(hist_idx)).clip(1, 3)
    h_cust = np.repeat(cust_ids[hist_idx], h_ev)
    h_open = np.repeat(open_date.values[hist_idx], h_ev)
    h_days = (OBS_DATE - pd.to_datetime(h_open)).days.to_numpy().clip(1, 1000)
    h_date = pd.to_datetime(h_open) + pd.to_timedelta(np.random.randint(0, h_days + 1, len(h_cust)), unit="D")
    h_od = np.random.choice([1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90], len(h_cust),
                            p=[0.2, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01])
    rows.extend(zip(h_cust, h_date, h_od, np.random.lognormal(8.5, 1.0, len(h_cust)).round(2)))
    d_idx = np.arange(n)[is_default]
    d_ev = np.random.poisson(1.5, len(d_idx)).clip(1, 3)
    d_cust = np.repeat(cust_ids[d_idx], d_ev)
    d_date = TARGET_START + pd.to_timedelta(
        np.random.randint(0, (TARGET_END - TARGET_START).days + 1, len(d_cust)), unit="D")
    d_od = np.random.choice([30, 35, 45, 60, 75, 90], len(d_cust), p=[0.3, 0.2, 0.2, 0.15, 0.10, 0.05])
    rows.extend(zip(d_cust, d_date, d_od, np.random.lognormal(9.0, 1.0, len(d_cust)).round(2)))
    mild = np.arange(n)[~is_default]
    mild = mild[np.random.random(len(mild)) < 0.15]
    m_ev = np.random.poisson(1.0, len(mild)).clip(1, 2)
    m_cust = np.repeat(cust_ids[mild], m_ev)
    m_date = TARGET_START + pd.to_timedelta(
        np.random.randint(0, (TARGET_END - TARGET_START).days + 1, len(m_cust)), unit="D")
    m_od = np.random.choice([1, 2, 5, 10, 15, 25], len(m_cust), p=[0.3, 0.25, 0.2, 0.15, 0.07, 0.03])
    rows.extend(zip(m_cust, m_date, m_od, np.random.lognormal(7.5, 1.0, len(m_cust)).round(2)))
    overdue_history = pd.DataFrame(rows, columns=["cust_id", "overdue_date", "overdue_days", "overdue_amt"])

    tables = {
        "customer_info": customer_info, "credit_query": credit_query,
        "transaction_log": transaction_log, "balance_sheet": balance_sheet,
        "company_info": company_info, "overdue_history": overdue_history,
    }
    for name, df in tables.items():
        df.to_csv(DATA_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"  {name}.csv：{len(df):>8} 行")
    print(f"  逾期率（表现期 >=30 天）：{is_default.mean():.2%}")
    return tables


# ============================================================================
# Part 2：SQL 特征工程的 pandas 镜像（与 feature_engineering.sql 同口径）
# ============================================================================
def build_wide_table(tables):
    """用 pandas 复现 SQL 的全部特征逻辑，产出同样的建模宽表。"""
    print("\n===== Part 2：特征工程（SQL 逻辑的 pandas 镜像） =====")
    ci, cq, tl, bs, co, oh = (tables[k] for k in
                              ["customer_info", "credit_query", "transaction_log",
                               "balance_sheet", "company_info", "overdue_history"])
    # 与 SQL 第 1 节一致：去重 + 剔除未来日期
    cq = cq.drop_duplicates()
    cq = cq[cq["query_date"] <= OBS_DATE]
    tl = tl.drop_duplicates().copy()
    bs = bs.drop_duplicates()

    # ---- 客户基础：年龄清洗（异常→众数，缺失→中位数）+ 分类编码 ----
    df = ci.copy()
    valid = df["age"].dropna()
    valid = valid[(valid >= 18) & (valid <= 80)]
    age_mode = valid.mode().iloc[0]
    age_median = valid.median()
    df["age"] = np.where((df["age"] < 18) | (df["age"] > 80), age_mode,
                         np.where(df["age"].isna(), age_median, df["age"]))
    df["gender"] = df["gender"].map({"男": 1, "女": 0}).fillna(0).astype(int)
    df["education_code"] = df["education"].map(
        {"小学": 1, "初中": 2, "高中": 3, "大专": 4, "本科": 5, "硕士": 6, "博士": 7}).fillna(0).astype(int)
    df["marriage_code"] = df["marriage"].map(
        {"未婚": 0, "已婚": 1, "离异": 2, "丧偶": 3}).fillna(0).astype(int)
    df["hukou_code"] = df["hukou_type"].map(
        {"本地城镇": 0, "本地农村": 1, "外地城镇": 2, "外地农村": 3}).fillna(0).astype(int)
    df["cust_source_code"] = df["cust_source"].map(
        {"网点自然增长": 0, "线上APP": 1, "客户转介": 2, "广告投放": 3, "合作渠道": 4}).fillna(0).astype(int)

    # ---- 征信类特征（与 SQL credit_feat 一致） ----
    white_set = set(ci["cust_id"]) - set(cq["cust_id"])
    def q_sum(start, col, org=None):
        d = cq[cq["query_date"] >= start]
        if org == "bank":
            d = d[d["query_org_type"] == "银行"]
        elif org == "nonbank":
            d = d[d["query_org_type"] != "银行"]
        return d.groupby("cust_id")["query_cnt"].sum().rename(col)
    for start, lab in [(pd.Timestamp("2024-12-01"), "1m"), (pd.Timestamp("2024-10-01"), "3m"),
                       (pd.Timestamp("2024-07-01"), "6m"), (pd.Timestamp("2024-01-01"), "12m")]:
        df = df.merge(q_sum(start, f"query_cnt_{lab}"), on="cust_id", how="left")
        df = df.merge(q_sum(start, f"bank_query_{lab}", "bank"), on="cust_id", how="left")
        df = df.merge(q_sum(start, f"nonbank_query_{lab}", "nonbank"), on="cust_id", how="left")
    q_cols = [c for c in df.columns if c.startswith(("query_cnt_", "bank_query_", "nonbank_query_"))]
    for c in q_cols:
        df[c] = df[c].fillna(0)
        df.loc[df["cust_id"].isin(white_set), c] = -1
    last_q = cq.groupby("cust_id")["query_date"].max()
    df = df.merge(last_q.rename("_last_q"), on="cust_id", how="left")
    df["days_since_last_query"] = (OBS_DATE - df["_last_q"]).dt.days
    df.loc[df["cust_id"].isin(white_set), "days_since_last_query"] = -1
    df = df.drop(columns="_last_q")
    org6 = cq[cq["query_date"] >= pd.Timestamp("2024-07-01")].groupby("cust_id")["query_org_type"].nunique()
    df = df.merge(org6.rename("query_org_nunique_6m"), on="cust_id", how="left")
    df["query_org_nunique_6m"] = df["query_org_nunique_6m"].fillna(0).astype(int)
    df.loc[df["cust_id"].isin(white_set), "query_org_nunique_6m"] = -1
    df["is_credit_white"] = df["cust_id"].isin(white_set).astype(int)

    # ---- 交易类特征（与 SQL txn_feat 一致） ----
    tl["trans_hour"] = tl["trans_time"].str[:2].astype(int)
    def t_agg(start, label):
        d = tl[tl["trans_date"] >= start]
        g = d.groupby("cust_id")["trans_amt"].agg(["count", "sum", "mean", "std"])
        g.columns = [f"trans_count_{label}", f"trans_sum_{label}",
                     f"trans_mean_{label}", f"trans_std_{label}"]
        return g
    for start, lab in [(pd.Timestamp("2024-12-01"), "1m"), (pd.Timestamp("2024-10-01"), "3m"),
                       (pd.Timestamp("2024-07-01"), "6m")]:
        df = df.merge(t_agg(start, lab), on="cust_id", how="left")
        df[f"trans_count_{lab}"] = df[f"trans_count_{lab}"].fillna(0).astype(int)
        for c in [f"trans_sum_{lab}", f"trans_mean_{lab}", f"trans_std_{lab}"]:
            df[c] = df[c].fillna(0)
    prev = tl[(tl["trans_date"] >= pd.Timestamp("2024-07-01")) & (tl["trans_date"] < pd.Timestamp("2024-10-01"))]
    prev_sum = prev.groupby("cust_id")["trans_amt"].sum().rename("_prev")
    df = df.merge(prev_sum, on="cust_id", how="left")
    df["_prev"] = df["_prev"].fillna(0)
    df["trans_sum_mom_3m"] = np.where(df["_prev"] != 0,
                                      (df["trans_sum_3m"] - df["_prev"]) / np.abs(df["_prev"]), 0)
    df = df.drop(columns="_prev")
    t6 = tl[tl["trans_date"] >= pd.Timestamp("2024-07-01")]
    in6 = t6[t6["trans_amt"] > 0].groupby("cust_id")["trans_amt"].sum().rename("_in")
    out6 = t6[t6["trans_amt"] < 0].groupby("cust_id")["trans_amt"].sum().abs().rename("_out")
    df = df.merge(in6, on="cust_id", how="left").merge(out6, on="cust_id", how="left")
    df["_in"] = df["_in"].fillna(0)
    df["_out"] = df["_out"].fillna(0)
    df["in_out_ratio_6m"] = np.where(df["_out"] > 0, df["_in"] / df["_out"],
                                     np.where(df["_in"] > 0, 99.0, 0.0))
    df = df.drop(columns=["_in", "_out"])
    t3 = tl[tl["trans_date"] >= pd.Timestamp("2024-10-01")]
    night3 = t3[(t3["trans_hour"] >= 22) | (t3["trans_hour"] < 6)].groupby("cust_id").size().rename("_n3")
    df = df.merge(night3, on="cust_id", how="left")
    df["_n3"] = df["_n3"].fillna(0).astype(int)
    df["night_ratio_3m"] = df["_n3"] / df["trans_count_3m"].where(df["trans_count_3m"] > 0, np.nan)
    df["night_ratio_3m"] = df["night_ratio_3m"].fillna(0)
    df = df.drop(columns="_n3")
    ch6 = t6.groupby("cust_id")["trans_channel"].nunique().rename("channel_nunique_6m")
    df = df.merge(ch6, on="cust_id", how="left")
    df["channel_nunique_6m"] = df["channel_nunique_6m"].fillna(0).astype(int)
    neg3 = t3[t3["balance_after_trans"] < 0].groupby("cust_id").size().rename("trans_neg_balance_count_3m")
    df = df.merge(neg3, on="cust_id", how="left")
    df["trans_neg_balance_count_3m"] = df["trans_neg_balance_count_3m"].fillna(0).astype(int)

    # ---- 资产类特征（与 SQL asset_feat 一致） ----
    bs = bs[bs["report_date"] <= OBS_DATE].sort_values(["cust_id", "report_date"])
    def nth_latest(k):
        return bs.groupby("cust_id").tail(k).groupby("cust_id").first()
    b1, b2 = nth_latest(1), nth_latest(2)
    df = df.merge(b1[["total_asset", "total_liability", "current_asset",
                      "current_liability", "inventory", "revenue", "net_profit"]],
                  on="cust_id", how="left")
    df["debt_ratio"] = df["total_liability"] / df["total_asset"]
    df["current_ratio"] = df["current_asset"] / df["current_liability"].where(df["current_liability"] > 0)
    df["quick_ratio"] = (df["current_asset"] - df["inventory"]).clip(lower=0) / df["current_liability"].where(
        df["current_liability"] > 0)
    df["net_margin"] = df["net_profit"] / df["revenue"].where(df["revenue"] > 0)
    df = df.merge(b2[["total_asset", "total_liability"]].rename(
        columns={"total_asset": "_a2", "total_liability": "_l2"}), on="cust_id", how="left")
    df["debt_ratio_change"] = df["debt_ratio"] - df["_l2"] / df["_a2"]
    df = df.drop(columns=["_a2", "_l2"])

    # ---- 工商类特征（与 SQL company_feat 一致） ----
    df = df.merge(co[["cust_id", "company_type", "registered_capital", "establish_date"]],
                  on="cust_id", how="left")
    df["has_company"] = df["company_type"].notna().astype(int)
    df["is_sole_proprietor"] = (df["company_type"] == "个体工商户").astype(int)
    birth_approx = df["open_date"] - pd.to_timedelta((df["age"] * 365).round(), unit="D")
    df["company_date_err"] = ((df["establish_date"] < birth_approx) & df["establish_date"].notna()).astype(int)
    df["company_age_years"] = (OBS_DATE - df["establish_date"]).dt.days / 365.25
    cap = df["registered_capital"]
    df["reg_capital_bucket"] = np.select(
        [cap.isna() | (cap <= 0), cap < 5e5, cap < 5e6, cap < 5e7], [0, 1, 2, 3], default=4).astype(int)
    df = df.drop(columns=["company_type", "registered_capital", "establish_date"])

    # ---- 历史逾期类特征（与 SQL hist_overdue_feat 一致，泄露风险） ----
    hist = oh[oh["overdue_date"] <= OBS_DATE]
    g = hist.groupby("cust_id")["overdue_days"].agg(["max", "count"]).rename(
        columns={"max": "hist_overdue_max_days", "count": "hist_overdue_count"})
    df = df.merge(g, on="cust_id", how="left")
    df["hist_overdue_max_days"] = df["hist_overdue_max_days"].fillna(0).astype(int)
    df["hist_overdue_count"] = df["hist_overdue_count"].fillna(0).astype(int)
    df["hist_overdue_flag"] = (df["hist_overdue_count"] > 0).astype(int)

    # ---- 目标变量（与 SQL target_tbl 一致） ----
    perf = oh[(oh["overdue_date"] >= TARGET_START) & (oh["overdue_date"] <= TARGET_END)]
    default_set = set(perf[perf["overdue_days"] >= OVERDUE_DAYS]["cust_id"])
    df["is_overdue"] = df["cust_id"].isin(default_set).astype(int)
    df["obs_date"] = OBS_DATE

    feature_cols = [c for c in FEATURE_DICT]   # 与 SQL 输出列一致
    wide = df[["cust_id", "open_date", "obs_date"] + feature_cols + ["is_overdue"]]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    wide.to_csv(OUTPUT_DIR / "modeling_wide_table.csv", index=False, encoding="utf-8-sig")
    print(f"  宽表已生成：{len(wide)} 行 × {len(feature_cols)} 个候选特征")
    print(f"  逾期率：{wide['is_overdue'].mean():.2%}")
    return wide


# ============================================================================
# Part 3：特征筛选（IV / 缺失率 / 相关性 / 分维度精选）
# ============================================================================
def calc_iv(s, y, bins=10):
    """计算单个特征（分箱后）的 IV 值。分箱规则：连续特征等频分箱，离散特征按取值。"""
    d = pd.DataFrame({"x": s, "y": y})
    if s.nunique(dropna=True) <= 5:
        d["bin"] = d["x"].astype("object")
    else:
        try:
            d["bin"] = pd.qcut(d["x"], q=bins, duplicates="drop").astype(str)
        except ValueError:
            d["bin"] = pd.cut(d["x"], bins=bins, duplicates="drop").astype(str)
    d.loc[d["x"].isna(), "bin"] = "缺失"
    g = d.groupby("bin", observed=True).agg(n=("y", "size"), bad=("y", "sum"))
    g["good"] = g["n"] - g["bad"]
    total_bad, total_good = d["y"].sum(), int((1 - d["y"]).sum())
    g["dist_bad"] = (g["bad"] + 0.5) / (total_bad + 0.5 * len(g))
    g["dist_good"] = (g["good"] + 0.5) / (total_good + 0.5 * len(g))
    g["woe"] = np.log(g["dist_bad"] / g["dist_good"])
    return float(((g["dist_bad"] - g["dist_good"]) * g["woe"]).sum())


def feature_selection(wide):
    """按规则顺序筛选 10-15 个入模特征，输出特征筛选报告。"""
    print("\n===== Part 3：特征筛选（IV + 缺失率 + 相关性 + 分维度精选） =====")
    y = wide["is_overdue"]
    feats = list(FEATURE_DICT)

    # 1) 计算每个候选特征的 IV 与缺失率
    iv_map, miss_map = {}, {}
    for f in feats:
        iv_map[f] = calc_iv(wide[f], y)
        miss_map[f] = float(wide[f].isna().mean())
    cand = pd.DataFrame({"feature": feats,
                         "iv": [iv_map[f] for f in feats],
                         "missing_rate": [miss_map[f] for f in feats],
                         "dimension": [FEATURE_DICT[f][0] for f in feats]})

    # 2) 严格按规则筛选
    cand["iv_pass"] = cand["iv"] >= IV_MIN
    cand["miss_pass"] = cand["missing_rate"] <= MISSING_MAX
    cand["leakage_risk"] = cand["dimension"] == "历史逾期"
    cand["reason"] = ""

    # 第一步 + 第二步：IV 与缺失率
    iv_fail = ~cand["iv_pass"]
    cand.loc[iv_fail, "reason"] = (
        "IV=" + cand.loc[iv_fail, "iv"].round(4).astype(str) + f" < {IV_MIN}（无预测力）"
    )
    miss_fail = ~cand["miss_pass"] & cand["iv_pass"]
    cand.loc[miss_fail, "reason"] = (
        "缺失率 " + (cand.loc[miss_fail, "missing_rate"] * 100).round(1).astype(str)
        + "% > 80%（数据不可靠）"
    )
    kept = cand[cand["iv_pass"] & cand["miss_pass"]].copy()

    # 历史逾期特征：与目标同源（泄露风险），默认不入选，报告中明确给出理由
    leak = cand["dimension"] == "历史逾期"
    cand.loc[leak & cand["iv_pass"] & cand["miss_pass"], "reason"] = (
        "与目标同源（泄露风险），实战中通常不允许使用，默认排除"
    )

    # 第三步：相关性去重（保留 IV 更高的特征）
    corr_df = wide[kept["feature"]].fillna(wide[kept["feature"]].median())
    corr = corr_df.corr()
    drop_set, pair_note = set(), {}
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            a, b = kept.iloc[i]["feature"], kept.iloc[j]["feature"]
            if abs(corr.loc[a, b]) > CORR_THRESHOLD:
                low, high = (a, b) if iv_map[a] < iv_map[b] else (b, a)
                if low not in drop_set:
                    drop_set.add(low)
                    pair_note[low] = (high, corr.loc[a, b])
    kept["corr_drop"] = kept["feature"].isin(drop_set)
    kept.loc[kept["corr_drop"], "reason"] = [
        f"与 {pair_note[f][0]} 相关系数 {pair_note[f][1]:.2f} > 0.7，IV 较低被剔除；"
        + CORR_REASON.get((f, pair_note[f][0]), CORR_REASON.get((pair_note[f][0], f),
        "两个特征高度相关，保留 IV 更高且业务上更常用的特征")) for f in kept.loc[kept["corr_drop"], "feature"]]
    kept = kept[~kept["corr_drop"]]

    # 历史逾期特征：泄露风险，默认不入选（报告仍展示其 IV 以便对比）
    if not SELECT_HIST_OVERDUE:
        kept = kept[~kept["leakage_risk"]]

    # 第四步：分维度精选（先保证每维度至少 1 个，再按 IV 补足且遵守维度上限，
    # 最后才放宽上限补齐总数——避免单一维度特征过多）
    sorted_cand = kept.sort_values("iv", ascending=False)
    selected = []
    # 第一轮：每个存在候选的维度至少入选 1 个（取该维度 IV 最高者）
    for dim in sorted_cand["dimension"].unique():
        top = sorted_cand[sorted_cand["dimension"] == dim].iloc[0]
        selected.append(top["feature"])
    # 第二轮：按 IV 从高到低补足，遵守每维度上限
    for f in sorted_cand["feature"]:
        if len(selected) >= FINAL_FEATURE_COUNT:
            break
        if f in selected:
            continue
        dim = FEATURE_DICT[f][0]
        if sum(1 for x in selected if FEATURE_DICT[x][0] == dim) < DIM_CAP[dim]:
            selected.append(f)
    # 第三轮：仍有名额时放宽上限补齐（保证总数达到目标）
    for f in sorted_cand["feature"]:
        if len(selected) >= FINAL_FEATURE_COUNT:
            break
        if f not in selected:
            selected.append(f)
    kept["selected"] = kept["feature"].isin(selected)

    # ---- 汇总报告 ----
    report_rows = []
    for _, r in cand.iterrows():
        sel = "是" if r["feature"] in selected else "否"
        if r["feature"] in selected:
            reason = f"入模：{FEATURE_DICT[r['feature']][1]}；IV={r['iv']:.4f}，缺失率={r['missing_rate']:.1%}"
        else:
            reason = r["reason"] or "未入选（IV 排序靠后或维度名额已满）"
        report_rows.append({
            "特征": r["feature"], "维度": r["dimension"], "IV": round(r["iv"], 4),
            "缺失率": f"{r['missing_rate']:.1%}", "是否入模": sel, "理由": reason,
        })
    report = pd.DataFrame(report_rows)
    report_text = "=" * 90 + "\n特征筛选报告（UDP 平台练习）\n" + "=" * 90 + "\n"
    report_text += f"筛选规则：1) IV<{IV_MIN} 剔除；2) 缺失率>{MISSING_MAX:.0%} 剔除；" \
                   f"3) |相关|>{CORR_THRESHOLD} 保留IV高者；4) 分维度精选 {FINAL_FEATURE_COUNT} 个\n\n"
    report_text += report.to_string(index=False) + "\n\n"
    report_text += "最终入模特征清单（含业务含义）：\n"
    for f in selected:
        dim, meaning, direction = FEATURE_DICT[f]
        direction_txt = {1: "正向（值越大风险越高）", -1: "负向（值越大风险越低）", 0: "方向待业务确认"}[direction]
        report_text += f"  - {f}【{dim}】{meaning}；IV={iv_map[f]:.4f}，缺失率={miss_map[f]:.1%}，{direction_txt}\n"
    (ROOT / "feature_selection_report.txt").write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"特征筛选报告已保存：{ROOT / 'feature_selection_report.txt'}")
    return selected, iv_map, miss_map


# ============================================================================
# Part 4：WOE 分箱 + 逻辑回归 + 评估
# ============================================================================
def ks_statistic(y_true, y_prob):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def psi(expected, actual, n_bins=10):
    """PSI：以 expected 的分位数分箱，比较两样本分布漂移（>0.25 显著）。"""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    valid = expected[~np.isnan(expected)]
    if len(valid) < 50:
        return np.nan
    edges = np.unique(np.nanpercentile(valid, np.linspace(0, 100, n_bins + 1)))
    if len(edges) < 2:
        return np.nan
    def bucket(x):
        if np.isnan(x):
            return len(edges)
        return min(max(int(np.searchsorted(edges, x, side="right") - 1), 0), len(edges) - 1)
    eb = np.array([bucket(x) for x in expected])
    ab = np.array([bucket(x) for x in actual])
    nb = len(edges) + 1
    ep = np.bincount(eb, minlength=nb) / len(expected)
    ap = np.bincount(ab, minlength=nb) / len(actual)
    with np.errstate(divide="ignore", invalid="ignore"):
        logr = np.log(ap / np.where(ep == 0, np.nan, ep))
        contrib = np.where((ap == 0) | (ep == 0), 0.0, (ap - ep) * logr)
    return float(np.nansum(contrib))


def woe_encode(train, a, b, y_train, features):
    """等频分箱 + WOE 编码（分箱规则只在训练集上学习，防止信息泄露）。"""
    print("\n===== Part 4：WOE 分箱与逻辑回归 =====")
    woe_map, bin_edges, woe_corr = {}, {}, {}
    woe_rows = []
    for f in features:
        d = pd.DataFrame({"x": train[f], "y": y_train})
        valid = d["x"].dropna()
        try:
            cuts = pd.qcut(valid, q=WOE_BINS, duplicates="drop")
        except ValueError:
            cuts = pd.cut(valid, bins=WOE_BINS, duplicates="drop")
        edges = sorted(set([-np.inf] + [iv.left for iv in cuts.cat.categories]
                           + [iv.right for iv in cuts.cat.categories] + [np.inf]))
        bins_train = pd.cut(d["x"], bins=edges, include_lowest=True)
        bins_train = bins_train.astype(str).fillna("缺失")
        d["bin"] = bins_train
        g = d.groupby("bin", observed=True).agg(n=("y", "size"), bad=("y", "sum"))
        g["good"] = g["n"] - g["bad"]
        g["x_mean"] = d.groupby("bin", observed=True)["x"].mean()
        tb, tg = int(d["y"].sum()), int((1 - d["y"]).sum())
        g["dist_bad"] = (g["bad"] + 0.5) / (tb + 0.5 * len(g))
        g["dist_good"] = (g["good"] + 0.5) / (tg + 0.5 * len(g))
        g["woe"] = np.log(g["dist_bad"] / g["dist_good"])
        g["iv_contrib"] = (g["dist_bad"] - g["dist_good"]) * g["woe"]
        # 方向校验用：WOE 与"分箱原始值均值"的相关性
        woe_corr[f] = float(
            g.loc[g["x_mean"].notna(), ["woe", "x_mean"]].corr().iloc[0, 1]
        )
        woe_map[f] = g["woe"].to_dict()
        bin_edges[f] = edges
        for bin_name, row in g.iterrows():
            woe_rows.append({"feature": f, "bin": bin_name, "n": int(row["n"]),
                             "bad": int(row["bad"]), "woe": round(row["woe"], 4),
                             "iv_contrib": round(row["iv_contrib"], 4)})
    pd.DataFrame(woe_rows).to_csv(OUTPUT_DIR / "woe_table.csv", index=False, encoding="utf-8-sig")

    def apply_woe(df_):
        out = pd.DataFrame(index=df_.index)
        for f in features:
            bins = pd.cut(df_[f], bins=bin_edges[f], include_lowest=True).astype(str).fillna("缺失")
            out[f] = bins.map(woe_map[f]).fillna(0.0)
        return out
    X_tr, X_a, X_b = apply_woe(train), apply_woe(a), apply_woe(b)
    print(f"WOE 分箱表已保存：{OUTPUT_DIR / 'woe_table.csv'}")
    return X_tr, X_a, X_b, woe_corr


def train_evaluate(wide, features):
    """时间切分 -> 逻辑回归 -> A/B 榜评估 -> PSI -> 分档表。"""
    train, a, b = _temporal_split(wide)
    X_tr, X_a, X_b, woe_corr = woe_encode(train, a, b, train["is_overdue"], features)
    y_tr, y_a, y_b = train["is_overdue"], a["is_overdue"], b["is_overdue"]

    # 逻辑回归（WOE 编码后的特征与目标为线性关系，符合 LR 假设）
    lr = LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_SEED)
    lr.fit(X_tr, y_tr)
    joblib.dump(lr, OUTPUT_DIR / "lr_model.pkl")

    # 系数表 + 业务方向校验。
    # 说明：WOE 为风险导向（WOE 越高表示该箱逾期占比越高），方向信息已编码进
    # WOE，因此系数本身一般应为正；"方向是否符合业务"应校验原始值分箱均值与
    # WOE 的相关性：方向=+1 期望正相关，方向=-1 期望负相关。
    coef = pd.DataFrame({
        "feature": features,
        "coefficient": lr.coef_[0],
        "woe_raw_corr": [woe_corr[f] for f in features],
        "expected_direction": [FEATURE_DICT[f][2] for f in features],
        "business_meaning": [FEATURE_DICT[f][1] for f in features],
    })
    coef["direction_ok"] = coef.apply(
        lambda r: True if r["expected_direction"] == 0
        else (np.sign(r["woe_raw_corr"]) == r["expected_direction"]), axis=1)
    coef.to_csv(OUTPUT_DIR / "lr_coefficients.csv", index=False, encoding="utf-8-sig")
    print("\n逻辑回归系数与业务方向校验：")
    print(coef.to_string(index=False))
    neg_coef = coef[coef["coefficient"] < 0]
    if not neg_coef.empty:
        print("\n⚠️ 以下特征系数为负（风险导向 WOE 下预期为正），可能存在共线性或局部非单调，需讨论：")
        print(neg_coef[["feature", "coefficient", "business_meaning"]].to_string(index=False))
    bad_dir = coef[~coef["direction_ok"]]
    if not bad_dir.empty:
        print("\n⚠️ 以下特征 WOE 方向与业务预期不符，需结合业务讨论：")
        print(bad_dir[["feature", "woe_raw_corr", "expected_direction", "business_meaning"]].to_string(index=False))

    # A/B 榜评估
    metrics = {}
    for name, X, y in [("训练集", X_tr, y_tr), ("A榜", X_a, y_a), ("B榜", X_b, y_b)]:
        p = lr.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, p)
        ks = ks_statistic(y, p)
        metrics[name] = {"auc": auc, "ks": ks}
        print(f"  {name}：AUC={auc:.4f}，KS={ks:.4f}，样本={len(y)}，逾期率={y.mean():.2%}")
    final_ks = metrics["A榜"]["ks"] * FINAL_A_WEIGHT + metrics["B榜"]["ks"] * FINAL_B_WEIGHT
    final_auc = metrics["A榜"]["auc"] * FINAL_A_WEIGHT + metrics["B榜"]["auc"] * FINAL_B_WEIGHT
    print(f"\n最终得分（A榜×10% + B榜×90%）：KS={final_ks:.4f}，AUC={final_auc:.4f}")

    # PSI 稳定性（基于原始特征值，训练集 vs B榜）
    psi_rows = []
    for f in features:
        psi_tr_b = psi(train[f], b[f])
        psi_a_b = psi(a[f], b[f])
        psi_rows.append({"feature": f, "psi_train_to_B": round(psi_tr_b, 4),
                         "psi_A_to_B": round(psi_a_b, 4),
                         "flag": "⚠️>0.25" if (psi_a_b or 0) > 0.25 else ""})
    psi_df = pd.DataFrame(psi_rows).sort_values("psi_A_to_B", ascending=False)
    psi_df.to_csv(OUTPUT_DIR / "psi_table.csv", index=False, encoding="utf-8-sig")
    print("\n入模特征 PSI（A榜->B榜）：")
    print(psi_df.to_string(index=False))

    # 分档表（B榜，10 等份）
    p_b = lr.predict_proba(X_b)[:, 1]
    dec = pd.DataFrame({"prob": p_b, "is_overdue": y_b.values}).sort_values("prob", ascending=False)
    dec["decile"] = np.ceil((np.arange(len(dec)) + 1) / len(dec) * 10).astype(int)
    g = dec.groupby("decile").agg(n=("is_overdue", "size"), n_bad=("is_overdue", "sum")).reset_index()
    g["bad_rate"] = g["n_bad"] / g["n"]
    g["cum_n_pct"] = g["n"].cumsum() / g["n"].sum()
    g["cum_bad_capture"] = g["n_bad"].cumsum() / g["n_bad"].sum()
    g["cum_bad_share"] = g["n_bad"].cumsum() / g["n"].cumsum()
    g.to_csv(OUTPUT_DIR / "decile_table.csv", index=False, encoding="utf-8-sig")
    print("\nB榜模型分数分档表：")
    print(g.to_string(index=False))

    # 评估汇总
    summary = pd.DataFrame(metrics).T
    summary.loc["最终得分_KS", "B榜"] = final_ks
    summary.loc["最终得分_AUC", "B榜"] = final_auc
    summary.to_csv(OUTPUT_DIR / "evaluation_summary.csv", encoding="utf-8-sig")
    return metrics, final_ks, final_auc, coef, psi_df, g


def _temporal_split(wide):
    """按开户日期升序切分：训练 70% / A榜 15% / B榜 15%（同一天用ID哈希稳定排序）。"""
    import hashlib
    df = wide.copy()
    df["_sk1"] = df["open_date"].astype("int64")
    df["_sk2"] = df["cust_id"].map(
        lambda x: int(hashlib.md5(str(x).encode()).hexdigest()[:8], 16))
    df = df.sort_values(["_sk1", "_sk2"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    n1, n2 = int(n * SPLIT_RATIOS[0]), int(n * SPLIT_RATIOS[1])
    train, a, b = df.iloc[:n1], df.iloc[n1:n1 + n2], df.iloc[n1 + n2:]
    print(f"\n时间切分：训练 {len(train)}（{len(train)/n:.1%}，逾期率 {train['is_overdue'].mean():.2%}），"
          f"A榜 {len(a)}（{len(a)/n:.1%}，逾期率 {a['is_overdue'].mean():.2%}），"
          f"B榜 {len(b)}（{len(b)/n:.1%}，逾期率 {b['is_overdue'].mean():.2%}）")
    return train, a, b


# ============================================================================
# Part 5：报告素材（业务含义 / 分档表 / 建模总结）
# ============================================================================
def report_materials(features, iv_map, miss_map, metrics, final_ks, final_auc, coef, dec):
    lines = ["# 建模报告素材（UDP 平台练习）\n",
             "## 一、最终入模特征：业务含义与影响方向\n"]
    for f in features:
        dim, meaning, direction = FEATURE_DICT[f]
        d_txt = {1: "正向", -1: "负向", 0: "方向待确认"}[direction]
        coef_v = coef.loc[coef["feature"] == f, "coefficient"].iloc[0]
        direction_ok = coef.loc[coef["feature"] == f, "direction_ok"].iloc[0]
        corr_v = coef.loc[coef["feature"] == f, "woe_raw_corr"].iloc[0]
        ok_txt = "" if direction_ok else "（⚠️WOE方向与业务预期不符，需讨论）"
        lines.append(f"- {meaning}（{f}，{dim}类）：IV={iv_map[f]:.4f}，缺失率={miss_map[f]:.1%}，"
                     f"预期{d_txt}，WOE-原始值相关 {corr_v:+.3f}，模型系数 {coef_v:+.4f}{ok_txt}")
    lines += ["", "## 二、模型分数分档表现（B榜）",
              "", "| 档位 | 样本量 | 逾期数 | 逾期率 | 累计样本占比 | 累计坏账捕获率 | 累计坏账占比 |"]
    for _, r in dec.iterrows():
        lines.append(f"| {int(r['decile'])} | {int(r['n'])} | {int(r['n_bad'])} | {r['bad_rate']:.2%} | "
                     f"{r['cum_n_pct']:.1%} | {r['cum_bad_capture']:.1%} | {r['cum_bad_share']:.1%} |")
    lines += ["", "## 三、建模过程总结",
              f"- 样本量：{N_CUSTOMERS} 客户；训练/前70%，A榜/15%，B榜/15%；",
              f"- 候选特征：44 个；筛选流程：IV≥0.02 → 缺失率≤80% → 相关性去重 → 分维度精选；",
              f"- 入模特征：{len(features)} 个（覆盖征信/交易/资产/工商等维度）；",
              f"- 模型：逻辑回归（等频分箱 + WOE 编码）；",
              f"- A榜：AUC={metrics['A榜']['auc']:.4f}，KS={metrics['A榜']['ks']:.4f}；"
              f"B榜：AUC={metrics['B榜']['auc']:.4f}，KS={metrics['B榜']['ks']:.4f}；",
              f"- 最终得分（A×10%+B×90%）：KS={final_ks:.4f}，AUC={final_auc:.4f}；",
              "- 稳定性：入模特征 PSI 见 psi_table.csv，PSI>0.25 的特征已在表中标记，"
              "建议在报告中说明漂移原因并考虑监控/回退机制。"]
    out = OUTPUT_DIR / "report_materials.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告素材已保存：{out}")


def main():
    np.random.seed(RANDOM_SEED)
    tables = generate_data()
    wide = build_wide_table(tables)
    features, iv_map, miss_map = feature_selection(wide)
    metrics, final_ks, final_auc, coef, psi_df, dec = train_evaluate(wide, features)
    report_materials(features, iv_map, miss_map, metrics, final_ks, final_auc, coef, dec)
    print("\n" + "=" * 90)
    print("全部完成 ✅ 交付物：feature_engineering.sql / model_training.py / feature_selection_report.txt")
    print("=" * 90)


if __name__ == "__main__":
    main()
