# -*- coding: utf-8 -*-
"""
第二步：取数、清洗、特征工程（2_etl_feature.py）
=================================================
职责：
  1. 从数据湖取数：所有特征严格限定在观察点 2024-12-31 之前；
  2. 数据清洗：针对上一步注入的真实问题给出可解释的清洗策略；
  3. 特征工程：征信类 / 交易类 / 资产负债类 / 工商类 / 历史逾期类特征；
  4. 目标变量：表现期（2025-01-01 ~ 2025-06-30）是否发生逾期 >= 30 天；
  5. 输出建模宽表 modeling_wide_table.csv。

数据泄露防范是本脚本的核心纪律：
  - 特征只使用观察点前的数据；
  - 表现期数据只用于构造目标变量；
  - 历史逾期特征单独标记（默认不纳入模型），由使用者决定。

运行：python 2_etl_feature.py
输出：output/modeling_wide_table.csv
"""

import numpy as np
import pandas as pd

import config as cfg
from utils.helpers import ensure_dir, print_step, setup_console_utf8

# ---------------- 时间窗口定义 ----------------
# 观察点为 2024-12-31，各窗口采用"自然月起点"口径，便于业务解释：
W1M = pd.Timestamp("2024-12-01")    # 近 1 个月
W3M = pd.Timestamp("2024-10-01")    # 近 3 个月
W6M = pd.Timestamp("2024-07-01")    # 近 6 个月
W12M = pd.Timestamp("2024-01-01")   # 近 12 个月
PREV3M = pd.Timestamp("2024-07-01") # 环比基准窗口（近3个月之前3个月）

# ---------------- 分类编码映射（保证确定性） ----------------
EDU_MAP = {"未知": 0, "小学": 1, "初中": 2, "高中": 3, "大专": 4, "本科": 5, "硕士": 6, "博士": 7}
MARRIAGE_MAP = {"未婚": 0, "已婚": 1, "离异": 2, "丧偶": 3}
HUKOU_MAP = {"本地城镇": 0, "本地农村": 1, "外地城镇": 2, "外地农村": 3}
SOURCE_MAP = {"网点自然增长": 0, "线上APP": 1, "客户转介": 2, "广告投放": 3, "合作渠道": 4}


def load_lake():
    """读取数据湖 7 张表，统一解析日期列。"""
    parse = {
        "ods_customer_info": ["open_date"],
        "ods_credit_query_detail": ["query_date"],
        "ods_transaction_log": ["trans_date"],
        "ods_balance_sheet": ["report_date"],
        "ods_company_info": ["establish_date"],
        "ods_overdue_history": ["overdue_date"],
        "ods_cust_relation": [],
    }
    tables = {}
    for name, date_cols in parse.items():
        tables[name] = pd.read_csv(
            cfg.DATALAKE_DIR / f"{name}.csv", parse_dates=date_cols
        )
    return tables


def clean_customer_info(df):
    """客户基本信息清洗。

    业务原因：
      - 年龄异常（<18 或 >80）多为录入错误，用"众数"填充（取最普遍的年龄，
        比中位数更贴近真实分布主体）；
      - 年龄缺失用"中位数"填充（缺失比例低，中位数稳健）；
      - 学历乱码统一归为"未知"，保留一档而非删除样本。
    """
    df = df.copy()
    print("\n--- 客户信息清洗 ---")

    # 1) 年龄异常值：先用众数填充
    valid_age = df["age"].dropna()
    valid_age = valid_age[(valid_age >= 18) & (valid_age <= 80)]
    age_mode = valid_age.mode().iloc[0] if not valid_age.empty else np.nan
    n_anom = int(((df["age"] < 18) | (df["age"] > 80)).sum())
    df.loc[(df["age"] < 18) | (df["age"] > 80), "age"] = age_mode
    print(f"年龄异常 {n_anom} 个 -> 众数填充（{age_mode}）")

    # 2) 年龄缺失：用中位数填充
    age_median = df["age"].median()
    n_miss = int(df["age"].isna().sum())
    df["age"] = df["age"].fillna(age_median)
    print(f"年龄缺失 {n_miss} 个 -> 中位数填充（{age_median}）")

    # 3) 学历乱码 -> 未知
    valid_edu = set(EDU_MAP) - {"未知"}
    n_edu = int((~df["education"].isin(valid_edu)).sum())
    df.loc[~df["education"].isin(valid_edu), "education"] = "未知"
    print(f"学历乱码/未知 {n_edu} 个 -> 归为'未知'")

    # 4) 分类编码
    df["education_code"] = df["education"].map(EDU_MAP).fillna(0).astype(int)
    df["marriage_code"] = df["marriage"].map(MARRIAGE_MAP).fillna(0).astype(int)
    df["hukou_code"] = df["hukou_type"].map(HUKOU_MAP).fillna(0).astype(int)
    df["cust_source_code"] = df["cust_source"].map(SOURCE_MAP).fillna(0).astype(int)
    df["gender"] = df["gender"].map({"男": 1, "女": 0}).fillna(0).astype(int)
    return df


def clean_credit_query(df_q, customer_ids):
    """征信查询清洗。

    业务原因：
      - 未来日期是数据错误（不可能在 2024-12-31 之前产生 2025 年的查询），
        特征构造前直接剔除；
      - 白户（无任何查询记录）与"查询 0 次"含义不同：白户是完全没有征信
        信号，因此用 -1 填充并单独打标志位，而不是当作 0 次。
    """
    df_q = df_q.copy()
    print("\n--- 征信查询清洗 ---")
    n_future = int((df_q["query_date"] > cfg.END_DATE).sum())
    df_q = df_q[df_q["query_date"] <= cfg.END_DATE]
    print(f"未来日期查询 {n_future} 条已剔除（特征只能使用观察点前数据）")

    all_cust = pd.DataFrame({"cust_id": customer_ids})
    have_query = set(df_q["cust_id"])
    white_cust = all_cust[~all_cust["cust_id"].isin(have_query)]["cust_id"]
    print(f"征信白户客户数：{len(white_cust)}")
    return df_q, white_cust


def clean_transaction(df_t):
    """交易流水清洗。

    业务原因：
      - 交易金额极端值（企业主大额进出）会严重拉高均值/方差，用 1%/99%
        分位数做缩尾（winsorize），既保留真实分布主体又控制异常影响；
      - 余额为负（透支）本身是风险信号，不做删除，后续生成负余额次数特征。
    """
    df_t = df_t.copy()
    print("\n--- 交易流水清洗 ---")
    lo, hi = df_t["trans_amt"].quantile([0.01, cfg.TRANS_AMT_CAP_QUANTILE])
    n_clip = int(((df_t["trans_amt"] < lo) | (df_t["trans_amt"] > hi)).sum())
    df_t["trans_amt"] = df_t["trans_amt"].clip(lo, hi)
    print(f"交易金额缩尾边界：[{lo:.2f}, {hi:.2f}]，共调整 {n_clip} 条")
    n_neg_bal = int((df_t["balance_after_trans"] < 0).sum())
    print(f"交易后余额为负 {n_neg_bal} 条：保留（负余额本身是风险信号）")
    df_t["trans_hour"] = df_t["trans_time"].str[:2].astype(int)
    return df_t


def clean_relation(df_r):
    """关联关系清洗：循环关联去重。

    业务原因：A 担保 B 与 B 担保 A 是同一事实的两条记录，直接统计会造成
    关联关系数量虚高。按 (min_id, max_id, 关系类型) 归一化后去重，
    保留"去重后的关联关系数"作为特征。
    """
    df_r = df_r.copy()
    print("\n--- 关联关系清洗 ---")
    before = len(df_r)
    df_r["_pair"] = df_r[["cust_id", "related_cust_id"]].apply(
        lambda r: tuple(sorted(r)), axis=1
    )
    df_r = df_r.drop_duplicates(subset=["_pair", "relation_type"]).drop(columns="_pair")
    print(f"循环关联去重：{before} -> {len(df_r)} 条")
    return df_r


def clean_company(df_c, birth_map):
    """工商信息清洗。

    业务原因：
      - 成立日期早于客户出生日期是明显的数据错误，置为缺失并单独打标志位；
      - 注册资本为 0 或空说明无有效披露，归为"缺失档"而非数值 0。
    """
    df_c = df_c.copy()
    print("\n--- 工商信息清洗 ---")
    df_c["birth_date"] = df_c["cust_id"].map(birth_map)
    n_err = int((df_c["establish_date"] < df_c["birth_date"]).sum())
    df_c["company_date_err"] = (df_c["establish_date"] < df_c["birth_date"]).astype(int)
    df_c.loc[df_c["establish_date"] < df_c["birth_date"], "establish_date"] = pd.NaT
    print(f"成立日期早于出生日期 {n_err} 条：置为缺失并标记 company_date_err")
    return df_c


def feature_credit(df, df_q, white_cust):
    """【征信类特征】
    近1/3/6/12个月查询次数（区分银行/非银）、距最近查询天数、近6个月机构类型数。
    白户统一用 -1 填充（与"0 次"区分）。
    """
    df = df.copy()
    q = df_q
    white_set = set(white_cust)

    def window_count(start, label, org=None):
        d = q[q["query_date"] >= start]
        if org == "bank":
            d = d[d["query_org_type"] == "银行"]
        elif org == "nonbank":
            d = d[d["query_org_type"] != "银行"]
        g = d.groupby("cust_id")["query_cnt"].sum().rename(label)
        return g

    for start, lab in [(W1M, "1m"), (W3M, "3m"), (W6M, "6m"), (W12M, "12m")]:
        df = df.merge(window_count(start, f"query_cnt_{lab}"), on="cust_id", how="left")
        df = df.merge(window_count(start, f"bank_query_{lab}", "bank"), on="cust_id", how="left")
        df = df.merge(
            window_count(start, f"nonbank_query_{lab}", "nonbank"), on="cust_id", how="left"
        )

    # 白户：查询次数填充 -1；非白户：窗口内无查询为 0
    q_cols = [c for c in df.columns if c.startswith(("query_cnt_", "bank_query_", "nonbank_query_"))]
    for c in q_cols:
        df[c] = df[c].fillna(0).astype(float)
        df.loc[df["cust_id"].isin(white_set), c] = -1.0

    # 距最近一次查询天数：白户为 -1
    last_q = q.groupby("cust_id")["query_date"].max()
    df = df.merge(last_q.rename("_last_q"), on="cust_id", how="left")
    df["days_since_last_query"] = (cfg.OBS_DATE - df["_last_q"]).dt.days
    df.loc[df["cust_id"].isin(white_set), "days_since_last_query"] = -1
    df = df.drop(columns="_last_q")

    # 近 6 个月查询机构类型个数
    org6 = q[q["query_date"] >= W6M].groupby("cust_id")["query_org_type"].nunique()
    df = df.merge(org6.rename("query_org_nunique_6m"), on="cust_id", how="left")
    df["query_org_nunique_6m"] = df["query_org_nunique_6m"].fillna(0).astype(int)
    df.loc[df["cust_id"].isin(white_set), "query_org_nunique_6m"] = -1

    df["is_credit_white"] = df["cust_id"].isin(white_set).astype(int)
    return df


def feature_transaction(df, df_t):
    """【交易类特征】
    近1/3/6个月笔数/总额/均值/标准差；近3个月金额环比；近6个月入出金比；
    近3个月夜间交易占比；近6个月渠道多样性；近3个月负余额次数。
    """
    df = df.copy()
    t = df_t

    def agg(start, label):
        d = t[t["trans_date"] >= start]
        g = d.groupby("cust_id")["trans_amt"].agg(["count", "sum", "mean", "std"])
        g.columns = [f"trans_{label}_count", f"trans_{label}_sum",
                     f"trans_{label}_mean", f"trans_{label}_std"]
        return g

    for start, lab in [(W1M, "1m"), (W3M, "3m"), (W6M, "6m")]:
        df = df.merge(agg(start, lab), on="cust_id", how="left")
        df[f"trans_{lab}_count"] = df[f"trans_{lab}_count"].fillna(0).astype(int)
        for c in [f"trans_{lab}_sum", f"trans_{lab}_mean", f"trans_{lab}_std"]:
            df[c] = df[c].fillna(0.0)
    # 标准差无定义时（笔数<2）填 0，表示无波动

    # 近 3 个月金额环比：(近3月 - 前3月) / 前3月；前3月无交易时环比无意义（NaN）
    prev3 = t[(t["trans_date"] >= PREV3M) & (t["trans_date"] < W3M)]
    prev_sum = prev3.groupby("cust_id")["trans_amt"].sum().rename("_prev3")
    df = df.merge(prev_sum, on="cust_id", how="left")
    df["_prev3"] = df["_prev3"].fillna(0.0)
    df["trans_sum_mom_3m"] = np.where(
        df["_prev3"] != 0,
        (df["trans_3m_sum"] - df["_prev3"]) / np.abs(df["_prev3"]),
        np.nan,
    )
    df = df.drop(columns="_prev3")

    # 近 6 个月入金/出金比例（金额绝对值之比；无出金时填 99 作为"只进不出"标记）
    t6 = t[t["trans_date"] >= W6M]
    in_sum = t6[t6["trans_amt"] > 0].groupby("cust_id")["trans_amt"].sum().rename("_in")
    out_sum = t6[t6["trans_amt"] < 0].groupby("cust_id")["trans_amt"].sum().abs().rename("_out")
    df = df.merge(in_sum, on="cust_id", how="left").merge(out_sum, on="cust_id", how="left")
    df["_in"] = df["_in"].fillna(0.0)
    df["_out"] = df["_out"].fillna(0.0)
    df["in_out_ratio_6m"] = np.where(df["_out"] > 0, df["_in"] / df["_out"], np.where(df["_in"] > 0, 99.0, 0.0))
    df = df.drop(columns=["_in", "_out"])

    # 近 3 个月夜间交易（22:00-06:00）占比
    t3 = t[t["trans_date"] >= W3M]
    night3 = t3[(t3["trans_hour"] >= 22) | (t3["trans_hour"] < 6)]
    night_cnt = night3.groupby("cust_id").size().rename("_night3")
    df = df.merge(night_cnt, on="cust_id", how="left")
    df["_night3"] = df["_night3"].fillna(0).astype(int)
    df["night_ratio_3m"] = df["_night3"] / df["trans_3m_count"].where(df["trans_3m_count"] > 0, np.nan)
    df["night_ratio_3m"] = df["night_ratio_3m"].fillna(0.0)
    df = df.drop(columns="_night3")

    # 近 6 个月交易渠道多样性
    ch6 = t6.groupby("cust_id")["trans_channel"].nunique().rename("channel_nunique_6m")
    df = df.merge(ch6, on="cust_id", how="left")
    df["channel_nunique_6m"] = df["channel_nunique_6m"].fillna(0).astype(int)

    # 近 3 个月负余额次数（透支信号）
    neg3 = t3[t3["balance_after_trans"] < 0].groupby("cust_id").size().rename("trans_neg_balance_count_3m")
    df = df.merge(neg3, on="cust_id", how="left")
    df["trans_neg_balance_count_3m"] = df["trans_neg_balance_count_3m"].fillna(0).astype(int)
    return df


def feature_balance(df, df_bs):
    """【资产负债类特征】
    最新资产负债率、流动比率、速动比率、近两期资产负债率变化、净利润率。
    无报表客户所有财务特征为空（NaN），由 LightGBM 原生处理。
    """
    df = df.copy()
    bs = df_bs[df_bs["report_date"] <= cfg.OBS_DATE].copy()

    def latest(k=1):
        """取每客户第 k 新的一期报表（k=1 最新）。"""
        s = (
            bs.sort_values(["cust_id", "report_date"])
            .groupby("cust_id")
            .tail(k)
            .groupby("cust_id")
            .first()
        )
        return s

    last = latest(1)
    df = df.merge(
        last[["total_asset", "total_liability", "current_asset",
              "current_liability", "inventory", "revenue", "net_profit"]],
        on="cust_id",
        how="left",
        suffixes=("", "_latest"),
    )
    df["has_balance_sheet"] = df["total_asset"].notna().astype(int)
    df["debt_ratio"] = df["total_liability"] / df["total_asset"]
    df["current_ratio"] = df["current_asset"] / df["current_liability"].where(
        df["current_liability"] > 0
    )
    df["quick_ratio"] = (
        (df["current_asset"] - df["inventory"]).clip(lower=0) / df["current_liability"].where(
            df["current_liability"] > 0
        )
    )
    df["net_margin"] = df["net_profit"] / df["revenue"].where(df["revenue"] > 0)

    # 近两期资产负债率变化（至少两期报表才有意义）
    second = latest(2)
    df = df.merge(
        second[["total_asset", "total_liability"]].rename(
            columns={"total_asset": "_a2", "total_liability": "_l2"}
        ),
        on="cust_id",
        how="left",
    )
    df["debt_ratio_change"] = df["debt_ratio"] - (df["_l2"] / df["_a2"])
    df = df.drop(columns=["_a2", "_l2"])
    return df


def feature_company(df, df_c):
    """【工商类特征】
    公司经营年限、是否个体工商户、注册资本分档（缺失单独一类）、成立日期错误标记。
    """
    df = df.copy()
    c = df_c
    df = df.merge(
        c[["cust_id", "company_type", "registered_capital", "establish_date", "company_date_err"]],
        on="cust_id",
        how="left",
    )
    df["has_company"] = df["company_type"].notna().astype(int)
    df["is_sole_proprietor"] = (df["company_type"] == "个体工商户").astype(int)

    # 经营年限：无工商信息或成立日期缺失（含数据错误）-> NaN
    df["company_age_years"] = (cfg.OBS_DATE - df["establish_date"]).dt.days / 365.25

    # 注册资本分档：0 或缺失 -> 缺失档(0)；<50万(1)；<500万(2)；<5000万(3)；>=5000万(4)
    cap = df["registered_capital"]
    df["reg_capital_bucket"] = np.select(
        [cap.isna() | (cap <= 0), cap < 5e5, cap < 5e6, cap < 5e7],
        [0, 1, 2, 3],
        default=4,
    ).astype(int)
    df["company_date_err"] = df["company_date_err"].fillna(0).astype(int)
    df = df.drop(columns=["company_type", "registered_capital", "establish_date"])
    return df


def feature_relation(df, df_r):
    """【关联关系类特征】去重后的关联关系数。"""
    df = df.copy()
    cnt = df_r.groupby("cust_id").size().rename("relation_count")
    df = df.merge(cnt, on="cust_id", how="left")
    df["relation_count"] = df["relation_count"].fillna(0).astype(int)
    df["has_relation"] = (df["relation_count"] > 0).astype(int)
    return df


def feature_hist_overdue(df, df_oh):
    """【历史逾期类特征】观察点前（<=2024-12-31）的历史逾期表现。

    ⚠️ 泄露风险说明：历史逾期与目标变量（未来逾期）高度同源，真实比赛中
    通常不允许使用。生成后单独标记（cfg.HIST_OVERDUE_FEATURES），
    默认不纳入模型，由使用者自行决定。
    """
    df = df.copy()
    hist = df_oh[df_oh["overdue_date"] <= cfg.OBS_DATE]
    g = hist.groupby("cust_id")["overdue_days"].agg(["max", "count"]).rename(
        columns={"max": "hist_overdue_max_days", "count": "hist_overdue_count"}
    )
    df = df.merge(g, on="cust_id", how="left")
    df["hist_overdue_max_days"] = df["hist_overdue_max_days"].fillna(0).astype(int)
    df["hist_overdue_count"] = df["hist_overdue_count"].fillna(0).astype(int)
    df["hist_overdue_flag"] = (df["hist_overdue_count"] > 0).astype(int)
    return df


def build_target(df, df_oh):
    """目标变量：表现期（2025-01-01 ~ 2025-06-30）是否发生逾期 >= 30 天。"""
    perf = df_oh[
        (df_oh["overdue_date"] >= cfg.TARGET_START)
        & (df_oh["overdue_date"] <= cfg.TARGET_END)
    ]
    perf = perf[perf["overdue_days"] >= cfg.OVERDUE_THRESHOLD_DAYS]
    default_set = set(perf["cust_id"])
    df["is_overdue"] = df["cust_id"].isin(default_set).astype(int)
    return df


def main():
    setup_console_utf8()
    print_step("2/5", "取数、清洗、特征工程")
    ensure_dir(cfg.OUTPUT_DIR)

    tables = load_lake()
    df_cust = tables["ods_customer_info"]
    df_q = tables["ods_credit_query_detail"]
    df_t = tables["ods_transaction_log"]
    df_bs = tables["ods_balance_sheet"]
    df_c = tables["ods_company_info"]
    df_oh = tables["ods_overdue_history"]
    df_r = tables["ods_cust_relation"]

    # ================= 1. 取数 =================
    # 全部特征只使用观察点（2024-12-31）前的数据；表现期数据与特征数据严格隔离。
    print(f"观察点：{cfg.OBS_DATE.date()}；表现期：{cfg.TARGET_START.date()} ~ {cfg.TARGET_END.date()}")
    assert (df_oh[df_oh["overdue_date"] > cfg.OBS_DATE]["overdue_date"].min() >= cfg.TARGET_START), \
        "表现期数据与观察点之间出现日期空洞，检查口径"

    # ================= 2. 清洗 =================
    df = clean_customer_info(df_cust)
    df_q, white_cust = clean_credit_query(df_q, df["cust_id"])
    df_t = clean_transaction(df_t)
    df_r = clean_relation(df_r)

    # 出生日期映射：用于工商表"成立日期早于出生日期"的错误识别
    age_fill = df["age"].fillna(df["age"].median()).clip(18, 80)
    birth_map = dict(
        zip(
            df["cust_id"],
            df["open_date"] - pd.to_timedelta((age_fill * 365.25).round(), unit="D"),
        )
    )
    df_c = clean_company(df_c, birth_map)

    # ================= 3. 特征工程 =================
    df = feature_credit(df, df_q, white_cust)
    df = feature_transaction(df, df_t)
    df = feature_balance(df, df_bs)
    df = feature_company(df, df_c)
    df = feature_relation(df, df_r)
    df = feature_hist_overdue(df, df_oh)

    # ================= 4. 目标变量 =================
    df = build_target(df, df_oh)
    rate = df["is_overdue"].mean()
    print(f"\n目标逾期率：{rate:.2%}（要求 8%~12%）")
    assert cfg.TARGET_RATE_MIN <= rate <= cfg.TARGET_RATE_MAX, "逾期率超出控制区间"

    # ================= 5. 输出宽表 =================
    df["obs_date"] = cfg.OBS_DATE
    # 列顺序：标识列 + 基础类 + 征信类 + 交易类 + 资产负债类 + 工商类 + 历史逾期类 + 目标
    feature_cols = [
        c for c in df.columns
        if c not in {"cust_id", "open_date", "obs_date", "is_overdue"}
    ]
    wide = df[["cust_id", "open_date", "obs_date"] + feature_cols + ["is_overdue"]]
    wide = wide.round(6)
    wide.to_csv(cfg.WIDE_TABLE_PATH, index=False, encoding="utf-8-sig")

    print("\n" + "-" * 80)
    print(f"宽表已保存：{cfg.WIDE_TABLE_PATH}")
    print(f"样本量：{len(wide)}；特征数（不含ID/日期/目标）：{len(feature_cols)}")
    print(f"正样本（逾期）：{int(wide['is_overdue'].sum())}（{rate:.2%}）")
    print(f"负样本（未逾期）：{int((wide['is_overdue'] == 0).sum())}（{1 - rate:.2%}）")
    print("\n泄露风险特征（默认不纳入模型，见 config.USE_HIST_OVERDUE_FEATURES）：")
    print(cfg.HIST_OVERDUE_FEATURES)
    print("\n宽表前 3 行：")
    print(wide.head(3).T.to_string())


if __name__ == "__main__":
    main()
