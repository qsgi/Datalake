# -*- coding: utf-8 -*-
"""
第一步：构建数据湖原始表（1_build_datalake.py）
=================================================
模拟银行数据湖中的 7 张 ODS（Operational Data Store，操作型数据存储）原始表，
并刻意注入真实生产数据常见的质量问题：

  1. ods_customer_info      客户基本信息（年龄缺失/异常、学历乱码）
  2. ods_credit_query_detail 征信查询明细（白户、未来日期错误）
  3. ods_transaction_log    交易流水（极端大额、余额负值）
  4. ods_balance_sheet      资产负债表（多期/单期、财务离群值）
  5. ods_company_info       工商信息（注册资本缺失、成立日期早于出生日期）
  6. ods_overdue_history    逾期表现记录（历史逾期 + 表现期逾期，泄露防范重点）
  7. ods_cust_relation      客户关联关系（循环关联）

业务背景：为了模拟"未来逾期客户在征信、交易、财务上明显不同"，
先生成一个隐藏的"潜在风险分" latent（不进任何表），用它驱动各张表的生成，
使特征与目标天然相关，模型才能学到有区分度的规律。

运行：python 1_build_datalake.py
输出：output/datalake/*.csv（7 张表，utf-8-sig 编码）
"""

import numpy as np
import pandas as pd

import config as cfg
from utils.helpers import ensure_dir, print_step, setup_console_utf8


def _show(name, df, date_col=None):
    """打印一张表的概况：形状、前 5 行、缺失值、日期范围。"""
    print(f"\n===== 表：{name} =====")
    print(f"形状（行数, 列数）：{df.shape}")
    print(df.head(5).to_string())
    print("\n缺失值统计：")
    print(df.isna().sum().to_string())
    if date_col is not None:
        print(f"{date_col} 范围：{df[date_col].min()} ~ {df[date_col].max()}")


def build_all():
    """生成 7 张原始表，返回 dict：{表名: DataFrame}。"""
    np.random.seed(cfg.RANDOM_SEED)
    n = cfg.N_CUSTOMERS

    # ================= 公共基础：客户ID + 潜在风险分 =================
    cust_ids = np.array([f"C{10000 + i}" for i in range(n)])
    latent = np.random.normal(0, 1, n)          # 潜在风险分（标准正态）
    high_risk = latent > 0.5                    # 高风险客户（约 31%）

    # ================= 1. 客户基本信息表 =================
    # 年龄：先按正态生成正常值，再注入 2% 缺失与 3% 异常（<18 或 >80）
    age = np.random.normal(38, 9, n).round(0)
    n_anom = int(n * cfg.AGE_ANOMALY_RATE)
    n_miss = int(n * cfg.AGE_MISSING_RATE)
    idx_anom = np.random.choice(n, n_anom, replace=False)
    idx_miss = np.random.choice(n, n_miss, replace=False)
    age[idx_anom] = np.where(
        np.random.random(n_anom) < 0.5,
        np.random.randint(10, 18, n_anom),     # 异常：年龄过小
        np.random.randint(81, 96, n_anom),     # 异常：年龄过大
    )
    age[idx_miss] = np.nan

    gender = np.random.choice(["男", "女"], n, p=[0.5, 0.5])

    # 学历：正常分布 + 1% 乱码（如 "x#@!"，模拟编码/录入错误）
    # 注意：np.random.choice 生成的数组字符串宽度固定为最大字符数（此处为2），
    # 直接赋更长的乱码串会被截断，因此先转成 object 数组。
    edu_base = np.random.choice(
        ["小学", "初中", "高中", "大专", "本科", "硕士", "博士"],
        n,
        p=[0.08, 0.18, 0.25, 0.25, 0.18, 0.05, 0.01],
    ).astype(object)
    idx_edu = np.random.choice(n, int(n * cfg.EDU_GARBLED_RATE), replace=False)
    edu_base[idx_edu] = "x#@!"

    marriage = np.random.choice(
        ["未婚", "已婚", "离异", "丧偶"], n, p=[0.28, 0.60, 0.09, 0.03]
    )
    hukou_type = np.random.choice(
        ["本地城镇", "本地农村", "外地城镇", "外地农村"],
        n,
        p=[0.35, 0.20, 0.28, 0.17],
    )
    # 开户日期：2022-01-01 ~ 2024-09-30。
    # 业务原因：观察点为 2024-12-31，需保证每位客户至少有 3 个月行为数据；
    # 全部在观察点前开户，切分时按开户先后天然形成时间序列。
    open_days = np.random.randint(
        0, (pd.Timestamp("2024-09-30") - cfg.START_DATE).days + 1, n
    )
    open_date = pd.Series(cfg.START_DATE + pd.to_timedelta(open_days, unit="D"))

    cust_source = np.random.choice(
        ["网点自然增长", "线上APP", "客户转介", "广告投放", "合作渠道"],
        n,
        p=[0.30, 0.25, 0.20, 0.15, 0.10],
    )

    ods_customer_info = pd.DataFrame(
        {
            "cust_id": cust_ids,
            "age": age,
            "gender": gender,
            "education": edu_base,
            "marriage": marriage,
            "hukou_type": hukou_type,
            "open_date": open_date,
            "cust_source": cust_source,
        }
    )

    # 出生日期（仅内部使用）：用于构造工商表"成立日期早于出生日期"的错误
    # 年龄含缺失/异常，先用中位数近似，保证内部逻辑稳定。
    age_filled = np.where(np.isnan(age), np.nanmedian(age), age)
    age_filled = np.clip(age_filled, 18, 80)
    birth_date = pd.Series(open_date - pd.to_timedelta((age_filled * 365.25).round(), unit="D"))

    # ================= 2. 征信查询记录表 =================
    # 约 30% 客户为"白户"（无任何征信记录）——这类客户缺乏征信信号，
    # 后续特征工程用 -1 单独标记，不能简单当作"查询 0 次"。
    is_white = np.random.random(n) < cfg.CREDIT_WHITE_RATE
    months_active = ((cfg.END_DATE - open_date).dt.days / 30.44).clip(1, 40)
    # 目标总记录数 5~8 万：低风险月均约0.28次、高风险约0.68次查询记录
    # 业务规律：高风险客户征信查询频率明显更高（低风险约0.22次/月，高风险约0.82次/月）
    # 业务规律：高风险客户征信查询频率显著更高（低风险约0.20次/月，高风险约1.00次/月）
    q_rate = 0.20 + np.where(high_risk, 0.80, 0.0) + np.random.uniform(-0.06, 0.06, n)
    n_query_records = np.random.poisson(months_active * q_rate).clip(0, 80)
    n_query_records[is_white] = 0                      # 白户无记录
    total_q = int(n_query_records.sum())

    q_cust = np.repeat(cust_ids, n_query_records)
    q_open = np.repeat(open_date.values, n_query_records)
    q_risk = np.repeat(high_risk, n_query_records)

    # 查询日期：开户日 ~ 2024-12-31；再注入 1.5% 未来日期（数据错误，2025 年）
    q_days = (cfg.END_DATE - pd.to_datetime(q_open)).days + 1
    q_date = (
        pd.to_datetime(q_open) + pd.to_timedelta(np.random.randint(0, q_days, total_q), unit="D")
    ).to_numpy()
    is_future = np.random.random(total_q) < cfg.QUERY_FUTURE_DATE_RATE
    q_date[is_future] = q_date[is_future] + pd.to_timedelta(
        np.random.randint(1, 90, int(is_future.sum())), unit="D"
    )

    # 查询机构类型：高风险客户更倾向小贷/消金（高成本融资渠道）
    # 高风险客户更依赖小贷/消金等非银渠道（高成本、风险信号更强）
    # 高风险客户更依赖小贷/消金等非银渠道（高成本、风险信号更强）
    org_bank_p = np.where(q_risk, 0.18, 0.60)
    org_type = np.where(
        np.random.random(total_q) < org_bank_p, "银行",
        np.where(np.random.random(total_q) < 0.6, "小贷", "消金"),
    )
    query_reason = np.random.choice(
        ["贷款审批", "贷后管理", "信用卡审批", "担保资格审查", "本人查询"],
        size=total_q,
        p=[0.45, 0.20, 0.18, 0.10, 0.07],
    )
    # 单条记录可能含多次查询（查询次数），特征工程按 sum(query_cnt) 统计
    query_cnt = (1 + np.random.poisson(np.where(q_risk, 1.0, 0.6), total_q)).clip(1, 4)

    ods_credit_query_detail = pd.DataFrame(
        {
            "cust_id": q_cust,
            "query_date": q_date,
            "query_org_type": org_type,
            "query_reason": query_reason,
            "query_cnt": query_cnt,
        }
    )

    # ================= 3. 交易流水表 =================
    t_rate = 0.80 + np.random.uniform(-0.20, 0.35, n) + np.where(high_risk, 0.70, 0.0)
    n_trans = np.random.poisson(months_active * t_rate).clip(5, 300)
    total_t = int(n_trans.sum())

    t_cust = np.repeat(cust_ids, n_trans)
    t_open = np.repeat(open_date.values, n_trans)
    t_risk = np.repeat(high_risk, n_trans)
    t_days = (cfg.END_DATE - pd.to_datetime(t_open)).days + 1
    trans_date = pd.to_datetime(t_open) + pd.to_timedelta(
        np.random.randint(0, t_days, total_t), unit="D"
    )

    # 交易时间：注入昼夜差异——高风险客户夜间交易（22:00-06:00）占比更高
    night_p = np.where(t_risk, 0.50, 0.08)
    is_night = np.random.random(total_t) < night_p
    hour = np.where(is_night, np.random.choice([22, 23, 0, 1, 2, 3, 4, 5], size=total_t),
                    np.random.randint(8, 22, total_t))
    hour_s = pd.Series(hour).astype(str).str.zfill(2)
    min_s = pd.Series(np.random.randint(0, 60, total_t)).astype(str).str.zfill(2)
    sec_s = pd.Series(np.random.randint(0, 60, total_t)).astype(str).str.zfill(2)
    trans_time = hour_s + ":" + min_s + ":" + sec_s

    # 交易金额：35% 入账、65% 出账；高风险客户金额波动更大
    # 高风险客户支出更频繁（入账比例更低），现金流更紧张
    in_p = np.where(t_risk, 0.30, 0.40)
    is_in = np.random.random(total_t) < in_p
    base_mu = np.where(is_in, 8.6, 6.2)
    base_sigma = np.where(is_in, 0.5, 1.0)
    irregular = np.where(t_risk, 1.2, 0.15)
    amt_abs = np.random.lognormal(
        base_mu + np.random.normal(0, irregular, total_t), base_sigma, total_t
    )
    # 约 1% 客户为"疑似企业主"：出现极端大额交易（10 万~500 万）
    is_biz = np.repeat(np.random.random(n) < 0.01, n_trans)
    big_trans = np.random.random(total_t) < 0.10
    amt_abs = np.where(is_biz & big_trans, amt_abs * np.random.uniform(20, 200, total_t), amt_abs)
    trans_amt = np.where(is_in, amt_abs, -amt_abs).round(2)

    # 交易类型与渠道：入账多为转账/理财，出账多为消费/取现
    trans_type = np.where(
        is_in,
        np.random.choice(["转账", "理财"], total_t, p=[0.7, 0.3]),
        np.random.choice(["消费", "转账", "取现"], total_t, p=[0.5, 0.3, 0.2]),
    )
    trans_channel = np.random.choice(
        ["网银", "POS", "ATM", "柜台"], total_t, p=[0.40, 0.25, 0.20, 0.15]
    )

    # 交易后余额：期初余额 + 累计交易金额；高风险客户注入少量负余额（透支）
    start_balance = np.random.lognormal(9.5, 0.6, n).round(2)
    tmp = pd.DataFrame({"cust_id": t_cust, "trans_amt": trans_amt})
    tmp["_cum"] = tmp.groupby("cust_id")["trans_amt"].cumsum()
    bal_map = pd.Series(start_balance, index=cust_ids)
    balance_after_trans = (bal_map.reindex(t_cust).to_numpy() + tmp["_cum"].to_numpy())
    neg_flag = t_risk & (np.random.random(total_t) < 0.03)
    balance_after_trans = np.where(
        neg_flag, balance_after_trans - np.random.randint(1000, 10000, total_t),
        balance_after_trans,
    )
    balance_after_trans = np.clip(balance_after_trans, -50000, 5_000_000).round(2)

    ods_transaction_log = pd.DataFrame(
        {
            "cust_id": t_cust,
            "trans_date": trans_date,
            "trans_time": trans_time,
            "trans_amt": trans_amt,
            "trans_type": trans_type,
            "trans_channel": trans_channel,
            "balance_after_trans": balance_after_trans,
        }
    )

    # ================= 4. 资产负债表（模拟企业/经营财务数据） =================
    has_bs = np.random.random(n) < cfg.BALANCE_SHEET_COVERAGE
    n_reports = 1 + np.random.choice([0, 1, 2], n, p=[0.50, 0.35, 0.15])
    base_asset = np.random.lognormal(12.8, 0.75, n)
    target_ratio = np.where(
        high_risk, np.random.beta(3, 2, n), np.random.beta(2, 6, n)
    )
    zero_debt = np.random.random(n) < np.where(high_risk, 0.05, 0.15)
    target_ratio[zero_debt] = 0.0
    # 2% 客户财务数据极端（疑似大型企业）
    is_huge = np.random.random(n) < 0.02

    bs_records = []
    for i in range(n):
        if not has_bs[i]:
            continue
        first = min(
            open_date[i] + pd.Timedelta(days=int(np.random.randint(30, 121))), cfg.OBS_DATE
        )
        for k in range(n_reports[i]):
            rpt = first + pd.Timedelta(days=int(k * np.random.randint(150, 210)))
            if rpt > cfg.OBS_DATE:
                break
            asset = base_asset[i] * (1.04**k) * np.random.uniform(0.85, 1.15)
            if is_huge[i]:
                asset *= np.random.uniform(10, 100)   # 极端离群值
            ratio = np.clip(target_ratio[i] + np.random.normal(0, 0.06), 0.0, 1.3)
            liability = asset * ratio
            current_asset = asset * np.random.uniform(0.3, 0.8)
            current_liability = liability * np.random.uniform(0.4, 1.0)
            inventory = current_asset * np.random.uniform(0.1, 0.5)
            revenue = asset * np.random.uniform(0.3, 1.5)
            margin = np.random.normal(0.08, 0.08) + np.where(high_risk[i], -0.06, 0.0)
            net_profit = revenue * margin
            cash_flow = net_profit + np.random.normal(0, revenue * 0.05)
            bs_records.append(
                (
                    cust_ids[i], rpt,
                    round(asset, 2), round(liability, 2),
                    round(current_asset, 2), round(current_liability, 2),
                    round(inventory, 2),
                    round(revenue, 2), round(net_profit, 2), round(cash_flow, 2),
                )
            )

    ods_balance_sheet = pd.DataFrame(
        bs_records,
        columns=[
            "cust_id", "report_date", "total_asset", "total_liability",
            "current_asset", "current_liability", "inventory",
            "revenue", "net_profit", "cash_flow_operating",
        ],
    )

    # ================= 5. 工商信息表 =================
    has_company = np.random.random(n) < cfg.COMPANY_COVERAGE
    company_type = np.random.choice(
        ["个体工商户", "有限责任公司", "股份有限公司", "合伙企业"],
        n,
        p=[0.45, 0.40, 0.08, 0.07],
    )
    reg_cap = np.random.lognormal(
        np.where(company_type == "个体工商户", 12.5, 14.0),
        np.where(company_type == "个体工商户", 1.2, 1.5),
    )
    # 约 15% 个体工商户注册资本为 0 或空（常见数据问题）
    is_indiv = company_type == "个体工商户"
    cap_missing = is_indiv & (np.random.random(n) < 0.15)
    reg_cap[cap_missing] = np.nan
    reg_cap[is_indiv & np.isnan(reg_cap)] = 0.0

    # 成立日期：客户成年后若干年；1.5% 注入"早于出生日期"的错误
    est_delay = np.random.randint(0, 35 * 365, n)
    establish_date = pd.Series(birth_date + pd.to_timedelta(est_delay, unit="D"))
    err_est = np.random.random(n) < 0.015
    establish_date[err_est] = birth_date[err_est] - pd.to_timedelta(
        np.random.randint(1, 20 * 365, int(err_est.sum())), unit="D"
    )
    establish_date = pd.Series(
        np.minimum(establish_date.to_numpy(), np.datetime64(cfg.OBS_DATE))
    )
    # 统计"成立日期早于出生日期"的错误数量（在过滤工商表之前计算）
    est_err_count = int((establish_date < birth_date).sum())

    industry_code = np.random.choice(
        ["制造业", "批发零售", "建筑业", "服务业", "农林牧渔", "信息技术"],
        n,
        p=[0.20, 0.25, 0.15, 0.25, 0.08, 0.07],
    )
    annual_check = np.random.choice(
        ["正常", "异常", "未年报"], n, p=[0.85, 0.10, 0.05]
    )
    ods_company_info = pd.DataFrame(
        {
            "cust_id": cust_ids,
            "company_type": company_type,
            "registered_capital": reg_cap.round(2),
            "establish_date": establish_date,
            "industry_code": industry_code,
            "annual_check_status": annual_check,
        }
    )
    ods_company_info = ods_company_info[has_company]

    # ================= 6. 逾期表现记录表 =================
    # 该表同时包含：
    #   - 观察点之前的历史逾期（2022-2024）：只允许构造"历史逾期特征"，
    #     且此类特征有泄露风险，默认不进模型；
    #   - 表现期逾期（2025-01-01 ~ 2025-06-30）：只允许构造目标变量，
    #     绝不能作为特征（泄露防范重点）。
    # 目标概率 = sigmoid(1.15 * latent + intercept)，校准到平均约 10%。
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    target_prob = sigmoid(1.45 * latent - 2.7)
    # 校准截距，使平均逾期率落在 8%~12%
    intercept = 2.7
    for _ in range(30):
        cur = sigmoid(1.45 * latent - intercept).mean()
        intercept += 0.02 if cur > 0.10 else -0.02
    target_prob = sigmoid(1.45 * latent - intercept)
    is_default = np.random.random(n) < target_prob

    hist_prob = sigmoid(1.0 * latent - 1.6)   # 约 17% 客户有历史逾期记录
    hist_flag = np.random.random(n) < hist_prob

    od_records = []
    # 历史逾期（观察点前）
    hist_n = int(hist_flag.sum())
    hist_ev = np.random.poisson(1.2, hist_n).clip(1, 3)   # 每客户历史逾期事件数
    h_cust = np.repeat(cust_ids[hist_flag], hist_ev)
    h_open = np.repeat(pd.Series(open_date.values)[hist_flag].to_numpy(), hist_ev)
    h_days = (cfg.OBS_DATE - pd.to_datetime(h_open)).days.to_numpy().clip(1, 1000)
    h_date = pd.to_datetime(h_open) + pd.to_timedelta(
        np.random.randint(0, h_days + 1, len(h_cust)), unit="D"
    )
    h_days_over = np.random.choice([1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90],
                                   len(h_cust),
                                   p=[0.2, 0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01])
    h_amt = np.random.lognormal(8.5, 1.0, len(h_cust)).round(2)
    od_records.extend(zip(h_cust, h_date, h_days_over, h_amt))

    # 表现期逾期（目标窗口）
    d_idx = np.arange(n)[is_default]
    d_n = len(d_idx)
    d_cust = np.repeat(cust_ids[d_idx], np.random.poisson(1.5, d_n).clip(1, 3))
    d_events = len(d_cust)
    d_date = cfg.TARGET_START + pd.to_timedelta(
        np.random.randint(0, (cfg.TARGET_END - cfg.TARGET_START).days + 1, d_events),
        unit="D",
    )
    # 默认客户至少有一条 >=30 天的逾期（目标口径）
    d_days = np.random.choice([30, 35, 45, 60, 75, 90], d_events,
                              p=[0.3, 0.2, 0.2, 0.15, 0.10, 0.05])
    d_amt = np.random.lognormal(9.0, 1.0, d_events).round(2)
    od_records.extend(zip(d_cust, d_date, d_days, d_amt))

    # 未默认客户：约 15% 有轻微逾期（<30 天，不触发目标口径）
    mild_idx = np.arange(n)[~is_default]
    mild = mild_idx[np.random.random(len(mild_idx)) < 0.15]
    m_n = len(mild)
    m_cust = np.repeat(cust_ids[mild], np.random.poisson(1.0, m_n).clip(1, 2))
    m_date = cfg.TARGET_START + pd.to_timedelta(
        np.random.randint(0, (cfg.TARGET_END - cfg.TARGET_START).days + 1, len(m_cust)),
        unit="D",
    )
    m_days = np.random.choice([1, 2, 5, 10, 15, 25], len(m_cust),
                              p=[0.3, 0.25, 0.2, 0.15, 0.07, 0.03])
    m_amt = np.random.lognormal(7.5, 1.0, len(m_cust)).round(2)
    od_records.extend(zip(m_cust, m_date, m_days, m_amt))

    ods_overdue_history = pd.DataFrame(
        od_records, columns=["cust_id", "overdue_date", "overdue_days", "overdue_amt"]
    )

    # ================= 7. 客户关联关系表 =================
    has_rel = np.random.random(n) < cfg.RELATION_COVERAGE
    rel_idx = np.arange(n)[has_rel]
    rel_n = len(rel_idx)
    n_rel = (1 + np.random.poisson(1.0, rel_n)).clip(1, 4)
    r_cust = np.repeat(cust_ids[rel_idx], n_rel)
    # 关联对象：随机其他客户（避免自关联）
    r_total = len(r_cust)
    # 随机选取关联对象：rand 限定在 [0, n-2]，保证 (i+1+rand) % n != i，避免自关联
    r_other = np.array([
        cust_ids[(i + 1 + np.random.randint(0, n - 1)) % n] for i in np.random.randint(0, n, r_total)
    ])
    r_type = np.random.choice(
        ["担保", "共同借款", "配偶", "股东", "亲属"],
        r_total,
        p=[0.30, 0.25, 0.20, 0.15, 0.10],
    )
    ods_cust_relation = pd.DataFrame(
        {"cust_id": r_cust, "related_cust_id": r_other, "relation_type": r_type}
    )
    # 注入循环关联：约 20% 的关系补一条反向记录（A-B 与 B-A 同时存在）
    circular = np.random.random(len(ods_cust_relation)) < cfg.RELATION_CIRCULAR_RATE
    reverse = ods_cust_relation[circular].rename(
        columns={"cust_id": "related_cust_id", "related_cust_id": "cust_id"}
    )
    ods_cust_relation = pd.concat([ods_cust_relation, reverse], ignore_index=True)

    return {
        "ods_customer_info": ods_customer_info,
        "ods_credit_query_detail": ods_credit_query_detail,
        "ods_transaction_log": ods_transaction_log,
        "ods_balance_sheet": ods_balance_sheet,
        "ods_company_info": ods_company_info,
        "ods_overdue_history": ods_overdue_history,
        "ods_cust_relation": ods_cust_relation,
    }


def main():
    setup_console_utf8()
    print_step("1/5", "构建数据湖原始表（7 张 ODS 表）")
    ensure_dir(cfg.DATALAKE_DIR)

    tables = build_all()

    # 数据质量问题汇总（供后续清洗步骤对照）
    print("\n" + "-" * 80)
    print("数据质量问题注入情况（用于验证清洗逻辑）：")
    ci = tables["ods_customer_info"]
    cq = tables["ods_credit_query_detail"]
    tl = tables["ods_transaction_log"]
    ci_info = tables["ods_company_info"]
    oh = tables["ods_overdue_history"]
    cr = tables["ods_cust_relation"]
    print(f"  年龄缺失：{int(ci['age'].isna().sum())}；年龄异常(<18或>80)：{int(((ci['age'] < 18) | (ci['age'] > 80)).sum())}")
    print(f"  学历乱码：{int((ci['education'] == 'x#@!').sum())}")
    print(f"  征信白户客户数：{int(ci['cust_id'].nunique() - cq['cust_id'].nunique())}")
    print(f"  征信查询未来日期条数：{int((cq['query_date'] > cfg.END_DATE).sum())}")
    print(f"  交易余额负值条数：{int((tl['balance_after_trans'] < 0).sum())}")
    print(f"  工商注册资本缺失/为0：{int(ci_info['registered_capital'].isna().sum()) + int((ci_info['registered_capital'] == 0).sum())}")
    # 用与构建逻辑一致的近似方式重算出生日期，再统计"成立日期早于出生日期"
    age_fill = ci["age"].fillna(ci["age"].median()).clip(18, 80)
    birth_approx = ci["open_date"] - pd.to_timedelta((age_fill * 365.25).round(), unit="D")
    birth_map = dict(zip(ci["cust_id"], birth_approx))
    est_err_count = int((ci_info["establish_date"] < ci_info["cust_id"].map(birth_map)).sum())
    print(f"  工商成立日期早于出生日期：{est_err_count}")
    print(f"  表现期(2025H1)逾期事件数：{int(((oh['overdue_date'] >= cfg.TARGET_START) & (oh['overdue_date'] <= cfg.TARGET_END)).sum())}")
    print(f"  循环关联补录条数：{len(cr) - r_forward_count(cr)}")

    # 保存 7 张表
    date_cols = {
        "ods_customer_info": "open_date",
        "ods_credit_query_detail": "query_date",
        "ods_transaction_log": "trans_date",
        "ods_balance_sheet": "report_date",
        "ods_company_info": "establish_date",
        "ods_overdue_history": "overdue_date",
        "ods_cust_relation": None,
    }
    for name, table in tables.items():
        table.to_csv(cfg.DATALAKE_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
        _show(name, table, date_col=date_cols[name])

    print("\n" + "-" * 80)
    print("7 张原始表已保存至：", cfg.DATALAKE_DIR)
    print(pd.Series({k: len(v) for k, v in tables.items()}).to_string())


def r_forward_count(cr):
    """统计非循环（单向）关系的行数：配对去重后保留的行数。"""
    key = pd.concat(
        [
            pd.concat([cr["cust_id"], cr["related_cust_id"]], axis=1).apply(
                lambda r: tuple(sorted(r)), axis=1
            ),
            cr["relation_type"],
        ],
        axis=1,
    )
    return key.drop_duplicates().shape[0]


if __name__ == "__main__":
    main()
