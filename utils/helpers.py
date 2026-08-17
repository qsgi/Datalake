# -*- coding: utf-8 -*-
"""
公共工具函数：控制台编码、步骤日志、KS/PSI 指标、时间切分、绘图字体等。
这些函数被 1~5 号脚本和 main.py 共用，保证指标口径与切分逻辑完全一致。
"""
import hashlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def setup_console_utf8():
    """Windows 控制台默认可能不是 UTF-8，统一设置避免中文乱码。"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def print_step(no, title):
    """打印带序号的大步骤分隔线，用于流水线进度日志。"""
    print("\n" + "=" * 80)
    print(f"【{no}】{title}")
    print("=" * 80)


def ensure_dir(path):
    """确保目录存在，返回该路径。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def ks_statistic(y_true, y_prob):
    """
    KS 统计量 = max(TPR - FPR)。
    含义：把样本按预测概率排序后，正负样本累计分布的最大间距，
    衡量模型把好坏客户分开的能力（一般 0.3 以上认为可用）。
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def psi(expected, actual, n_bins=10):
    """
    PSI（群体稳定性指标）：衡量同一特征在两个样本/时点间的分布漂移。
    公式：PSI = Σ (实际占比 - 期望占比) * ln(实际占比 / 期望占比)
    经验阈值：<0.1 稳定；0.1~0.25 中等漂移；>0.25 显著漂移（需关注）。
    实现说明：
      - 以 expected 的分位数作为分箱边界，两个样本用同一套边界才可比较；
      - NaN 单独成箱，避免 LightGBM 原生缺失值导致分箱错位；
      - 期望占比为 0 的箱子用极小值代替，防止除零。
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    valid = expected[~np.isnan(expected)]
    if len(valid) < 50:
        return np.nan  # 样本太少或几乎全缺失，PSI 无意义

    edges = np.unique(np.nanpercentile(valid, np.linspace(0, 100, n_bins + 1)))
    if len(edges) < 2:
        return np.nan  # 常数列无法分箱

    def bucket(x):
        """分箱：NaN 归入最后一箱（索引 len(edges)）。"""
        if np.isnan(x):
            return len(edges)
        b = int(np.searchsorted(edges, x, side="right") - 1)
        # 小于最小分位点的值会得到 -1，需截断到 0（最左箱）
        return min(max(b, 0), len(edges) - 1)

    e_bin = np.array([bucket(x) for x in expected])
    a_bin = np.array([bucket(x) for x in actual])
    n_buckets = len(edges) + 1
    e_pct = np.bincount(e_bin, minlength=n_buckets) / max(len(expected), 1)
    a_pct = np.bincount(a_bin, minlength=n_buckets) / max(len(actual), 1)
    # PSI 标准做法：某箱在任一分布中占比为 0 时，该箱贡献记为 0（跳过），
    # 否则会出现 0*log(0) 之类的不定式（产生 inf/nan）。
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log(a_pct / np.where(e_pct == 0, np.nan, e_pct))
        contribution = np.where((a_pct == 0) | (e_pct == 0), 0.0, (a_pct - e_pct) * log_ratio)
    psi_value = float(np.nansum(contribution))
    return psi_value


def _id_hash(cust_id):
    """用客户ID的 MD5 哈希前 8 位模拟时间先后（确定性、可复现）。"""
    return int(hashlib.md5(str(cust_id).encode("utf-8")).hexdigest()[:8], 16)


def temporal_split(df, time_col="open_date", id_col="cust_id", ratios=(0.70, 0.15, 0.15)):
    """
    按时间顺序切分：训练集 70%（时间最早）-> A榜 15% -> B榜 15%（时间最晚）。

    为什么按时间切分而不是随机切分？
      真实竞赛（初赛A榜/B榜）模拟的是"用历史数据预测未来"，随机切分会高估模型
      在时间外推场景下的表现，所以必须按时间排序切分。

    排序键设计：
      - 主键：open_date（开户日期，客户进入观察视野的先后）；
      - 次级键：客户ID哈希。同一天开户的客户用哈希稳定排序，
        保证"同一天内"的先后也可复现；若无时间列则完全退化为ID哈希模拟。
    """
    df = df.copy()
    if time_col in df.columns:
        df["_sk1"] = df[time_col].astype("int64")  # datetime -> 纳秒整数
        df["_sk2"] = df[id_col].map(_id_hash)
        desc = f"按 {time_col} 升序（时间早的客户在前）"
    else:
        df["_sk1"] = df[id_col].map(_id_hash)
        df["_sk2"] = 0
        desc = "无时间列，按客户ID哈希模拟时间先后"

    df = df.sort_values(["_sk1", "_sk2"], kind="mergesort").reset_index(drop=True)
    df = df.drop(columns=["_sk1", "_sk2"])

    n = len(df)
    n1 = int(n * ratios[0])
    n2 = int(n * ratios[1])
    train, a, b = df.iloc[:n1], df.iloc[n1 : n1 + n2], df.iloc[n1 + n2 :]
    return train, a, b, desc


def setup_chinese_font():
    """设置 matplotlib 中文字体，避免图表中文显示为方框。"""
    import matplotlib

    matplotlib.use("Agg")  # 无界面后端：只保存图片不弹窗
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
