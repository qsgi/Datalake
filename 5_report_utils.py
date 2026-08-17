# -*- coding: utf-8 -*-
"""
第五步：建模报告辅助工具（5_report_utils.py）
==============================================
为撰写建模报告提供量化素材：
  1. 全量特征的分档统计（单变量分析：各分箱的逾期率）；
  2. 模型重要特征的业务解读（逾期率随特征值的变化）；
  3. 分位数 K-S 表（不同分数段的逾期率 / 累计捕获率 / 累计坏账占比），
     用于设定准入 cutoff；
  4. 模型分与逾期率关系图（校准曲线）；
  5. 建模报告文本框架提示（供人工填写）。

运行：python 5_report_utils.py
输出：output/report/univariate_analysis.csv、decile_table.csv、
      business_interpretation.md、report_framework.md、
      output/charts/calibration_curve.png
"""

import numpy as np
import pandas as pd

import config as cfg
from utils.helpers import ensure_dir, print_step, setup_chinese_font, setup_console_utf8

# 不参与单变量统计的标识/日期列
META_COLS = {"cust_id", "open_date", "obs_date", "is_overdue", "split"}


def univariate_analysis(wide):
    """
    全量特征分档统计：对每个特征分箱（数值用分位数箱、离散用取值箱），
    输出各箱的样本量与逾期率，供"单变量分析"章节使用。
    """
    print("\n--- 单变量分析（全量特征分档） ---")
    features = [c for c in wide.columns if c not in META_COLS]
    rows = []
    for f in features:
        s = wide[[f, "is_overdue"]].copy()
        nunique = s[f].nunique(dropna=True)
        if nunique <= 10:
            # 离散特征（含计数类）：按取值分组
            s["bin"] = s[f].astype("object")
        else:
            # 连续特征：分位数分箱（重复分位自动去重），NaN 单独成箱
            try:
                s["bin"] = pd.qcut(s[f], q=10, duplicates="drop")
            except ValueError:
                s["bin"] = s[f].astype("object")
            s["bin"] = s["bin"].astype(str).fillna("缺失")
        g = (
            s.groupby("bin", dropna=False)
            .agg(n=("is_overdue", "size"), n_bad=("is_overdue", "sum"))
            .reset_index()
        )
        g["feature"] = f
        g["bad_rate"] = g["n_bad"] / g["n"]
        rows.append(g[["feature", "bin", "n", "n_bad", "bad_rate"]])

    uni = pd.concat(rows, ignore_index=True)
    ensure_dir(cfg.REPORT_DIR)
    uni.to_csv(cfg.UNIVARIATE_CSV, index=False, encoding="utf-8-sig")
    print(f"单变量分析已保存：{cfg.UNIVARIATE_CSV}（共 {uni['feature'].nunique()} 个特征）")
    # 打印 3 个示例特征的分档结果
    for f in uni["feature"].unique()[:3]:
        print(f"\n示例特征：{f}")
        print(uni[uni["feature"] == f].to_string(index=False))
    return uni


def business_interpretation(uni, imp):
    """对 Top N 重要特征生成业务解读：逾期率随特征档位的变化。"""
    print("\n--- 重要特征业务解读 ---")
    lines = ["# 重要特征业务解读（建模报告素材）\n"]
    top_feats = imp["feature"].head(5).tolist()
    for f in top_feats:
        sub = uni[uni["feature"] == f].sort_values("bin", key=lambda s: s.astype(str))
        if sub.empty:
            continue
        sub = sub[sub["bin"].astype(str) != "缺失"]
        if sub.empty:
            continue
        low, high = sub.iloc[0], sub.iloc[-1]
        # 判断方向：高档位 vs 低档位逾期率
        direction = "正相关" if high["bad_rate"] > low["bad_rate"] else "负相关"
        line = (
            f"- **{f}**：最低档逾期率 {low['bad_rate']:.2%}，最高档逾期率 "
            f"{high['bad_rate']:.2%}，与逾期风险{direction}。"
            "业务含义请结合特征定义补充（见下方框架）。"
        )
        print(line)
        lines.append(line)
    out_path = cfg.REPORT_DIR / "business_interpretation.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"业务解读已保存：{out_path}")


def decile_table(preds_b):
    """
    K-S 表：将 B 榜按预测概率降序等分为 10 档，
    输出各档逾期率、累计捕获率、累计坏账占比，用于确定准入 cutoff。
    """
    print("\n--- 分位数 K-S 表（B 榜） ---")
    d = preds_b.sort_values("prob", ascending=False).reset_index(drop=True)
    d["decile"] = np.ceil((np.arange(len(d)) + 1) / len(d) * 10).astype(int)
    total_bad = d["is_overdue"].sum()
    g = (
        d.groupby("decile")
        .agg(n=("is_overdue", "size"), n_bad=("is_overdue", "sum"))
        .reset_index()
    )
    g["bad_rate"] = g["n_bad"] / g["n"]
    g["cum_n_pct"] = g["n"].cumsum() / g["n"].sum()
    g["cum_bad"] = g["n_bad"].cumsum()
    g["cum_bad_capture"] = g["cum_bad"] / total_bad      # 累计坏账捕获率
    g["cum_bad_share"] = g["cum_bad"] / g["n"].cumsum()  # 累计坏账占比
    g["score_range"] = [
        f"{d[d['decile'] == k]['prob'].max():.3f}~{d[d['decile'] == k]['prob'].min():.3f}"
        for k in g["decile"]
    ]
    g = g[["decile", "score_range", "n", "n_bad", "bad_rate", "cum_n_pct", "cum_bad_capture", "cum_bad_share"]]
    ensure_dir(cfg.REPORT_DIR)
    g.to_csv(cfg.DECILE_CSV, index=False, encoding="utf-8-sig")
    print(g.to_string(index=False))
    print(f"K-S 表已保存：{cfg.DECILE_CSV}")

    # cutoff 建议：累计捕获率首次超过 80% 的档位
    over80 = g[g["cum_bad_capture"] >= 0.8]
    if not over80.empty:
        cut = over80.iloc[0]
        print(
            f"\n参考准入策略：若以累计捕获 80% 坏账为目标，"
            f"可准入累计前 {cut['cum_n_pct']:.0%} 的客户"
            f"（即第 {cut['decile']} 档以内，分数区间 {cut['score_range']}）"
        )
    return g


def calibration_curve(preds_b):
    """校准曲线：预测概率分箱后，比较平均预测值与实际逾期率。"""
    print("\n--- 校准曲线 ---")
    d = preds_b.copy()
    d["prob_bin"] = np.clip(np.floor(d["prob"] * 10) / 10, 0, 0.9)
    cal = (
        d.groupby("prob_bin")
        .agg(mean_pred=("prob", "mean"), actual_rate=("is_overdue", "mean"),
             n=("is_overdue", "size"))
        .reset_index()
    )
    setup_chinese_font()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(cal["mean_pred"], cal["actual_rate"], "o-", label="实际逾期率")
    ax.plot([0, 1], [0, 1], "k--", label="完美校准")
    ax.set_xlabel("模型预测概率（分箱均值）")
    ax.set_ylabel("实际逾期率")
    ax.set_title("校准曲线（B 榜）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    ensure_dir(cfg.CHARTS_DIR)
    fig.savefig(cfg.CALIBRATION_PLOT, dpi=150)
    plt.close(fig)
    print(f"校准曲线已保存：{cfg.CALIBRATION_PLOT}")
    return cal


def report_framework():
    """生成建模报告文本框架（人工填写提示）。"""
    framework = """# 建模报告框架（人工填写提示）

## 1. 项目背景与目标
- 竞赛题目与业务问题描述（信贷客户逾期风险预测）；
- 目标变量口径：观察点 2024-12-31，表现期 2025-01-01 ~ 2025-06-30，
  逾期 >= 30 天视为逾期；
- 建模目标：在控制逾期率的前提下提升模型区分度（KS / AUC）。

## 2. 数据说明
- 数据来源：银行内部数据（客户、征信、交易、财务）与外部数据（工商）；
- 样本量：10,000 客户；特征数：65；
- 数据质量处理：年龄异常/缺失填充、征信白户标记、未来日期剔除、
  交易金额缩尾、循环关联去重、注册资本缺失分档等（详见 ETL 日志）。

## 3. 特征工程
- 特征分类：征信类 / 交易类 / 资产负债类 / 工商类 / 关联关系类；
- 时间窗口口径：近 1/3/6/12 个月；
- 数据泄露防范：特征只用观察点前数据；历史逾期特征单独标记、默认不入模型。

## 4. 模型选择与训练
- 模型：LightGBM；样本不平衡处理：SMOTE/正样本加权；
- 时间切分：训练 70% / A榜 15% / B榜 15%（按开户时间排序）；
- 调参：5 折交叉验证 + 随机搜索 + 早停（最优参数见 best_params.json）；
- 最优参数与交叉验证 AUC / KS（见 cv_results.csv）。

## 5. 模型评估
- A榜 / B榜的 KS、AUC、F1（见 evaluation_summary.csv）；
- 最终得分 = A榜×10% + B榜×90%（KS 与 AUC 分别计算）；
- 稳定性：A/B 榜指标对比、PSI 漂移（见 psi_table.csv）；
- ROC 曲线、KS 曲线、校准曲线（output/charts/）。

## 6. 单变量分析与业务解读
- 特征分档逾期率（univariate_analysis.csv）；
- 重要特征业务解读（business_interpretation.md）。

## 7. 模型应用建议
- 准入 cutoff 建议（decile_table.csv）；
- 贷前准入、贷中监控、贷后催收等场景的应用方案；
- 模型上线后的监控频率与回退机制。

## 8. 风险与展望
- 过拟合风险与 PSI 漂移说明；
- 样本外泛化能力评估；
- 后续可引入的数据与特征（如关系图谱、外部风险名单等）。
"""
    out = cfg.REPORT_DIR / "report_framework.md"
    out.write_text(framework, encoding="utf-8")
    print(f"报告框架已保存：{out}")


def main():
    setup_console_utf8()
    print_step("5/5", "建模报告辅助工具")
    ensure_dir(cfg.REPORT_DIR)

    wide = pd.read_csv(cfg.WIDE_TABLE_PATH)
    preds = pd.read_csv(cfg.PREDICTIONS_PATH)
    imp = pd.read_csv(cfg.FEATURE_IMPORTANCE_CSV)

    uni = univariate_analysis(wide)
    business_interpretation(uni, imp)
    preds_b = preds[preds["split"] == "B榜"]
    decile_table(preds_b)
    calibration_curve(preds_b)
    report_framework()
    print("\n报告素材全部生成完毕，目录：", cfg.REPORT_DIR)


if __name__ == "__main__":
    main()
