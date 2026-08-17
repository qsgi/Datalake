# -*- coding: utf-8 -*-
"""
第四步：模型评估与 A/B 榜模拟（4_evaluate.py）
==============================================
职责：
  1. 加载模型，在训练集 / A榜 / B榜 上计算 KS、AUC、F1；
  2. 模拟竞赛最终得分：Final = A榜×10% + B榜×90%（KS 与 AUC 分别计算）；
  3. 稳定性检测：A/B 榜指标对比（过拟合预警）+ PSI 特征分布漂移；
  4. 绘制 ROC 曲线（训练/A/B 三条）、KS 曲线；
  5. 输出特征重要性 Top 20 并绘图、保存预测结果。

注意：切分归属与特征清单直接复用 3_train_model 保存的文件，
保证评估与训练使用完全一致的样本口径。

运行：python 4_evaluate.py
输出：output/model/predictions.csv、feature_importance.csv、
      output/charts/roc_curve.png、ks_curve.png、feature_importance_top20.png
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

import config as cfg
from utils.helpers import (
    ensure_dir,
    ks_statistic,
    print_step,
    psi,
    setup_chinese_font,
    setup_console_utf8,
)


def load_model_and_data():
    """加载模型、宽表、切分归属与特征清单。"""
    model = joblib.load(cfg.MODEL_FILE)
    wide = pd.read_csv(cfg.WIDE_TABLE_PATH)
    assign = pd.read_csv(cfg.SPLIT_ASSIGN_PATH)
    feature_cols = pd.read_csv(cfg.MODEL_DIR / "feature_columns.csv")["feature"].tolist()
    wide = wide.merge(assign, on="cust_id", how="left")
    assert wide["split"].notna().all(), "切分归属表与宽表无法完全匹配"
    return model, wide, feature_cols


def predict_splits(model, wide, feature_cols):
    """返回 {集合名: (y_true, y_prob)}。"""
    results = {}
    for name in ["训练集", "A榜", "B榜"]:
        sub = wide[wide["split"] == name]
        prob = model.predict_proba(sub[feature_cols])[:, 1]
        results[name] = (sub["is_overdue"].to_numpy(), prob, sub)
    return results


def best_f1_threshold(y_tr, prob_tr):
    """在训练集上搜索使 F1 最大的概率阈值（业务可解释的 cutoff 依据）。"""
    thresholds = np.unique(np.quantile(prob_tr, np.linspace(0.05, 0.95, 50)))
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        f1 = f1_score(y_tr, (prob_tr >= t).astype(int))
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return float(best_t), float(best_f1)


def evaluate(model, wide, feature_cols):
    print_step("4/5", "模型评估与 A/B 榜模拟")
    preds = predict_splits(model, wide, feature_cols)

    y_tr, p_tr, _ = preds["训练集"]
    thr, f1_tr = best_f1_threshold(y_tr, p_tr)
    print(f"训练集最优 F1 阈值：{thr:.3f}（训练集 F1={f1_tr:.4f}）\n")

    metrics = {}
    for name in ["训练集", "A榜", "B榜"]:
        y, p, sub = preds[name]
        auc = roc_auc_score(y, p)
        ks = ks_statistic(y, p)
        f1_05 = f1_score(y, (p >= 0.5).astype(int))
        f1_opt = f1_score(y, (p >= thr).astype(int))
        metrics[name] = {"auc": auc, "ks": ks, "f1_05": f1_05, "f1_opt": f1_opt}
        print(f"【{name}】样本 {len(y)}，逾期率 {y.mean():.2%}")
        print(f"  AUC = {auc:.4f} | KS = {ks:.4f} | F1@0.5 = {f1_05:.4f} | F1@最优阈值 = {f1_opt:.4f}")

    # 模拟竞赛最终得分
    a, b = metrics["A榜"], metrics["B榜"]
    final_ks = a["ks"] * cfg.FINAL_A_WEIGHT + b["ks"] * cfg.FINAL_B_WEIGHT
    final_auc = a["auc"] * cfg.FINAL_A_WEIGHT + b["auc"] * cfg.FINAL_B_WEIGHT
    print("\n" + "-" * 80)
    print("模拟竞赛最终得分（A榜×10% + B榜×90%）：")
    print(f"  Final_KS  = {a['ks']:.4f}×0.10 + {b['ks']:.4f}×0.90 = {final_ks:.4f}")
    print(f"  Final_AUC = {a['auc']:.4f}×0.10 + {b['auc']:.4f}×0.90 = {final_auc:.4f}")

    # 稳定性检测：B榜相对A榜下降超过 5% 判定过拟合风险
    print("\n" + "-" * 80)
    print("稳定性检测（过拟合预警）：")
    drop_ks = (a["ks"] - b["ks"]) / max(a["ks"], 1e-6)
    drop_auc = (a["auc"] - b["auc"]) / max(a["auc"], 1e-6)
    print(f"  KS 下降：{drop_ks:.2%}；AUC 下降：{drop_auc:.2%}")
    if b["ks"] < a["ks"] * (1 - cfg.STABILITY_DROP_THRESHOLD) or \
       b["auc"] < a["auc"] * (1 - cfg.STABILITY_DROP_THRESHOLD):
        print("  ⚠️ 警告：模型可能存在过拟合风险，建议简化特征或增强正则化")
    else:
        print("  B榜相对A榜下降未超过 5%，暂未触发过拟合预警")
    return preds, metrics, final_ks, final_auc, thr


def psi_stability(wide, feature_cols):
    """计算各特征在 训练->B榜 与 A榜->B榜 上的 PSI，输出漂移表。"""
    print("\n" + "-" * 80)
    print("PSI 群体稳定性分析（>0.25 视为显著漂移）：")
    tr = wide[wide["split"] == "训练集"]
    a = wide[wide["split"] == "A榜"]
    b = wide[wide["split"] == "B榜"]
    rows = []
    for f in feature_cols:
        psi_tr_b = psi(tr[f], b[f])
        psi_a_b = psi(a[f], b[f])
        rows.append({"feature": f, "psi_train_to_B": psi_tr_b, "psi_A_to_B": psi_a_b})
    psi_df = pd.DataFrame(rows).sort_values("psi_A_to_B", ascending=False)
    ensure_dir(cfg.REPORT_DIR)
    psi_df.to_csv(cfg.PSI_CSV, index=False, encoding="utf-8-sig")
    print(f"PSI 表已保存：{cfg.PSI_CSV}")
    print("A榜->B榜 PSI 最大的前 10 个特征：")
    print(psi_df.head(10).to_string(index=False))
    big = psi_df[psi_df["psi_A_to_B"] > 0.25]
    if not big.empty:
        print(f"\n⚠️ 存在 PSI>0.25 的特征 {len(big)} 个，特征分布在时间外推后发生显著漂移，"
              "建议在报告中说明并评估是否需要剔除或做分布校正")
    return psi_df


def plot_roc(preds, metrics):
    """ROC 曲线：训练集 / A榜 / B榜 三条线。"""
    setup_chinese_font()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in ["训练集", "A榜", "B榜"]:
        y, p, _ = preds[name]
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={metrics[name]['auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="随机猜测")
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title("训练集 / A榜 / B榜 ROC 曲线")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    ensure_dir(cfg.CHARTS_DIR)
    fig.savefig(cfg.ROC_PLOT, dpi=150)
    plt.close(fig)
    print(f"ROC 曲线已保存：{cfg.ROC_PLOT}")


def plot_ks_curve(preds, metrics):
    """KS 曲线：按预测概率降序，绘制好坏客户累计占比曲线。"""
    setup_chinese_font()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in ["A榜", "B榜"]:
        y, p, _ = preds[name]
        d = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False)
        d["bad_cum"] = d["y"].cumsum() / max(d["y"].sum(), 1)
        d["good_cum"] = (1 - d["y"]).cumsum() / max((1 - d["y"]).sum(), 1)
        d["pop"] = (np.arange(len(d)) + 1) / len(d)
        ax.plot(d["pop"], d["bad_cum"], lw=2, label=f"{name} 逾期客户累计占比 (KS={metrics[name]['ks']:.4f})")
        ax.plot(d["pop"], d["good_cum"], lw=2, ls="--", label=f"{name} 正常客户累计占比")
    ax.set_xlabel("按预测概率降序的样本累计占比")
    ax.set_ylabel("累计占比")
    ax.set_title("KS 曲线（A榜 / B榜）")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.KS_PLOT, dpi=150)
    plt.close(fig)
    print(f"KS 曲线已保存：{cfg.KS_PLOT}")


def feature_importance_top20(model, feature_cols):
    """输出并绘制特征重要性 Top 20（gain）。"""
    imp = pd.DataFrame(
        {"feature": feature_cols, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    ensure_dir(cfg.MODEL_DIR)
    imp.to_csv(cfg.FEATURE_IMPORTANCE_CSV, index=False, encoding="utf-8-sig")
    print(f"\n特征重要性已保存：{cfg.FEATURE_IMPORTANCE_CSV}")

    setup_chinese_font()
    import matplotlib.pyplot as plt

    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(6, len(top) * 0.4)))
    ax.barh(top["feature"], top["importance"], color="#4C72B0")
    ax.set_xlabel("特征重要性（gain 增益）")
    ax.set_ylabel("特征")
    ax.set_title("LightGBM 特征重要性 Top 20")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(cfg.FEATURE_IMPORTANCE_PLOT, dpi=150)
    plt.close(fig)
    print(f"特征重要性图已保存：{cfg.FEATURE_IMPORTANCE_PLOT}")
    return imp


def save_predictions(preds):
    """保存预测结果（cust_id, split, is_overdue, prob）。"""
    parts = []
    for name in ["训练集", "A榜", "B榜"]:
        y, p, sub = preds[name]
        parts.append(
            pd.DataFrame(
                {"cust_id": sub["cust_id"].values, "split": name,
                 "is_overdue": y, "prob": p}
            )
        )
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(cfg.PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    print(f"预测结果已保存：{cfg.PREDICTIONS_PATH}")


def main():
    setup_console_utf8()
    model, wide, feature_cols = load_model_and_data()
    preds, metrics, final_ks, final_auc, thr = evaluate(model, wide, feature_cols)
    psi_df = psi_stability(wide, feature_cols)
    plot_roc(preds, metrics)
    plot_ks_curve(preds, metrics)
    imp = feature_importance_top20(model, feature_cols)
    save_predictions(preds)

    # 汇总评估关键指标（供 5_report_utils 与报告引用）
    summary = pd.DataFrame(metrics).T
    summary.loc["最终得分", :] = np.nan
    summary.to_csv(cfg.MODEL_DIR / "evaluation_summary.csv", encoding="utf-8-sig")
    print(f"评估汇总已保存：{cfg.MODEL_DIR / 'evaluation_summary.csv'}")


if __name__ == "__main__":
    main()
