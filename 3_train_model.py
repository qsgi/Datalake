# -*- coding: utf-8 -*-
"""
第三步：模型训练（3_train_model.py）
====================================
职责：
  1. 读取宽表，剔除客户ID、日期列与可能泄露数据的特征；
  2. 按开户日期做时间切分：训练 70% / A榜 15% / B榜 15%；
  3. 样本不平衡处理：SMOTE（折内应用，防止泄露）或正样本加权；
  4. LightGBM 5 折交叉验证 + 早停 + 随机搜索调参（8 个超参数）；
  5. 输出最优参数与交叉验证平均 AUC / KS；
  6. 保存最终模型 lgb_final_model.pkl 及切分归属、特征清单。

技术选型原因：
  - LightGBM：擅长表格数据、原生支持缺失值（NaN）、训练快、有早停；
  - 随机搜索而非全网格：8 个超参数的笛卡尔积规模过大，随机搜索在有限
    预算内覆盖更广的取值组合；
  - 早停：用验证集 AUC 连续不提升则停止，直接缓解过拟合；
  - SMOTE 只作用于训练折：若在交叉验证之前对整个训练集做 SMOTE，
    合成样本会混入验证折的信息，造成数据泄露。

运行：python 3_train_model.py
输出：output/model/lgb_final_model.pkl、cv_results.csv、
      split_assignments.csv、feature_columns.csv
"""

import json
import os
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterSampler, StratifiedKFold

import config as cfg
from utils.helpers import ensure_dir, ks_statistic, print_step, setup_console_utf8, temporal_split

# 抑制 LightGBM 4.x 关于 eval_set 的弃用告警与 loky 核数探测告警（不影响功能）
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")


def prepare_data():
    """读取宽表并整理建模数据：剔除ID/日期/泄露特征，只保留数值特征。"""
    print_step("3/5", "模型训练")
    wide = pd.read_csv(cfg.WIDE_TABLE_PATH, parse_dates=["open_date", "obs_date"])

    # 1) 数据泄露防范：默认剔除历史逾期特征（与目标同源）
    if not cfg.USE_HIST_OVERDUE_FEATURES:
        drop = [c for c in cfg.HIST_OVERDUE_FEATURES if c in wide.columns]
        print(f"已剔除泄露风险特征（config.USE_HIST_OVERDUE_FEATURES=False）：{drop}")

    # 2) 剔除日期列与泄露特征；cust_id/open_date 保留用于时间切分
    drop_cols = ["obs_date"] + cfg.HIST_OVERDUE_FEATURES
    drop_cols = [c for c in drop_cols if c in wide.columns]
    wide = wide.drop(columns=drop_cols)

    # 3) 只保留数值特征（宽表中含 education/marriage 等原始文本列）
    numeric_cols = [
        c for c in wide.columns
        if pd.api.types.is_numeric_dtype(wide[c]) and c not in {"is_overdue", "open_date"}
    ]
    feature_cols = [c for c in numeric_cols if c not in {"open_date", "is_overdue"}]
    print(f"进入模型的特征数：{len(feature_cols)}")
    print(feature_cols)
    return wide, feature_cols


def temporal_split_and_save(wide):
    """按时间切分并保存归属表（4_evaluate 直接复用，保证切分一致）。"""
    train, a, b, desc = temporal_split(
        wide, time_col="open_date", id_col="cust_id",
        ratios=cfg.SPLIT_RATIOS,
    )
    print(f"切分规则：{desc}")
    print("\n各集合样本量与逾期率：")
    for name, sub in [("训练集", train), ("A榜", a), ("B榜", b)]:
        print(
            f"  {name}：{len(sub)} 人（{len(sub)/len(wide):.1%}），"
            f"逾期率 {sub['is_overdue'].mean():.2%}"
        )

    # 保存切分归属：cust_id -> 集合
    assign = pd.concat(
        [
            train[["cust_id"]].assign(split="训练集"),
            a[["cust_id"]].assign(split="A榜"),
            b[["cust_id"]].assign(split="B榜"),
        ],
        ignore_index=True,
    )
    assign.to_csv(cfg.SPLIT_ASSIGN_PATH, index=False, encoding="utf-8-sig")
    print(f"切分归属已保存：{cfg.SPLIT_ASSIGN_PATH}")
    return train, a, b


def make_imbalance_handler():
    """
    返回 (resampler, extra_params)：
      - resampler：可调用的 fit_resample(X, y) 或 None（仅加权）；
      - extra_params：追加到 LightGBM 参数（如 scale_pos_weight）。
    """
    if cfg.IMBALANCE_METHOD == "smote":
        try:
            from imblearn.over_sampling import SMOTE

            smote = SMOTE(random_state=cfg.RANDOM_SEED)
            print("样本不平衡处理：SMOTE 过采样（仅在训练折内应用，防止泄露）")
            return smote, {}
        except ImportError:
            print("imblearn 未安装，自动降级为 scale_pos_weight 正样本加权")

    print("样本不平衡处理：scale_pos_weight 正样本加权")
    return None, {}  # scale_pos_weight 在 CV 中按各折正负比动态计算


def smote_with_impute(X, y, resampler):
    """
    SMOTE 要求输入无缺失值，因此先按当前数据（训练折/训练集）拟合中位数填充器，
    再执行过采样。
    为什么可以接受：填充器只在"当前训练数据"上拟合，不接触验证折/测试集，
    不会造成信息泄露；LightGBM 原生支持 NaN，若不用 SMOTE 则无需填充。
    """
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(
        imputer.fit_transform(X), columns=X.columns, index=X.index
    )
    return resampler.fit_resample(X_imp, y)


def cv_tune(X_train, y_train, resampler):
    """
    5 折交叉验证 + 随机搜索调参（带早停）。
    返回最优参数、每轮 CV 结果表。
    """
    param_list = list(
        ParameterSampler(
            cfg.LGB_PARAM_SPACE,
            n_iter=cfg.RANDOM_SEARCH_ITER,
            random_state=cfg.RANDOM_SEED,
        )
    )
    print(f"\n随机搜索参数组合数：{len(param_list)}")

    folds = StratifiedKFold(
        n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED
    )
    rows = []
    for it, params in enumerate(param_list):
        aucs, kss, iters = [], [], []
        for tr_idx, va_idx in folds.split(X_train, y_train):
            X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
            y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

            # 不平衡处理：SMOTE 只作用于训练折；加权则按本折正负比计算
            model_params = {**cfg.LGB_FIXED_PARAMS, **params}
            if resampler is not None:
                X_tr, y_tr = smote_with_impute(X_tr, y_tr, resampler)
            else:
                pos = int((y_tr == 1).sum())
                neg = int((y_tr == 0).sum())
                model_params["scale_pos_weight"] = max(neg / max(pos, 1), 1.0)

            model_params["n_estimators"] = cfg.MAX_N_ESTIMATORS
            model = lgb.LGBMClassifier(**model_params)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="auc",
                callbacks=[
                    lgb.early_stopping(cfg.EARLY_STOPPING_ROUNDS, verbose=False),
                    lgb.log_evaluation(0),
                ],
            )
            prob = model.predict_proba(X_va)[:, 1]
            aucs.append(roc_auc_score(y_va, prob))
            kss.append(ks_statistic(y_va, prob))
            iters.append(model.best_iteration_)

        rows.append(
            {
                **params,
                "mean_auc": float(np.mean(aucs)),
                "mean_ks": float(np.mean(kss)),
                "mean_best_iter": float(np.mean(iters)),
            }
        )
        if (it + 1) % 6 == 0:
            print(f"  已评估 {it + 1}/{len(param_list)} 组参数")

    cv_df = pd.DataFrame(rows).sort_values("mean_auc", ascending=False).reset_index(drop=True)
    ensure_dir(cfg.MODEL_DIR)
    cv_df.to_csv(cfg.CV_RESULTS_PATH, index=False, encoding="utf-8-sig")

    best = cv_df.iloc[0]
    best_params = {
        k: (int(best[k]) if float(best[k]).is_integer() else float(best[k]))
        for k in cfg.LGB_PARAM_SPACE
    }
    print("\nTop 5 参数组合（按平均 AUC 排序）：")
    print(
        cv_df.head(5)[
            list(cfg.LGB_PARAM_SPACE) + ["mean_auc", "mean_ks", "mean_best_iter"]
        ].to_string(index=False)
    )
    print(f"\n最优参数：{best_params}")
    print(f"最优交叉验证平均 AUC：{best['mean_auc']:.4f}，平均 KS：{best['mean_ks']:.4f}")
    return best_params, cv_df


def train_final(X_train, y_train, best_params, resampler, best_iter):
    """用最优参数在完整训练集上训练最终模型（n_estimators 由 CV 早停轮数决定）。"""
    params = {**cfg.LGB_FIXED_PARAMS, **best_params}
    if resampler is not None:
        X_train, y_train = smote_with_impute(X_train, y_train, resampler)
    else:
        pos = int((y_train == 1).sum())
        neg = int((y_train == 0).sum())
        params["scale_pos_weight"] = max(neg / max(pos, 1), 1.0)

    n_est = int(min(best_iter * 1.2, cfg.MAX_N_ESTIMATORS))  # 留 20% 余量
    params["n_estimators"] = n_est
    print(f"\n最终模型训练：n_estimators = {n_est}（由交叉验证平均早停轮数 ×1.2 得到）")
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    return model


def main():
    setup_console_utf8()
    ensure_dir(cfg.MODEL_DIR)
    wide, feature_cols = prepare_data()

    # 时间切分
    train, a_df, b_df = temporal_split_and_save(wide)
    X_train, y_train = train[feature_cols], train["is_overdue"]

    # 不平衡处理
    resampler, _ = make_imbalance_handler()

    # 5 折交叉验证调参（早停）
    best_params, cv_df = cv_tune(X_train, y_train, resampler)

    # 最终训练
    best_iter = float(cv_df.iloc[0]["mean_best_iter"])
    model = train_final(X_train, y_train, best_params, resampler, best_iter)

    # 保存模型与配套文件
    joblib.dump(model, cfg.MODEL_FILE)
    pd.Series(feature_cols, name="feature").to_csv(
        cfg.MODEL_DIR / "feature_columns.csv", index=False, encoding="utf-8-sig"
    )
    (cfg.MODEL_DIR / "best_params.json").write_text(
        json.dumps(best_params, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"最终模型已保存：{cfg.MODEL_FILE}")
    print(f"最优参数 JSON：{cfg.MODEL_DIR / 'best_params.json'}")

    # 训练集自检（仅作 sanity check，不作正式评估）
    prob_tr = model.predict_proba(X_train)[:, 1]
    print(f"\n训练集 AUC（自检）：{roc_auc_score(y_train, prob_tr):.4f}")


if __name__ == "__main__":
    main()
