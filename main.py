# -*- coding: utf-8 -*-
"""
============================================================================
信贷客户逾期风险预测 —— 竞赛全流程一键运行
============================================================================
按顺序执行 5 个步骤：
  1. 1_build_datalake.py   构建数据湖 7 张原始表（含真实数据质量问题）
  2. 2_etl_feature.py      取数 / 清洗 / 特征工程 / 目标变量 / 宽表
  3. 3_train_model.py      LightGBM 5 折交叉验证调参 + 早停 + 最终模型
  4. 4_evaluate.py         A/B 榜评估（KS/AUC/F1）、PSI 稳定性、ROC/KS 图
  5. 5_report_utils.py     单变量分析、K-S 分档表、校准曲线、报告框架

运行：python main.py
输出目录：
  output/datalake/          7 张原始表
  output/modeling_wide_table.csv
  output/model/             模型、预测、评估汇总
  output/charts/            全部图表（PNG）
  output/report/            报告素材（CSV / MD）
============================================================================
"""

import subprocess
import sys
import time

import config as cfg
from utils.helpers import print_step, setup_console_utf8

# 步骤清单：(进度序号, 脚本名)
STEPS = [
    ("1/5", "1_build_datalake.py", "构建数据湖原始表"),
    ("2/5", "2_etl_feature.py", "取数、清洗、特征工程"),
    ("3/5", "3_train_model.py", "模型训练与调参"),
    ("4/5", "4_evaluate.py", "模型评估与 A/B 榜模拟"),
    ("5/5", "5_report_utils.py", "建模报告辅助工具"),
]


def main():
    setup_console_utf8()
    print("=" * 80)
    print("信贷客户逾期风险预测 · 竞赛全流程")
    print("=" * 80)

    t_start = time.time()
    for no, script, desc in STEPS:
        t_step = time.time()
        print_step(f"{no}", f"{desc}（{script}）")
        # 用独立子进程运行，保证每个步骤的全局状态（随机种子、内存）互不干扰
        result = subprocess.run(
            [sys.executable, script],
            cwd=cfg.PROJECT_ROOT,
        )
        if result.returncode != 0:
            print(f"\n❌ 步骤 {no} 执行失败：{script}（退出码 {result.returncode}）")
            sys.exit(result.returncode)
        print(f"✅ 步骤 {no} 完成，耗时 {time.time() - t_step:.1f} 秒")

    print("\n" + "=" * 80)
    print(f"🎉 全流程执行完毕，总耗时 {time.time() - t_start:.1f} 秒")
    print("=" * 80)
    print("交付物清单：")
    print(f"  原始表    : {cfg.DATALAKE_DIR}")
    print(f"  建模宽表  : {cfg.WIDE_TABLE_PATH}")
    print(f"  最终模型  : {cfg.MODEL_FILE}")
    print(f"  预测结果  : {cfg.PREDICTIONS_PATH}")
    print(f"  图表      : {cfg.CHARTS_DIR}")
    print(f"  报告素材  : {cfg.REPORT_DIR}")


if __name__ == "__main__":
    main()
