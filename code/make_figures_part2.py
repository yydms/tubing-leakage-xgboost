# -*- coding: utf-8 -*-
"""图3-1(a)(b) 与 图3-2(a) 的单栏版本（尺寸适配 Word 中约 75 mm 栏宽）。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(__file__).resolve().parents[1]   # repository root
OUT = ROOT / "results" / "revise_pipeline"
FIG = ROOT / "figures"

rcParams["font.sans-serif"] = ["SimHei"]
rcParams["axes.unicode_minus"] = False
rcParams["font.size"] = 9
rcParams["axes.linewidth"] = 0.8
rcParams["xtick.direction"] = "in"
rcParams["ytick.direction"] = "in"
rcParams["mathtext.fontset"] = "stix"

COLORS = {"LR": "#7f7f7f", "GBR": "#1f77b4", "XGBoost": "#d62728",
          "LightGBM": "#2ca02c", "MLP": "#9467bd"}
MODELS = ["LR", "GBR", "XGBoost", "LightGBM", "MLP"]

test = pd.read_csv(OUT / "predictions_test_new.csv")
train = pd.read_csv(OUT / "predictions_train_new.csv")
met = pd.read_csv(OUT / "metrics_new.csv")


def panel_scatter(ax, df, title, legend=False):
    for m in MODELS:
        d = df[df.model == m]
        ax.scatter(d.y_true, d.y_pred, s=7, alpha=0.45, lw=0, color=COLORS[m], label=m)
    lim = [0, max(df.y_true.max(), df.y_pred.max()) * 1.05]
    ax.plot(lim, lim, "k-", lw=0.9)
    ax.plot(lim, [v * 1.2 for v in lim], "k--", lw=0.6)
    ax.plot(lim, [v * 0.8 for v in lim], "k--", lw=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("仿真质量流率 (kg/s)")
    ax.set_ylabel("预测质量流率 (kg/s)")
    ax.set_aspect("equal")
    if legend:
        ax.legend(loc="upper left", fontsize=7, frameon=False, markerscale=1.8)


for name, df, title, leg in [("图3-1a_训练集", train, "(a) 训练集", True),
                             ("图3-1b_测试集", test, "(b) 测试集", False)]:
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    panel_scatter(ax, df, title, leg)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=600)
    plt.close(fig)

# 图3-2(a) 单栏：R² 柱状图 + 测试集 RMSE 标注
g = met.pivot_table(index="model", columns=["split"], values=["R2", "RMSE"]).reindex(MODELS)
x = np.arange(len(MODELS)); w = 0.36
fig, ax = plt.subplots(figsize=(3.3, 2.6))
ax.bar(x - w / 2, g[("R2", "train")], w, color="#c6dbef", edgecolor="k", lw=0.5, label="训练集")
ax.bar(x + w / 2, g[("R2", "test")], w, color="#2171b5", edgecolor="k", lw=0.5, label="测试集")
ax.set_xticks(x)
labels = [f"{m}\nRMSE={g.loc[m, ('RMSE', 'test')]:.3f}" for m in MODELS]
ax.set_xticklabels(labels, fontsize=7.0)
ax.set_ylabel("决定系数 $R^2$")
ax.set_ylim(0, 1.18)
ax.legend(fontsize=7, frameon=False, loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig(FIG / "图3-2a_模型性能对比.png", dpi=600)
plt.close(fig)
print("done")
