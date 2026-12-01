# -*- coding: utf-8 -*-
"""重绘 图3-1 ~ 图3-4（新协议 seed=42 结果）。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import xgboost as xgb
import sys

sys.path.insert(0, str(Path(__file__).parent))
import revise_pipeline as rp

OUT = rp.OUT
FIG = rp.FIG
FIG.mkdir(parents=True, exist_ok=True)

rcParams["font.sans-serif"] = ["SimHei"]
rcParams["axes.unicode_minus"] = False
rcParams["font.size"] = 9
rcParams["axes.linewidth"] = 0.8
rcParams["xtick.direction"] = "in"
rcParams["ytick.direction"] = "in"
rcParams["mathtext.fontset"] = "stix"

COLORS = {"LR": "#7f7f7f", "GBR": "#1f77b4", "XGBoost": "#d62728",
          "LightGBM": "#2ca02c", "MLP": "#9467bd"}
MODELS = rp.MODELS
COND_NAME = {"不同孔径": "孔径", "不同裂缝": "裂缝", "不同椭圆度": "椭圆度", "不同角度": "角度"}

test = pd.read_csv(OUT / "predictions_test_new.csv")
train = pd.read_csv(OUT / "predictions_train_new.csv")
met = pd.read_csv(OUT / "metrics_new.csv")


def panel_scatter(ax, df, title):
    for m in MODELS:
        d = df[df.model == m]
        ax.scatter(d.y_true, d.y_pred, s=9, alpha=0.45, lw=0, color=COLORS[m], label=m)
    lim = [0, max(df.y_true.max(), df.y_pred.max()) * 1.05]
    ax.plot(lim, lim, "k-", lw=0.9)
    ax.plot(lim, [v * 1.2 for v in lim], "k--", lw=0.6)
    ax.plot(lim, [v * 0.8 for v in lim], "k--", lw=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("仿真质量流率 (kg/s)")
    ax.set_ylabel("预测质量流率 (kg/s)")
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")


fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
panel_scatter(axes[0], train, "(a) 训练集")
panel_scatter(axes[1], test, "(b) 测试集")
axes[0].legend(loc="upper left", fontsize=7, frameon=False, markerscale=1.6)
fig.tight_layout()
fig.savefig(FIG / "图3-1_预测值与真实值对比.png", dpi=600)
plt.close(fig)

# ---------------------------------------------------------------- 图3-2 (a) R2/RMSE
g = met.pivot_table(index="model", columns=["split"], values=["R2", "RMSE"]).reindex(MODELS)
x = np.arange(len(MODELS)); w = 0.36
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
axes[0].bar(x - w / 2, g[("R2", "train")], w, color="#c6dbef", edgecolor="k", lw=0.5, label="训练集")
axes[0].bar(x + w / 2, g[("R2", "test")], w, color="#2171b5", edgecolor="k", lw=0.5, label="测试集")
axes[0].set_xticks(x); axes[0].set_xticklabels(MODELS, rotation=20, fontsize=8)
axes[0].set_ylabel("决定系数 $R^2$"); axes[0].set_ylim(0, 1.08)
axes[0].set_title("(a) 决定系数", fontsize=9)
axes[0].legend(fontsize=7, frameon=False, loc="lower left")
axes[1].bar(x - w / 2, g[("RMSE", "train")], w, color="#c7e9c0", edgecolor="k", lw=0.5, label="训练集")
axes[1].bar(x + w / 2, g[("RMSE", "test")], w, color="#238b45", edgecolor="k", lw=0.5, label="测试集")
axes[1].set_xticks(x); axes[1].set_xticklabels(MODELS, rotation=20, fontsize=8)
axes[1].set_ylabel("均方根误差 RMSE (kg/s)")
axes[1].set_title("(b) 均方根误差", fontsize=9)
axes[1].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "图3-2a_模型性能对比.png", dpi=600)
plt.close(fig)

# ---------------------------------------------------------------- 图3-2 (b) 误差分布
fig, ax = plt.subplots(figsize=(3.6, 2.6))
data = [test.loc[test.model == m, "y_pred"].to_numpy() for m in MODELS]
rel = [(test.loc[test.model == m, "y_pred"] - test.loc[test.model == m, "y_true"]) /
       test.loc[test.model == m, "y_true"] * 100 for m in MODELS]
bp = ax.boxplot([r.to_numpy() for r in rel], tick_labels=MODELS, patch_artist=True, widths=0.55,
                showfliers=False, medianprops=dict(color="k", lw=0.9))
for patch, m in zip(bp["boxes"], MODELS):
    patch.set_facecolor(COLORS[m]); patch.set_alpha(0.55); patch.set_edgecolor("k")
ax.axhline(0, color="k", lw=0.6, ls="--")
ax.set_ylabel("相对误差 (%)")
ax.tick_params(axis="x", rotation=20)
ax.set_title("(b) 测试集相对误差分布", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "图3-2b_误差分布.png", dpi=600)
plt.close(fig)

# ---------------------------------------------------------------- 图3-3 特征重要性热力图
def importance_matrix(df, seeds=range(10)):
    rows = []
    for s in seeds:
        d = rp.stratified_split(df, s)
        for cond, cfg in rp.COND_CFG.items():
            tr = d[(d["cond"] == cond) & (d["split"] == "train")]
            te = d[(d["cond"] == cond) & (d["split"] == "test")]
            aug = rp.augment_training(tr, cfg["feats"], seed=s)
            X, y = aug[cfg["feats"]].to_numpy(float), aug["y"].to_numpy(float)
            Xte, yte = te[cfg["feats"]].to_numpy(float), te["y"].to_numpy(float)
            for m in MODELS:
                _, _, model = rp.fit_eval(m, X, y, Xte, yte)
                if m == "LR":
                    imp = np.abs(model.coef_)
                elif m == "MLP":
                    imp = np.abs(model.coefs_[0]).mean(1)
                else:
                    imp = model.feature_importances_
                imp = np.asarray(imp, float); imp = imp / imp.sum()
                for f, v in zip(cfg["feats"], imp):
                    rows.append(dict(seed=s, cond=cond, model=m, feature=f, imp=v))
    return pd.DataFrame(rows)


imp_df = importance_matrix(rp.load_all())
imp_df.to_csv(OUT / "fig3_3_importance.csv", index=False, encoding="utf-8-sig")
feat_order = ["pin", "pann", "d", "w", "deq", "lam", "theta"]
feat_cn = {"pin": "油管内压力", "pann": "环空压力", "d": "泄漏孔直径", "w": "裂缝宽度",
           "deq": "等效直径", "lam": "椭圆度", "theta": "泄漏孔角度"}
mat = (imp_df.groupby(["feature", "model"])["imp"].mean().unstack()
       .reindex(index=feat_order, columns=MODELS))
fig, ax = plt.subplots(figsize=(3.7, 2.75))
im = ax.imshow(mat.to_numpy(float), cmap="YlOrRd", vmin=0, vmax=0.8, aspect="auto")
ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, rotation=25, fontsize=7.5)
ax.set_yticks(range(len(feat_order))); ax.set_yticklabels([feat_cn[f] for f in feat_order], fontsize=7.5)
for i in range(len(feat_order)):
    for j in range(len(MODELS)):
        v = mat.iloc[i, j]
        if pd.notna(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.45 else "black")
fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="重要性占比")
fig.tight_layout()
fig.savefig(FIG / "图3-3_特征重要性热力图.png", dpi=600)
plt.close(fig)

# ---------------------------------------------------------------- 图3-4 收敛曲线
df = rp.load_all()
df42 = rp.stratified_split(df, 42)
curves_tr, curves_va = [], []
for cond, cfg in rp.COND_CFG.items():
    tr = df42[(df42["cond"] == cond) & (df42["split"] == "train")]
    aug = rp.augment_training(tr, cfg["feats"])
    X = aug[cfg["feats"]].to_numpy(float); y = aug["y"].to_numpy(float)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y)); n_va = max(20, int(0.15 * len(y)))
    va, trn = idx[:n_va], idx[n_va:]
    dtr = xgb.DMatrix(X[trn], label=y[trn]); dva = xgb.DMatrix(X[va], label=y[va])
    params = dict(max_depth=3, eta=0.1, subsample=0.8, colsample_bytree=0.8,
                  objective="reg:squarederror", eval_metric="rmse", tree_method="hist")
    params["lambda"] = 1.0
    res = {}
    bst = xgb.train(params, dtr, num_boost_round=120, evals=[(dtr, "train"), (dva, "val")],
                    evals_result=res, verbose_eval=False)
    curves_tr.append(res["train"]["rmse"]); curves_va.append(res["val"]["rmse"])

ct = np.array(curves_tr) ** 2; cv_ = np.array(curves_va) ** 2
fig, ax = plt.subplots(figsize=(3.6, 2.45))
xs = np.arange(1, ct.shape[1] + 1)
ax.plot(xs, ct.mean(0), "-", color="#1f77b4", lw=1.2, label="训练集")
ax.plot(xs, cv_.mean(0), "--", color="#d62728", lw=1.2, label="验证集")
ax.fill_between(xs, ct.mean(0) - ct.std(0), ct.mean(0) + ct.std(0), color="#1f77b4", alpha=0.12)
ax.fill_between(xs, cv_.mean(0) - cv_.std(0), cv_.mean(0) + cv_.std(0), color="#d62728", alpha=0.12)
ax.set_xlabel("迭代轮数"); ax.set_ylabel("均方误差 MSE (kg$^2$/s$^2$)")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "图3-4_训练收敛曲线.png", dpi=600)
plt.close(fig)
print("最终训练MSE %.5f，验证MSE %.5f" % (ct.mean(0)[-1], cv_.mean(0)[-1]))
print("图 3-1 ~ 3-4 已输出：" + str(FIG))
