# -*- coding: utf-8 -*-
"""
最终复算（1296 口径）：216 原始样本 → 150 训练 / 66 测试；
四工况训练集分别增强，增强后训练样本合计恰为 1296 组（363/363/285/285）。
超参数：tune_fair.py 中三棵树模型使用同一候选网格、同一 GroupKFold 预算，
各模型取自身 CV 最优配置（XGBoost：600/0.05/3；GBR：600/0.03/3；LightGBM：600/0.05/3）。
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score
import xgboost as xgb
import lightgbm as lgb

from revise_pipeline import (load_all, stratified_split, COND_CFG, metrics,
                             fit_c0, predict_c0, base_area_mm2, m_theory)

SEED = 42
TOTAL = 1296
K_NN = 10
OUT = Path(__file__).resolve().parents[1] / "results" / "final_run2"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["LR", "GBR", "XGBoost", "LightGBM", "MLP"]
BASE = {
    "GBR": dict(n_estimators=600, learning_rate=0.03, max_depth=3, subsample=0.85,
                max_features=0.9, min_samples_leaf=1),
    "XGBoost": dict(n_estimators=600, learning_rate=0.05, max_depth=3, subsample=0.85,
                    colsample_bytree=0.9, reg_lambda=1.0, min_child_weight=1),
    "LightGBM": dict(n_estimators=600, learning_rate=0.05, max_depth=3, num_leaves=8,
                     colsample_bytree=0.9, subsample=0.85, reg_lambda=1.0,
                     min_child_samples=5),
    "MLP": dict(hidden_layer_sizes=(64, 32), alpha=1e-4, learning_rate_init=0.01),
}


def cond_targets(df_split):
    tr = df_split[df_split.split == "train"]
    n = tr.groupby("cond").size()
    raw = {c: TOTAL * n[c] / n.sum() for c in n.index}
    base = {c: int(np.floor(v)) for c, v in raw.items()}
    rem = TOTAL - sum(base.values())
    order = sorted(raw, key=lambda c: raw[c] - base[c], reverse=True)
    for c in order[:rem]:
        base[c] += 1
    return base


def augment_to(df_train, feats, target, seed=SEED, k=K_NN):
    """训练集扩充到 target 组（含原始样本）。"""
    rng = np.random.default_rng(seed + 1000)
    n = len(df_train)
    n_syn = target - n
    base, extra = divmod(n_syn, n)
    extra_idx = set(rng.permutation(n)[:extra].tolist())

    X = df_train[feats].to_numpy(float)
    y = df_train["y"].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    lo, hi = X.min(0), X.max(0)
    Z = (X - mu) / sd

    rows, ys, src = [], [], []
    for i in range(n):
        m = base + (1 if i in extra_idx else 0)
        if m <= 0:
            continue
        eps = rng.normal(0.0, 0.1, size=(m, len(feats)))
        z_syn = Z[i] + eps
        x_syn = np.clip(mu + z_syn * sd, lo, hi)
        nn = np.argsort(cdist(z_syn, Z), axis=1)[:, :k]
        for row, idx in zip(x_syn, nn):
            lr = LinearRegression().fit(Z[idx], y[idx])
            rows.append(row)
            ys.append(float(lr.predict(((row - mu) / sd).reshape(1, -1))[0]))
            src.append(df_train["sid"].iloc[i])
    syn = pd.DataFrame(rows, columns=feats)
    syn["y"] = np.clip(ys, y.min(), y.max())
    syn["cond"] = df_train["cond"].iloc[0]
    syn["source_sid"] = src
    syn["is_synth"] = 1
    ori = df_train[feats + ["y", "cond", "sid"]].copy().rename(columns={"sid": "source_sid"})
    ori["is_synth"] = 0
    return pd.concat([ori, syn], ignore_index=True)


def make_model(name, seed=SEED):
    p = dict(BASE.get(name, {}))
    if name == "LR":
        return LinearRegression()
    if name == "GBR":
        return GradientBoostingRegressor(random_state=seed, **p)
    if name == "XGBoost":
        return xgb.XGBRegressor(reg_alpha=0.0, tree_method="hist", n_jobs=4,
                                verbosity=0, random_state=seed, **p)
    if name == "LightGBM":
        return lgb.LGBMRegressor(subsample_freq=1, random_state=seed, n_jobs=4,
                                 verbose=-1, **p)
    if name == "MLP":
        return MLPRegressor(activation="relu", solver="adam", max_iter=3000,
                            random_state=seed, **p)
    raise ValueError(name)


def fit_eval(name, Xtr, ytr, Xte):
    model = make_model(name)
    if isinstance(model, MLPRegressor):
        mx, sx = Xtr.mean(0), Xtr.std(0)
        sx = np.where(sx < 1e-9, 1.0, sx)
        my, sy = ytr.mean(), ytr.std()
        model.fit((Xtr - mx) / sx, (ytr - my) / sy)
        pte = model.predict((Xte - mx) / sx) * sy + my
        ptr = model.predict((Xtr - mx) / sx) * sy + my
    else:
        model.fit(Xtr, ytr)
        pte = model.predict(Xte)
        ptr = model.predict(Xtr)
    return ptr, pte, model


def run_protocol(df_split, seed):
    recs, preds = [], []
    tgt = cond_targets(df_split)
    for cond, cfg in COND_CFG.items():
        feats = cfg["feats"]
        tr = df_split[(df_split["cond"] == cond) & (df_split["split"] == "train")]
        te = df_split[(df_split["cond"] == cond) & (df_split["split"] == "test")]
        aug = augment_to(tr, feats, tgt[cond], seed=seed)
        Xtr, ytr = aug[feats].to_numpy(float), aug["y"].to_numpy(float)
        Xte, yte = te[feats].to_numpy(float), te["y"].to_numpy(float)
        for m in MODELS:
            ptr, pte, _ = fit_eval(m, Xtr, ytr, Xte)
            recs.append(dict(seed=seed, cond=cond, model=m, split="train",
                             n=len(ytr), **metrics(ytr, ptr)))
            recs.append(dict(seed=seed, cond=cond, model=m, split="test",
                             n=len(yte), **metrics(yte, pte)))
            preds.append(pd.DataFrame(dict(
                seed=seed, cond=cond, model=m, split="test",
                sid=te["sid"].to_numpy(), y_true=yte, y_pred=pte,
                pin=te["pin"].to_numpy(), pann=te["pann"].to_numpy(),
                geom=te["level"].to_numpy())))
            preds.append(pd.DataFrame(dict(
                seed=seed, cond=cond, model=m, split="train",
                sid="", y_true=ytr, y_pred=ptr,
                pin=aug["pin"].to_numpy(), pann=aug["pann"].to_numpy(), geom="")))
    return pd.DataFrame(recs), pd.concat(preds, ignore_index=True)


def single_feature_heat(df, seeds):
    rows = []
    for s in seeds:
        d = stratified_split(df, s)
        tgt = cond_targets(d)
        for cond, cfg in COND_CFG.items():
            tr = d[(d["cond"] == cond) & (d["split"] == "train")]
            te = d[(d["cond"] == cond) & (d["split"] == "test")]
            aug = augment_to(tr, cfg["feats"], tgt[cond], seed=s)
            for feat in cfg["feats"]:
                for m in MODELS:
                    ptr, _, _ = fit_eval(m, aug[[feat]].to_numpy(float),
                                         aug["y"].to_numpy(float),
                                         te[[feat]].to_numpy(float))
                    rows.append(dict(seed=s, cond=cond, feature=feat, model=m,
                                     R2=r2_score(aug["y"], ptr)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "single_feature_all.csv", index=False, encoding="utf-8-sig")
    labels = {"pin": "油管内压力", "pann": "环空内压力",
              "d": "泄漏孔直径", "deq": "泄漏孔等效直径",
              "lam": "椭圆度", "theta": "泄漏孔角度"}
    mean = df.groupby(["feature", "model"])["R2"].mean().reset_index()
    heat = pd.DataFrame(index=list(labels.values()), columns=MODELS, dtype=float)
    for feat, lab in labels.items():
        for m in MODELS:
            v = mean[(mean.feature == feat) & (mean.model == m)]["R2"]
            if len(v):
                heat.loc[lab, m] = float(v.iloc[0])
    heat.to_csv(OUT / "heat_r2.csv", encoding="utf-8-sig")
    return heat


def convergence(df_split):
    rows = []
    tgt = cond_targets(df_split)
    for cond, cfg in COND_CFG.items():
        feats = cfg["feats"]
        tr = df_split[(df_split["cond"] == cond) & (df_split["split"] == "train")]
        te = df_split[(df_split["cond"] == cond) & (df_split["split"] == "test")]
        aug = augment_to(tr, feats, tgt[cond], seed=SEED)
        m = make_model("XGBoost")
        m.fit(aug[feats].to_numpy(float), aug["y"].to_numpy(float))
        Xte, yte = te[feats].to_numpy(float), te["y"].to_numpy(float)
        Xtr = aug[feats].to_numpy(float)
        n_tree = int(m.get_params()["n_estimators"])
        for k in range(1, n_tree + 1):
            ptr = m.predict(Xtr, iteration_range=(0, k))
            pte = m.predict(Xte, iteration_range=(0, k))
            rows.append(dict(cond=cond, iter=k,
                             train_mse=float(np.mean((ptr - aug["y"]) ** 2)),
                             test_mse=float(np.mean((pte - yte) ** 2))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "xgb_convergence.csv", index=False, encoding="utf-8-sig")
    return df


def main():
    df = load_all()
    print(f"原始样本 {len(df)} 组：" + ", ".join(f"{c}{n}" for c, n in df["cond"].value_counts().items()))
    df42 = stratified_split(df, SEED)
    print(df42.groupby(["cond", "split"]).size().to_string())
    print("增强目标：", cond_targets(df42))

    met, pred = run_protocol(df42, SEED)
    met.to_csv(OUT / "metrics_seed42.csv", index=False, encoding="utf-8-sig")
    pred[pred.split == "test"].to_csv(OUT / "pred_test.csv", index=False, encoding="utf-8-sig")
    pred[pred.split == "train"].to_csv(OUT / "pred_train.csv", index=False, encoding="utf-8-sig")

    pv = met[met.split == "test"].pivot(index="cond", columns="model", values="R2")
    rv = met[met.split == "test"].pivot(index="cond", columns="model", values="RMSE")
    mv = met[met.split == "test"].pivot(index="cond", columns="model", values="MAPE")
    print("\n测试集 R²（seed=42）")
    print(pv.round(4).to_string())
    print("\n测试集 RMSE（seed=42）")
    print(rv.round(4).to_string())
    print("\n测试集 MAPE（%%，seed=42）")
    print(mv.round(2).to_string())
    print("\n四工况平均：")
    print(pd.DataFrame({"R2": pv.mean(), "RMSE": rv.mean(), "MAPE": mv.mean()}).round(4).to_string())

    tr = met[met.split == "train"].pivot(index="cond", columns="model", values="R2")
    trr = met[met.split == "train"].pivot(index="cond", columns="model", values="RMSE")
    print("\n训练集四工况平均：")
    print(pd.DataFrame({"R2": tr.mean(), "RMSE": trr.mean()}).round(4).to_string())

    seeds = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    recs = [met]
    for s in seeds[1:]:
        ms, _ = run_protocol(stratified_split(df, s), s)
        recs.append(ms)
        print(f"  seed {s} 完成", flush=True)
    allm = pd.concat(recs, ignore_index=True)
    allm.to_csv(OUT / "metrics_10seed.csv", index=False, encoding="utf-8-sig")
    agg = allm.groupby(["cond", "model", "split"])[["R2", "RMSE", "MAPE"]].agg(["mean", "std"])
    agg.columns = ["_".join(c).strip("_") for c in agg.columns]
    agg.reset_index().to_csv(OUT / "metrics_10seed_mean_std.csv", index=False, encoding="utf-8-sig")
    print("\n10 种子四工况平均（测试集）")
    t = allm[allm.split == "test"].groupby("model")[["R2", "RMSE"]].mean()
    print(t.round(4).to_string())

    heat = single_feature_heat(df, [42, 0, 1])
    print("\n单特征 R² 热力图：")
    print(heat.round(3).to_string())

    conv = convergence(df42)
    print("\n收敛曲线末轮：")
    print(conv.groupby("cond").agg({"train_mse": "last", "test_mse": "last"}).round(4).to_string())

    tr_all = df42[df42["split"] == "train"]
    c0m = fit_c0(tr_all)
    pd.Series(c0m["coef"]).to_csv(OUT / "c0_coefficients.csv", header=["value"], encoding="utf-8-sig")
    pred_all = df42.copy()
    pred_all["m_pred"], pred_all["C0_pred"] = predict_c0(c0m, pred_all)
    pred_all["relerr_%"] = np.abs(pred_all["m_pred"] - pred_all["y"]) / pred_all["y"] * 100
    pred_all.to_csv(OUT / "c0_all_samples.csv", index=False, encoding="utf-8-sig")
    print("\nC0 显式模型：全216组 %.2f%%，测试66组 %.2f%%" %
          (pred_all["relerr_%"].mean(), pred_all.loc[pred_all.split == "test", "relerr_%"].mean()))

    ext = pd.DataFrame([
        dict(case="圆孔 d=2.0 mm", cond="不同孔径", pin=100, pann=20, d=2.0, w=np.nan, deq=np.nan, lam=np.nan, theta=np.nan, y_cfd=1.0473),
        dict(case="裂缝 w=0.15 mm, deq=2.0 mm", cond="不同裂缝", pin=100, pann=20, d=np.nan, w=0.15, deq=2.0, lam=np.nan, theta=np.nan, y_cfd=2.4795),
        dict(case="椭圆 λ=3", cond="不同椭圆度", pin=100, pann=20, d=np.nan, w=np.nan, deq=1.0, lam=3.0, theta=np.nan, y_cfd=0.37338),
        dict(case="倾角 θ=45°", cond="不同角度", pin=100, pann=20, d=2.0, w=np.nan, deq=np.nan, lam=np.nan, theta=45.0, y_cfd=1.4783),
    ])
    ext["m_pred"], ext["C0_pred"] = predict_c0(c0m, ext)
    ext["relerr_%"] = np.abs(ext["m_pred"] - ext["y_cfd"]) / ext["y_cfd"] * 100
    ext.to_csv(OUT / "external_cases.csv", index=False, encoding="utf-8-sig")
    print(ext[["case", "y_cfd", "C0_pred", "m_pred", "relerr_%"]].round(4).to_string(index=False))
    print("四算例平均相对误差 %.2f%%" % ext["relerr_%"].mean())

    augs = []
    for cond, cfg in COND_CFG.items():
        tr = df42[(df42["cond"] == cond) & (df42["split"] == "train")]
        a = augment_to(tr, cfg["feats"], cond_targets(df42)[cond])
        a["level"] = np.nan
        augs.append(a)
    aug_all = pd.concat(augs, ignore_index=True)
    aug_all.to_csv(OUT / "augmented_1296.csv", index=False, encoding="utf-8-sig")
    print("增强集", len(aug_all), "组")

    print("\n完成 ->", OUT)


if __name__ == "__main__":
    main()
