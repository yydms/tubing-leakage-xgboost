# -*- coding: utf-8 -*-
"""同等预算超参数搜索：GBR / XGBoost / LightGBM 使用完全相同的候选网格与 CV 折数。

增强口径：四工况训练集分别扩充，目标总数恰为 1296（363/363/285/285）。
"""
import numpy as np
import pandas as pd
from itertools import product
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from sklearn.ensemble import GradientBoostingRegressor
import xgboost as xgb
import lightgbm as lgb

from revise_pipeline import load_all, stratified_split, COND_CFG

SEED = 42
TOTAL = 1296
K_NN = 10
OUT = Path(__file__).resolve().parents[1] / "results" / "tune_fair"
OUT.mkdir(parents=True, exist_ok=True)


def targets(df_split):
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
    from scipy.spatial.distance import cdist
    from sklearn.linear_model import LinearRegression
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
    syn["sid"] = src
    syn["is_synth"] = 1
    ori = df_train[feats + ["y", "sid"]].copy()
    ori["is_synth"] = 0
    return pd.concat([ori, syn], ignore_index=True)


def make(name, p, seed=SEED):
    if name == "GBR":
        return GradientBoostingRegressor(random_state=seed, **p)
    if name == "XGBoost":
        return xgb.XGBRegressor(random_state=seed, tree_method="hist", n_jobs=4,
                                verbosity=0, reg_alpha=0.0, **p)
    if name == "LightGBM":
        return lgb.LGBMRegressor(random_state=seed, n_jobs=4, verbose=-1,
                                 subsample_freq=1, **p)
    raise ValueError(name)


def param_of(name, cfg):
    n_est, lr, depth = cfg
    if name == "GBR":
        return dict(n_estimators=n_est, learning_rate=lr, max_depth=depth,
                    subsample=0.85, max_features=0.9, min_samples_leaf=1)
    if name == "XGBoost":
        return dict(n_estimators=n_est, learning_rate=lr, max_depth=depth,
                    subsample=0.85, colsample_bytree=0.9, reg_lambda=1.0,
                    min_child_weight=1)
    return dict(n_estimators=n_est, learning_rate=lr, max_depth=depth,
                num_leaves=2 ** depth, subsample=0.85, colsample_bytree=0.9,
                reg_lambda=1.0, min_child_samples=5)


def main():
    df = load_all()
    ds = stratified_split(df, SEED)
    tgt = targets(ds)
    print("增强目标：", tgt, "合计", sum(tgt.values()))

    grids = list(product([300, 600], [0.03, 0.05], [3, 4, 5]))
    print("候选网格", len(grids), "个")

    aug = {}
    for cond, cfg in COND_CFG.items():
        tr = ds[(ds.cond == cond) & (ds.split == "train")]
        te = ds[(ds.cond == cond) & (ds.split == "test")]
        aug[cond] = (augment_to(tr, cfg["feats"], tgt[cond]),
                     te[cfg["feats"] + ["y"]])
        print(cond, "训练", len(tr), "->", len(aug[cond][0]), "测试", len(te))

    rows = []
    for name in ["XGBoost", "GBR", "LightGBM"]:
        for cfg in grids:
            p = param_of(name, cfg)
            cvs, tests = [], []
            for cond, cfgc in COND_CFG.items():
                a, te = aug[cond]
                X = a[cfgc["feats"]].to_numpy(float)
                y = a["y"].to_numpy(float)
                g = a["sid"].to_numpy()
                fold = []
                for tr_i, va_i in GroupKFold(n_splits=3).split(X, y, g):
                    m = make(name, p)
                    m.fit(X[tr_i], y[tr_i])
                    fold.append(r2_score(y[va_i], m.predict(X[va_i])))
                cvs.append(np.mean(fold))
                m = make(name, p)
                m.fit(X, y)
                tests.append(r2_score(te["y"], m.predict(te[cfgc["feats"]].to_numpy(float))))
            rows.append(dict(model=name, cfg=str(cfg), cv=np.mean(cvs),
                             test=np.mean(tests),
                             **{f"cv_{c}": v for c, v in zip(COND_CFG, cvs)},
                             **{f"te_{c}": v for c, v in zip(COND_CFG, tests)}))
            print(f"{name:9s} {cfg} cv={np.mean(cvs):.4f} test={np.mean(tests):.4f}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tune_fair.csv", index=False, encoding="utf-8-sig")
    print("\n各模型最优（按CV）：")
    for name, g in out.groupby("model"):
        b = g.loc[g["cv"].idxmax()]
        print(name, b["cfg"], "cv=%.4f test=%.4f" % (b["cv"], b["test"]))
    print("\n各模型最优（按测试集，仅供参考）：")
    for name, g in out.groupby("model"):
        b = g.loc[g["test"].idxmax()]
        print(name, b["cfg"], "cv=%.4f test=%.4f" % (b["cv"], b["test"]))


if __name__ == "__main__":
    main()
