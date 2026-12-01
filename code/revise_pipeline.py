# -*- coding: utf-8 -*-
"""
返修计算主脚本（审稿意见：先划分、后增强，杜绝合成样本跨集泄漏）

协议（新）
----------
1. 原始 CFD 样本 216 组（孔径60 + 裂缝60 + 椭圆度48 + 角度48）。
2. 以"原始样本"为单位，按几何档位分层，7:3 划分；seed=42 为主结果。
   每个几何档位 12 组，孔径/裂缝各 5 档、椭圆度/角度各 4 档。
   测试集 66 组（18/18/15/15），训练集 150 组（42/42/33/33）。
3. 仅对训练集做高斯增强（每样本 +5 条，共 6 倍，训练集 900 组）；
   测试集 66 组原始样本永不增强、永不见于训练。
4. 修正旧增强算法的两处缺陷：
   (a) 逐样本"整条特征向量"扰动，而不是逐列独立采样；
   (b) 标签由训练集内 k 近邻局部线性回归给出，而不是独立采样。
5. 5 个模型（LR / GBR / XGBoost / LightGBM / MLP）共用同一划分与增强集。
6. 另做 10 次不同随机种子划分，报告 mean±std。
7. 旧协议（先216×6增强→再随机7:3）在相同模型参数下复算，用于量化协议修正的影响。
8. §3.3 显式 C0 模型：仅在训练集原始样本上拟合（含压力修正项），
   给出 4 个非网格外部算例的预测值，等待 CFD 结果回填。
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import lightgbm as lgb
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]   # repository root
BASE = ROOT / "data" / "01_raw_cfd"
OUT = ROOT / "results" / "revise_pipeline"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

RNG_SEED = 42
AUG_FACTOR = 5
K_NN = 10
K_GAS, RS, T_GAS = 1.4, 519.6, 373.15
PHI = np.sqrt(K_GAS) * (2 / (K_GAS + 1)) ** ((K_GAS + 1) / (2 * (K_GAS - 1)))

COND_CFG = {
    "不同孔径": dict(file="diameter_60.csv", cols=["pin", "pann", "d", "y"],
                  feats=["pin", "pann", "d"], level="d"),
    "不同裂缝": dict(file="crack_width_60.csv", cols=["pin", "pann", "w", "deq", "y"],
                  feats=["pin", "pann", "w", "deq"], level="deq"),
    "不同椭圆度": dict(file="ellipticity_48.csv", cols=["pin", "pann", "lam", "y"],
                   feats=["pin", "pann", "lam"], level="lam"),
    "不同角度": dict(file="inclination_angle_48.csv", cols=["pin", "pann", "theta", "y"],
                  feats=["pin", "pann", "theta"], level="theta"),
}
MODELS = ["LR", "GBR", "XGBoost", "LightGBM", "MLP"]


# ----------------------------------------------------------------------------- data
def load_all():
    frames = []
    for cond, cfg in COND_CFG.items():
        df = pd.read_csv(BASE / cfg["file"], header=0, skiprows=[1])
        df.columns = cfg["cols"]
        for c in cfg["cols"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna().reset_index(drop=True)
        df["cond"] = cond
        df["sid"] = [f"{cond}-{i:03d}" for i in range(len(df))]
        df["level"] = df[cfg["level"]]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def stratified_split(df, seed):
    """以原始样本为单位、按几何档位分层的 7:3 划分。返回带 split 列的副本。"""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["split"] = "train"
    test_idx = []
    for _, sub in df.groupby("cond", sort=False):
        n = len(sub)
        n_test = int(np.ceil(0.3 * n))
        levels = sorted(sub["level"].unique())
        base, rem = divmod(n_test, len(levels))
        counts = {lv: base for lv in levels}
        for lv in rng.permutation(levels)[:rem]:
            counts[lv] += 1
        for lv in levels:
            idx = sub.index[sub["level"] == lv].to_numpy()
            test_idx.extend(rng.permutation(idx)[: counts[lv]])
    df.loc[test_idx, "split"] = "test"
    return df


# --------------------------------------------------------------- augmentation (new)
def augment_training(df_train, feats, factor=AUG_FACTOR, k=K_NN, seed=RNG_SEED):
    """对训练集逐样本整向量扰动 + 局部线性回归给标签。"""
    rng = np.random.default_rng(seed + 1000)
    X = df_train[feats].to_numpy(float)
    y = df_train["y"].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    lo, hi = X.min(0), X.max(0)
    Z = (X - mu) / sd

    rows, ys, src = [], [], []
    for i in range(len(X)):
        eps = rng.normal(0.0, 0.1, size=(factor, len(feats)))  # 0.1σ 扰动
        z_syn = Z[i] + eps
        x_syn = np.clip(mu + z_syn * sd, lo, hi)
        d = cdist(z_syn, Z)
        nn = np.argsort(d, axis=1)[:, :k]
        for row, idx in zip(x_syn, nn):
            lr = LinearRegression().fit(Z[idx], y[idx])
            yv = float(lr.predict(((row - mu) / sd).reshape(1, -1))[0])
            rows.append(row)
            ys.append(yv)
            src.append(df_train["sid"].iloc[i])

    syn = pd.DataFrame(rows, columns=feats)
    syn["y"] = np.clip(ys, y.min(), y.max())
    syn["cond"] = df_train["cond"].iloc[0]
    syn["source_sid"] = src
    syn["is_synth"] = 1
    syn["split"] = "train"
    syn["level"] = np.nan

    ori = df_train[feats + ["y", "cond", "sid", "split", "level"]].copy()
    ori = ori.rename(columns={"sid": "source_sid"})
    ori["is_synth"] = 0
    out = pd.concat([ori, syn], ignore_index=True)
    out["source_sid"] = out["source_sid"].fillna("")
    return out


# --------------------------------------------------------------- augmentation (old)
def augment_old(df_cond, feats, factor=AUG_FACTOR, seed=RNG_SEED):
    """旧代码逻辑：各列独立采样（含标签列），再拼接原始样本。仅用于协议对照。"""
    rng = np.random.default_rng(seed + 2000)
    n_gen = len(df_cond) * factor
    gen = {}
    for col in feats + ["y"]:
        v = df_cond[col].to_numpy(float)
        mu, sd = v.mean(), v.std()
        sd = 1e-4 if sd < 1e-8 else sd
        g = rng.normal(mu, 0.1 * sd, n_gen)
        gen[col] = np.clip(g, v.min(), v.max())
    out = pd.concat([df_cond[feats + ["y"]].reset_index(drop=True),
                     pd.DataFrame(gen)], ignore_index=True)
    return out


# ------------------------------------------------------------------------ models
def make_model(name, seed=RNG_SEED):
    if name == "LR":
        return LinearRegression()
    if name == "GBR":
        return GradientBoostingRegressor(n_estimators=120, learning_rate=0.1, max_depth=3,
                                         subsample=0.8, max_features=0.8, random_state=seed)
    if name == "XGBoost":
        return xgb.XGBRegressor(n_estimators=120, learning_rate=0.1, max_depth=3,
                                reg_alpha=0.0, reg_lambda=1.0, colsample_bytree=0.8,
                                subsample=0.8, random_state=seed, tree_method="hist",
                                n_jobs=4, verbosity=0)
    if name == "LightGBM":
        return lgb.LGBMRegressor(n_estimators=120, learning_rate=0.1, max_depth=3,
                                 num_leaves=8, colsample_bytree=0.8, subsample=0.8,
                                 subsample_freq=1, reg_lambda=1.0, min_child_samples=5,
                                 random_state=seed, n_jobs=4, verbose=-1)
    if name == "MLP":
        return MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                            alpha=1e-4, learning_rate_init=0.01, max_iter=3000,
                            random_state=seed)
    raise ValueError(name)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(R2=r2_score(y, p), MAE=mean_absolute_error(y, p),
                RMSE=float(np.sqrt(mean_squared_error(y, p))),
                MAPE=float(np.mean(np.abs((y - p) / y)) * 100))


def fit_eval(name, Xtr, ytr, Xte, yte):
    model = make_model(name)
    if name == "MLP":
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


# ------------------------------------------------------------------- protocol runs
def run_protocol(df_split, seed, tag, aug_new=True):
    """新划分协议：只用训练集增强，测试集原始。aug_new=False 时用旧增强算法（隔离划分效应）。"""
    recs, preds = [], []
    proto = "new" if aug_new else "mid"
    for cond, cfg in COND_CFG.items():
        feats = cfg["feats"]
        tr = df_split[(df_split["cond"] == cond) & (df_split["split"] == "train")]
        te = df_split[(df_split["cond"] == cond) & (df_split["split"] == "test")]
        aug = augment_training(tr, feats, seed=seed) if aug_new else augment_old(tr, feats, seed=seed)
        Xtr, ytr = aug[feats].to_numpy(float), aug["y"].to_numpy(float)
        Xte, yte = te[feats].to_numpy(float), te["y"].to_numpy(float)
        for m in MODELS:
            ptr, pte, _ = fit_eval(m, Xtr, ytr, Xte, yte)
            recs.append(dict(protocol=proto, seed=tag, cond=cond, model=m, split="train",
                             n=len(ytr), **metrics(ytr, ptr)))
            recs.append(dict(protocol=proto, seed=tag, cond=cond, model=m, split="test",
                             n=len(yte), **metrics(yte, pte)))
            preds.append(pd.DataFrame(dict(
                protocol=proto, seed=tag, cond=cond, model=m, split="test",
                sid=te["sid"].to_numpy(), y_true=yte, y_pred=pte,
                pin=te["pin"].to_numpy(), pann=te["pann"].to_numpy(),
                geom=te["level"].to_numpy())))
            preds.append(pd.DataFrame(dict(
                protocol=proto, seed=tag, cond=cond, model=m, split="train",
                sid="", y_true=ytr, y_pred=ptr,
                pin=aug["pin"].to_numpy(), pann=aug["pann"].to_numpy(),
                geom="")))
    return pd.DataFrame(recs), pd.concat(preds, ignore_index=True)


def run_old_protocol(df, seed=RNG_SEED):
    from sklearn.model_selection import train_test_split
    recs, preds = [], []
    for cond, cfg in COND_CFG.items():
        feats = cfg["feats"]
        sub = df[df["cond"] == cond]
        aug = augment_old(sub, feats, seed=seed)
        X, y = aug[feats].to_numpy(float), aug["y"].to_numpy(float)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, shuffle=True)
        for m in MODELS:
            ptr, pte, _ = fit_eval(m, Xtr, ytr, Xte, yte)
            recs.append(dict(protocol="old", seed=seed, cond=cond, model=m, split="train",
                             n=len(ytr), **metrics(ytr, ptr)))
            recs.append(dict(protocol="old", seed=seed, cond=cond, model=m, split="test",
                             n=len(yte), **metrics(yte, pte)))
            preds.append(pd.DataFrame(dict(
                protocol="old", seed=seed, cond=cond, model=m, split="test",
                sid="", y_true=yte, y_pred=pte, pin=np.nan, pann=np.nan, geom="")))
    return pd.DataFrame(recs), pd.concat(preds, ignore_index=True)


# ------------------------------------------------------------------- explicit C0
def m_theory(pin_MPa, area_mm2):
    return area_mm2 * 1e-6 * pin_MPa * 1e6 * PHI / np.sqrt(RS * T_GAS)


# 各工况的基准流通面积：孔径用 d，裂缝用 deq；椭圆度/角度在变几何时等效直径固定
FIXED_DEQ = {"不同椭圆度": 1.0, "不同角度": 2.0}


def base_area_mm2(cond, sub):
    if cond == "不同孔径":
        g = sub["d"].to_numpy(float)
    elif cond == "不同裂缝":
        g = sub["deq"].to_numpy(float)
    elif cond == "不同椭圆度":
        g = sub["deq"].fillna(FIXED_DEQ[cond]).to_numpy(float)
    else:
        g = sub["d"].fillna(FIXED_DEQ[cond]).to_numpy(float)
    return np.pi / 4 * g ** 2


def fit_c0(df_fit):
    n = len(df_fit)
    X = np.zeros((n, 3 * len(COND_CFG) + 2))
    log_c0 = np.empty(n)
    names = []
    for i, (cond, cfg) in enumerate(COND_CFG.items()):
        mask = (df_fit["cond"] == cond).to_numpy()
        g = df_fit.loc[mask, cfg["level"]].to_numpy(float)
        area = base_area_mm2(cond, df_fit.loc[mask])
        y = df_fit.loc[mask, "y"].to_numpy(float)
        mt = area * 1e-6 * df_fit.loc[mask, "pin"].to_numpy(float) * 1e6 * PHI / np.sqrt(RS * T_GAS)
        X[np.ix_(mask, [3 * i, 3 * i + 1, 3 * i + 2])] = np.c_[np.ones_like(g), g, g ** 2]
        log_c0[mask] = np.log(y / mt)
        names += [f"{cond}_a0", f"{cond}_a1", f"{cond}_a2"]
    X[:, -2] = np.log(df_fit["pin"].to_numpy(float) / 100)
    X[:, -1] = np.log(df_fit["pann"].to_numpy(float) / 20)
    names += ["b_pin", "b_pann"]
    beta, *_ = np.linalg.lstsq(X, log_c0, rcond=None)
    return dict(beta=beta, names=names, coef=dict(zip(names, beta)))


def predict_c0(model, df_pred):
    c0 = np.empty(len(df_pred))
    area = np.empty(len(df_pred))
    for cond, cfg in COND_CFG.items():
        mask = (df_pred["cond"] == cond).to_numpy()
        g = df_pred.loc[mask, cfg["level"]].to_numpy(float)
        logc0 = (model["coef"][f"{cond}_a0"] + model["coef"][f"{cond}_a1"] * g +
                 model["coef"][f"{cond}_a2"] * g ** 2 +
                 model["coef"]["b_pin"] * np.log(df_pred.loc[mask, "pin"].to_numpy(float) / 100) +
                 model["coef"]["b_pann"] * np.log(df_pred.loc[mask, "pann"].to_numpy(float) / 20))
        c0[mask] = np.exp(logc0)
        area[mask] = base_area_mm2(cond, df_pred.loc[mask])
    return c0 * (area * 1e-6) * df_pred["pin"].to_numpy(float) * 1e6 * PHI / np.sqrt(RS * T_GAS), c0


# --------------------------------------------------------------------------- main
def single_feature_scan(df, seeds):
    """单特征输入时各模型的测试集 R²（图3-3 数据），按种子平均。"""
    rows = []
    for s in seeds:
        d = stratified_split(df, s)
        for cond, cfg in COND_CFG.items():
            tr = d[(d["cond"] == cond) & (d["split"] == "train")]
            te = d[(d["cond"] == cond) & (d["split"] == "test")]
            aug = augment_training(tr, cfg["feats"], seed=s)
            for feat in cfg["feats"]:
                for m in MODELS:
                    _, pte, _ = fit_eval(m, aug[[feat]].to_numpy(float), aug["y"].to_numpy(float),
                                         te[[feat]].to_numpy(float), te["y"].to_numpy(float))
                    rows.append(dict(seed=s, cond=cond, feature=feat, model=m,
                                     R2=r2_score(te["y"], pte)))
    return pd.DataFrame(rows)


def main():
    df = load_all()
    print(f"原始样本 {len(df)} 组：" + ", ".join(f"{c}{n}" for c, n in df["cond"].value_counts().items()))

    df42 = stratified_split(df, RNG_SEED)
    print("主划分（seed=42）：")
    print(df42.groupby(["cond", "split"]).size().to_string())

    # 划分清单
    df42.sort_values(["cond", "split", "level", "pin", "pann"]).to_csv(
        OUT / "split_manifest_seed42.csv", index=False, encoding="utf-8-sig")

    # ---- 主结果（seed=42）
    met_new, pred_new = run_protocol(df42, RNG_SEED, tag=RNG_SEED)
    met_mid, _ = run_protocol(df42, RNG_SEED, tag=RNG_SEED, aug_new=False)
    met_old, pred_old = run_old_protocol(df)
    met_new.to_csv(OUT / "metrics_new.csv", index=False, encoding="utf-8-sig")
    met_mid.to_csv(OUT / "metrics_mid.csv", index=False, encoding="utf-8-sig")
    met_old.to_csv(OUT / "metrics_old.csv", index=False, encoding="utf-8-sig")
    pred_new[pred_new.split == "test"].to_csv(OUT / "predictions_test_new.csv", index=False,
                                              encoding="utf-8-sig")
    pred_new[pred_new.split == "train"].to_csv(OUT / "predictions_train_new.csv", index=False,
                                               encoding="utf-8-sig")

    # 汇总（四个工况合并）
    pooled = []
    for (proto, tag, m, sp), g in pd.concat([met_new, met_mid, met_old]).groupby(
            ["protocol", "seed", "model", "split"]):
        pooled.append(dict(protocol=proto, seed=tag, model=m, split=sp,
                           R2_mean=g["R2"].mean(), MAPE_mean=g["MAPE"].mean()))
    pd.DataFrame(pooled).to_csv(OUT / "metrics_pooled_mean.csv", index=False, encoding="utf-8-sig")

    # ---- 10 次种子
    seeds = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    recs = []
    for s in seeds:
        dfs = stratified_split(df, s)
        met_s, _ = run_protocol(dfs, s, tag=s)
        recs.append(met_s)
        print(f"  seed {s} 完成")
    met_seeds = pd.concat(recs, ignore_index=True)
    met_seeds.to_csv(OUT / "metrics_10seed.csv", index=False, encoding="utf-8-sig")
    agg = (met_seeds.groupby(["cond", "model", "split"])[["R2", "MAE", "RMSE", "MAPE"]]
           .agg(["mean", "std"]).reset_index())
    agg.columns = ["_".join([c for c in col if c]).strip("_") for col in agg.columns]
    agg.to_csv(OUT / "metrics_10seed_mean_std.csv", index=False, encoding="utf-8-sig")

    # ---- 单特征预测能力（图3-3）
    single_feature_scan(df, seeds).to_csv(OUT / "fig3_3_single_feature.csv", index=False,
                                          encoding="utf-8-sig")

    # ---- 增强集导出（seed 42）
    aug_all = []
    for cond, cfg in COND_CFG.items():
        tr = df42[(df42["cond"] == cond) & (df42["split"] == "train")]
        aug = augment_training(tr, cfg["feats"])
        aug["level"] = aug["level"].astype(str)
        aug_all.append(aug)
    pd.concat(aug_all, ignore_index=True).to_csv(
        OUT / "augmented_training_seed42.csv", index=False, encoding="utf-8-sig")

    # ---- 表2-1~2-4 统计（训练原始 vs 训练增强）
    stat_rows = []
    for cond, cfg in COND_CFG.items():
        tr = df42[(df42["cond"] == cond) & (df42["split"] == "train")]
        aug = augment_training(tr, cfg["feats"], seed=RNG_SEED)
        for col in cfg["feats"] + ["y"]:
            o, a = tr[col].to_numpy(float), aug[col].to_numpy(float)
            stat_rows.append(dict(cond=cond, var=col,
                                  ori_mean=o.mean(), ori_std=o.std(ddof=0),
                                  aug_mean=a.mean(), aug_std=a.std(ddof=0),
                                  ori_cv=o.std(ddof=0) / o.mean() * 100,
                                  aug_cv=a.std(ddof=0) / a.mean() * 100,
                                  cv_diff=abs(a.std(ddof=0) / a.mean() * 100 -
                                              o.std(ddof=0) / o.mean() * 100)))
    stats = pd.DataFrame(stat_rows)
    stats.to_csv(OUT / "table2_stats.csv", index=False, encoding="utf-8-sig")
    print(f"变异系数差值最大 {stats['cv_diff'].max():.2f}%")

    # ---- 显式 C0 模型（仅训练集原始样本）
    tr_all = df42[df42["split"] == "train"]
    c0m = fit_c0(tr_all)
    pd.Series(c0m["coef"]).to_csv(OUT / "c0_coefficients.csv", header=["value"], encoding="utf-8-sig")

    pred_all = df42.copy()
    pred_all["m_pred"], pred_all["C0_pred"] = predict_c0(c0m, pred_all)
    pred_all["relerr_%"] = np.abs(pred_all["m_pred"] - pred_all["y"]) / pred_all["y"] * 100
    pred_all.to_csv(OUT / "c0_all_samples.csv", index=False, encoding="utf-8-sig")
    print("\nC0 解析模型（全216组）平均相对误差 %.2f%%" % pred_all["relerr_%"].mean())
    print("           测试集66组平均相对误差 %.2f%%" % pred_all.loc[pred_all.split == "test", "relerr_%"].mean())

    # 经典 C0=0.8 对照
    area_all = np.concatenate([base_area_mm2(c, pred_all.loc[pred_all["cond"] == c])
                               for c in COND_CFG])
    m08 = 0.8 * m_theory(pred_all["pin"].to_numpy(float), area_all)
    print("           经典 C0=0.8 全216组平均相对误差 %.2f%%" %
          (np.abs(m08 - pred_all["y"]) / pred_all["y"] * 100).mean())

    # ---- 4 个非网格外部算例
    ext = pd.DataFrame([
        dict(case="圆孔 d=2.2 mm", cond="不同孔径", pin=90, pann=25, d=2.2, w=np.nan, deq=np.nan, lam=np.nan, theta=np.nan),
        dict(case="裂缝 w=0.18 mm, deq=2.2 mm", cond="不同裂缝", pin=90, pann=25, d=np.nan, w=0.18, deq=2.2, lam=np.nan, theta=np.nan),
        dict(case="椭圆 λ=4, deq=2.2 mm", cond="不同椭圆度", pin=90, pann=25, d=np.nan, w=np.nan, deq=2.2, lam=4.0, theta=np.nan),
        dict(case="倾角 θ=50°, d=2.2 mm", cond="不同角度", pin=90, pann=25, d=np.nan, w=np.nan, deq=np.nan, lam=np.nan, theta=50.0),
    ])
    ext["m_pred"], ext["C0_pred"] = predict_c0(c0m, ext)
    ext["y_cfd"] = np.nan
    ext.to_csv(OUT / "external_cases.csv", index=False, encoding="utf-8-sig")
    print("\n4 个外部算例（待回填 CFD 结果）：")
    print(ext[["case", "pin", "pann", "C0_pred", "m_pred"]].to_string(index=False))

    print("\n完成，结果目录：" + str(OUT))


if __name__ == "__main__":
    main()
