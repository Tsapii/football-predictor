"""Modell: gradient boosting + logisztikus regresszió keveréke, minden piacra.

A beállítások (cfg) a heti automatikus tuningból jönnek (lásd tuning.py). Minden futáskor az összes
lezárt meccsből újratanul, előtte egy időrendi tesztkészleten (utolsó 20%) kiértékeli magát.
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import UPCOMING_DAYS
from .features import FEATURE_COLS

BINARY = {"over15": "Over 1.5", "over25": "Over 2.5", "over35": "Over 3.5", "btts": "Mindkét csapat lő gólt"}
MIN_HISTORY = 3
MIN_TRAIN_ROWS = 300

DEFAULT_CFG = {"max_depth": 3, "learning_rate": 0.04, "max_iter": 250, "min_samples_leaf": 50,
               "l2": 2.0, "w_gb": 0.5, "lr_C": 0.3, "features": "all"}


def cols_for(cfg: dict) -> list[str]:
    cols, f = list(FEATURE_COLS), cfg.get("features", "all")
    if f == "no_rating":
        cols = [c for c in cols if "rating" not in c]
    elif f == "no_squad":
        cols = [c for c in cols if "miss_" not in c]
    elif f == "no_table":
        cols = [c for c in cols if not any(k in c for k in ("_pos", "_ppg_t", "_gdpg_t", "_played_t", "pos_diff"))]
    return cols


class Blend:
    def __init__(self, cfg: dict | None = None):
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.w = float(self.cfg["w_gb"])

    def fit(self, X, y):
        c = self.cfg
        # Az olyan oszlopokat, amelyekben a tanítóadatban nincs legalább 2 különböző érték (pl. még
        # le nem töltött játékosértékelések -> csupa NaN), eldobjuk: a boosting hibára futna rájuk.
        self.cols = [k for k in X.columns if X[k].nunique(dropna=True) >= 2]
        self.gb = self.lr = None
        if not self.cols:
            self.lr = DummyClassifier(strategy="prior").fit(np.zeros((len(X), 1)), y)
            self.classes_ = self.lr.classes_
            return self
        X = X[self.cols]
        if self.w > 0:
            self.gb = HistGradientBoostingClassifier(
                max_depth=c["max_depth"], learning_rate=c["learning_rate"], max_iter=c["max_iter"],
                min_samples_leaf=c["min_samples_leaf"], l2_regularization=c["l2"], random_state=0).fit(X, y)
        if self.w < 1:
            self.lr = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                    LogisticRegression(C=c["lr_C"], max_iter=1000)).fit(X, y)
        self.classes_ = (self.gb or self.lr).classes_
        return self

    def predict_proba(self, X):
        if not self.cols:
            return self.lr.predict_proba(np.zeros((len(X), 1)))
        X = X[self.cols]
        if self.gb is None:
            return self.lr.predict_proba(X)
        if self.lr is None:
            return self.gb.predict_proba(X)
        return self.w * self.gb.predict_proba(X) + (1 - self.w) * self.lr.predict_proba(X)


def p1(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1.0)]


def proba3(model, X):
    """A modell csak a ténylegesen előforduló osztályokat ismeri; 3 oszlopra igazítjuk."""
    P = model.predict_proba(X)
    out = np.zeros((len(X), 3))
    for i, c in enumerate(model.classes_):
        out[:, int(c)] = P[:, i]
    return out


def _calibration(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.sum() >= 5:
            out.append({"p": round(float(p[m].mean()), 3), "actual": round(float(y[m].mean()), 3), "n": int(m.sum())})
    return out


def _binary_metrics(p, y, base):
    eps = 1e-12
    pc, bc = np.clip(p, eps, 1 - eps), np.clip(base, eps, 1 - eps)
    ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    ll_b = float(-np.mean(y * np.log(bc) + (1 - y) * np.log(1 - bc)))
    return {"n": int(len(y)), "brier": round(float(np.mean((p - y) ** 2)), 4),
            "brier_base": round(float(np.mean((base - y) ** 2)), 4),
            "logloss": round(ll, 4), "logloss_base": round(ll_b, 4),
            "accuracy": round(float(np.mean((p > 0.5) == (y > 0.5))), 4),
            "base_rate": round(float(y.mean()), 4), "calibration": _calibration(p, y)}


def _multi_metrics(P, y, base):
    Y = np.eye(3)[y.astype(int)]
    ll = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y.astype(int)], 1e-12, 1))))
    ll_b = float(-np.mean(np.log(np.clip(base[y.astype(int)], 1e-12, 1))))
    return {"n": int(len(y)), "brier": round(float(np.mean(np.sum((P - Y) ** 2, axis=1))), 4),
            "brier_base": round(float(np.mean(np.sum((base - Y) ** 2, axis=1))), 4),
            "logloss": round(ll, 4), "logloss_base": round(ll_b, 4),
            "accuracy": round(float(np.mean(P.argmax(axis=1) == y)), 4)}


def training_rows(df: pd.DataFrame) -> pd.DataFrame:
    ok = df["finished"] & (df["h_n"] >= MIN_HISTORY) & (df["a_n"] >= MIN_HISTORY)
    return df[ok].sort_values("ts")


def train_and_predict(df: pd.DataFrame, now_ts: int, cfg: dict | None = None):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    cols = cols_for(cfg)
    train = training_rows(df)
    upcoming = df[(df["status"] == "NS") & (df["ts"] > now_ts) & (df["ts"] <= now_ts + UPCOMING_DAYS * 86400)]
    info = {"n_train": int(len(train)), "holdout": {}, "cfg": cfg}
    if len(train) < MIN_TRAIN_ROWS:
        info["error"] = f"Kevés tanítóadat ({len(train)} meccs, kell legalább {MIN_TRAIN_ROWS})."
        return info, []

    X = train[cols]
    cut = int(len(train) * 0.8)
    Xtr, Xte = X.iloc[:cut], X.iloc[cut:]

    # 1) időrendi kiértékelés (a modell még nem látta a teszt meccseket)
    for m in BINARY:
        y = train[m].to_numpy()
        model = Blend(cfg).fit(Xtr, y[:cut])
        info["holdout"][m] = _binary_metrics(p1(model, Xte), y[cut:], float(y[:cut].mean()))
    y = train["result"].to_numpy()
    model = Blend(cfg).fit(Xtr, y[:cut])
    base = np.array([(y[:cut] == k).mean() for k in range(3)])
    info["holdout"]["result"] = _multi_metrics(proba3(model, Xte), y[cut:], base)

    # 2) végleges modellek az összes adaton
    preds = [{"id": int(r.id)} for r in upcoming.itertuples()]
    if len(upcoming):
        Xu = upcoming[cols]
        for m in BINARY:
            p = p1(Blend(cfg).fit(X, train[m].to_numpy()), Xu)
            for rec, v in zip(preds, p):
                rec[m] = float(v)
        P = proba3(Blend(cfg).fit(X, train["result"].to_numpy()), Xu)
        for rec, row in zip(preds, P):
            rec["home"], rec["draw"], rec["away"] = float(row[0]), float(row[1]), float(row[2])
    return info, preds
