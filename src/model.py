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
from .features import FEATURE_COLS, XG_PREFIXES

CORE_BINARY = ["over15", "over25", "over35", "btts"]  # a hangolás és az odds-integráció ezekre épül
BINARY = {"over15": "Over 1.5", "over25": "Over 2.5", "over35": "Over 3.5", "btts": "Mindkét csapat lő gólt",
          "btts_home": "Mindkét csapat lő gólt + hazai győzelem", "btts_away": "Mindkét csapat lő gólt + vendég győzelem",
          "home_o15": "Hazai győzelem + Over 1.5", "home_o25": "Hazai győzelem + Over 2.5", "home_o35": "Hazai győzelem + Over 3.5",
          "away_o15": "Vendég győzelem + Over 1.5", "away_o25": "Vendég győzelem + Over 2.5", "away_o35": "Vendég győzelem + Over 3.5"}
# Ezeket nem külön modell adja: a győzelem és a megfelelő Over-kombináció különbsége (pl. hazai nyer + Under 2.5 =
# hazai győzelem - hazai győzelem + Over 2.5), így a tippek garantáltan összhangban vannak.
DERIVED = {"home_u25": "Hazai győzelem + Under 2.5", "home_u35": "Hazai győzelem + Under 3.5",
           "away_u25": "Vendég győzelem + Under 2.5", "away_u35": "Vendég győzelem + Under 3.5"}
MIN_HISTORY = 3
MIN_TRAIN_ROWS = 300

DEFAULT_CFG = {"max_depth": 3, "learning_rate": 0.04, "max_iter": 250, "min_samples_leaf": 50,
               "l2": 2.0, "w_gb": 0.5, "lr_C": 0.3, "features": "all", "use_xg": True}


def cols_for(cfg: dict) -> list[str]:
    cols, f = list(FEATURE_COLS), cfg.get("features", "all")
    if not cfg.get("use_xg", True):
        cols = [c for c in cols if not (c[2:].startswith(XG_PREFIXES) or c == "exp_xg")]
    if f == "no_rating":
        cols = [c for c in cols if "rating" not in c]
    elif f == "no_dc":
        cols = [c for c in cols if not (c.startswith("dc_") or c[2:] in ("att", "dfn"))]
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


def make_coherent(p: dict) -> dict:
    """A külön tanult piacok valószínűségei nem mondhatnak ellent egymásnak (pl. a "mindkét csapat lő és
    hazai nyer" nem lehet több, mint a "mindkét csapat lő" vagy a hazai győzelem)."""
    q = dict(p)

    def cap(k, *ups):
        if k in q:
            for u in ups:
                if u in q:
                    q[k] = min(q[k], q[u])

    cap("over25", "over15"); cap("over35", "over25")
    for side in ("home", "away"):  # a győzelem + gólszám kombinációk egymásba ágyazottak és a győzelemnél nem nagyobbak
        cap(f"{side}_o15", side, "over15"); cap(f"{side}_o25", side, "over25", f"{side}_o15")
        cap(f"{side}_o35", side, "over35", f"{side}_o25")
    cap("btts_home", "btts", "home", "home_o25", "over25"); cap("btts_away", "btts", "away", "away_o25", "over25")
    if all(k in q for k in ("btts_home", "btts_away", "btts")):
        tot = q["btts_home"] + q["btts_away"]
        if tot > q["btts"] and tot > 0:
            f = q["btts"] / tot
            q["btts_home"] *= f
            q["btts_away"] *= f
    for side in ("home", "away"):  # származtatott piacok: győzelem mínusz a megfelelő Over-kombináció
        for line in ("25", "35"):
            if side in q and f"{side}_o{line}" in q:
                q[f"{side}_u{line}"] = max(q[side] - q[f"{side}_o{line}"], 0.0)
    return q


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


CAL_MIN_ROWS = 300


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_calibrator(X, y, cfg, end: int, multi: bool):
    """Platt-skálázás a mintán kívüli (időrendi) előrejelzéseken az [0:end) szakaszon.

    Két egymás utáni szeletet jósol meg a megelőző adatból tanuló modellel, és ezekre illeszt egy kis
    logisztikus regressziót, amely a nyers valószínűségeket a ténylegesen megfigyelt gyakoriságokhoz igazítja."""
    start = int(end * 0.55)
    if end - start < CAL_MIN_ROWS:
        return None
    mid = (start + end) // 2
    ps, ys = [], []
    for a, b in ((start, mid), (mid, end)):
        model = Blend(cfg).fit(X.iloc[:a], y[:a])
        ps.append(proba3(model, X.iloc[a:b]) if multi else p1(model, X.iloc[a:b]))
        ys.append(y[a:b])
    p, yy = np.concatenate(ps), np.concatenate(ys)
    if multi:
        lr = LogisticRegression(C=100, max_iter=500).fit(np.log(np.clip(p, 1e-4, 1)), yy.astype(int))
    else:
        lr = LogisticRegression(C=100).fit(_logit(p).reshape(-1, 1), yy)
    return lr, multi


def apply_calibrator(cal, p):
    lr, multi = cal
    if not multi:
        return lr.predict_proba(_logit(p).reshape(-1, 1))[:, list(lr.classes_).index(1.0)]
    P = lr.predict_proba(np.log(np.clip(p, 1e-4, 1)))
    out = np.zeros((len(p), 3))
    for i, c in enumerate(lr.classes_):
        out[:, int(c)] = P[:, i]
    return out / out.sum(axis=1, keepdims=True)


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
    use_cal = {}

    # 1) időrendi kiértékelés (a modell még nem látta a teszt meccseket); a kalibrációt csak akkor
    #    használjuk az adott piacon, ha ezen a teszten mérhetően javít
    for m in BINARY:
        y = train[m].to_numpy()
        raw = p1(Blend(cfg).fit(Xtr, y[:cut]), Xte)
        cal = fit_calibrator(X, y, cfg, cut, False) if m in CORE_BINARY else None
        p, used = raw, False
        if cal is not None:
            pc = apply_calibrator(cal, raw)
            if np.mean((pc - y[cut:]) ** 2) < np.mean((raw - y[cut:]) ** 2) - 1e-4:
                p, used = pc, True
        use_cal[m] = used
        met = _binary_metrics(p, y[cut:], float(y[:cut].mean()))
        met["calibrated"] = used
        met["brier_raw"] = round(float(np.mean((raw - y[cut:]) ** 2)), 4)
        info["holdout"][m] = met
    y = train["result"].to_numpy()
    raw = proba3(Blend(cfg).fit(Xtr, y[:cut]), Xte)
    cal = fit_calibrator(X, y, cfg, cut, True)
    P, used = raw, False
    if cal is not None:
        Pc, Y = apply_calibrator(cal, raw), np.eye(3)[y[cut:].astype(int)]
        if np.mean(np.sum((Pc - Y) ** 2, axis=1)) < np.mean(np.sum((raw - Y) ** 2, axis=1)) - 1e-4:
            P, used = Pc, True
    use_cal["result"] = used
    base = np.array([(y[:cut] == k).mean() for k in range(3)])
    met = _multi_metrics(P, y[cut:], base)
    met["calibrated"] = used
    met["brier_raw"] = round(float(np.mean(np.sum((raw - np.eye(3)[y[cut:].astype(int)]) ** 2, axis=1))), 4)
    info["holdout"]["result"] = met

    # 2) végleges modellek az összes adaton
    preds = [{"id": int(r.id)} for r in upcoming.itertuples()]
    if len(upcoming):
        Xu = upcoming[cols]
        for m in BINARY:
            y = train[m].to_numpy()
            p = p1(Blend(cfg).fit(X, y), Xu)
            if use_cal[m]:
                cal = fit_calibrator(X, y, cfg, len(train), False)
                if cal is not None:
                    p = apply_calibrator(cal, p)
            for rec, v in zip(preds, p):
                rec[m] = float(v)
        y = train["result"].to_numpy()
        P = proba3(Blend(cfg).fit(X, y), Xu)
        if use_cal["result"]:
            cal = fit_calibrator(X, y, cfg, len(train), True)
            if cal is not None:
                P = apply_calibrator(cal, P)
        for rec, row in zip(preds, P):
            rec["home"], rec["draw"], rec["away"] = float(row[0]), float(row[1]), float(row[2])
    return info, preds
