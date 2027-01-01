"""Heti automatikus modellválasztás.

Hetente egyszer véletlenszerűen kipróbál néhány modellbeállítást (és jellemzőkészletet), három időrendi
(walk-forward) szeleten összeméri őket az alapmodellhez képest, és csak akkor vált, ha a jelenlegi
beállításnál mérhetően jobbat talál (így a zaj nem kavarja a modellt).
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import db
from .model import CORE_BINARY, DEFAULT_CFG, Blend, cols_for, p1, proba3, training_rows

TUNE_EVERY_DAYS = 7
N_CANDIDATES = 16
MIN_TUNE_ROWS = 600
MIN_GAIN = 0.0005  # ennyivel kell jobbnak lennie a jelenlegi beállításnál

SPACE = {
    "max_depth": [2, 3, 4],
    "learning_rate": [0.03, 0.06],
    "max_iter": [150, 300],
    "min_samples_leaf": [30, 60, 100],
    "l2": [1.0, 3.0],
    "w_gb": [0.0, 0.3, 0.5, 0.7, 1.0],
    "lr_C": [0.1, 0.3, 1.0],
    "features": ["all", "no_rating", "no_table", "no_squad", "no_dc"],
    "use_xg": [True, False],
}
FOLDS = [(0.55, 0.70), (0.70, 0.85), (0.85, 1.0)]


def load_cfg(con) -> dict:
    raw = db.meta_get(con, "model_cfg")
    return {**DEFAULT_CFG, **(json.loads(raw) if raw else {})}


def evaluate(train: pd.DataFrame, cfg: dict) -> float:
    """Átlagos Brier-javulás az alapmodellhez (osztályarányok) képest, 3 időrendi szeleten, 5 piacon."""
    cols, n, skills = cols_for(cfg), len(train), []
    for a, b in FOLDS:
        ia, ib = int(n * a), int(n * b)
        Xtr, Xte = train[cols].iloc[:ia], train[cols].iloc[ia:ib]
        for m in CORE_BINARY:
            y = train[m].to_numpy()
            p = p1(Blend(cfg).fit(Xtr, y[:ia]), Xte)
            yt = y[ia:ib]
            skills.append(1 - np.mean((p - yt) ** 2) / np.mean((y[:ia].mean() - yt) ** 2))
        y = train["result"].to_numpy()
        P = proba3(Blend(cfg).fit(Xtr, y[:ia]), Xte)
        yt = y[ia:ib].astype(int)
        base = np.array([(y[:ia] == k).mean() for k in range(3)])
        Y = np.eye(3)[yt]
        skills.append(1 - np.mean(np.sum((P - Y) ** 2, axis=1)) / np.mean(np.sum((base - Y) ** 2, axis=1)))
    return float(np.mean(skills))


def _sample(rng) -> dict:
    return {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}


def maybe_tune(con, df: pd.DataFrame, now: datetime, force: bool = False, log=print):
    """Visszaadja a használandó cfg-t. Ha esedékes, lefuttatja a keresést és elmenti az eredményt."""
    cfg = load_cfg(con)
    last = db.meta_get(con, "tuned_at")
    if last and not force and (now - datetime.fromisoformat(last)).days < TUNE_EVERY_DAYS:
        return cfg
    train = training_rows(df)
    if len(train) < MIN_TUNE_ROWS:
        log(f"  tuning kihagyva (kevés adat: {len(train)} < {MIN_TUNE_ROWS})")
        return cfg
    rng = np.random.default_rng(int(now.strftime("%Y%m%d")))
    cands = [cfg] + [_sample(rng) for _ in range(N_CANDIDATES)]
    scores = [evaluate(train, c) for c in cands]
    best = int(np.argmax(scores))
    switched = best != 0 and scores[best] > scores[0] + MIN_GAIN
    if switched:
        cfg = {**DEFAULT_CFG, **cands[best]}
        db.meta_set(con, "model_cfg", json.dumps(cfg))
    entry = {"at": now.isoformat(timespec="seconds"), "tested": len(cands), "current_score": round(scores[0], 4),
             "best_score": round(scores[best], 4), "switched": bool(switched), "cfg": cfg}
    log_list = json.loads(db.meta_get(con, "tuning_log", "[]"))
    db.meta_set(con, "tuning_log", json.dumps((log_list + [entry])[-12:]))
    db.meta_set(con, "tuned_at", now.isoformat(timespec="seconds"))
    log(f"  tuning: {len(cands)} jelölt, jelenlegi {scores[0]:+.4f}, legjobb {scores[best]:+.4f}, "
        f"{'VÁLTÁS' if switched else 'marad'}")
    return cfg
