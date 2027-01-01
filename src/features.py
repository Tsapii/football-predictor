"""Jellemzők (feature-ök) számítása időrendben, adatszivárgás nélkül.

Minden meccs jellemzőit csak a meccs előtti állapotból számoljuk: csapatforma, tabella
(a meccsekből újraépítve), Elo, játékosértékelés-forma, pihenőnap, hiányzó kulcsjátékosok.

Kulcsjátékos: aki a csapat utolsó 8 meccsének legalább felében a pályán volt. Hiányzónak számít, aki
nem lépett pályára az adott meccsen (lezárt meccsnél), illetve akit a sérültlista megnevez (közelgő
meccsnél). A hiányzás súlyát az értékelése és a gól+gólpassz termelése adja.
"""
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from .config import FINISHED

ELO_START, ELO_K, ELO_HOME = 1500.0, 20.0, 60.0

SIDE_KEYS = ["n", "gf5", "ga5", "gf10", "ga10", "ov25_10", "btts10", "ppg5", "vgf5", "vga5",
             "rest", "rating5", "elo", "pos", "ppg_t", "gdpg_t", "played_t", "miss_n", "miss_imp", "miss_ga", "att", "dfn",
             "xgf5", "xga5", "xgf10", "xga10", "sf10", "sa10", "sotf10", "sota10"]
SHARED_KEYS = ["elo_diff", "pos_diff", "exp_goals", "lg_goals", "is_cup", "dc_lam_h", "dc_lam_a",
               "dc_over15", "dc_over25", "dc_over35", "dc_btts", "dc_home", "dc_draw", "dc_away", "exp_xg"]
XG_PREFIXES = ("xg", "sf", "sa", "sotf", "sota")  # a meccsstatisztikából jövő jellemzők (lásd model.cols_for)
FEATURE_COLS = [f"{s}_{k}" for s in ("h", "a") for k in SIDE_KEYS] + SHARED_KEYS


SQUAD_WINDOW, MIN_SQUAD_MATCHES, REGULAR_SHARE = 8, 4, 0.5

# Poisson-erősség: csapatonként támadó (att) és védekezési gyengeség (dfn) log-skálán, meccsről meccsre
# frissítve a Poisson log-likelihood gradiensével; kis visszahúzással 0 felé (régi meccsek hatása csökken).
DC_ETA, DC_SHRINK, DC_CLIP = 0.02, 0.003, 1.5
_FACT = np.array([math.factorial(i) for i in range(13)], dtype=float)
_K = np.arange(13)


def _poisson_probs(lh: float, la: float) -> dict:
    """Piaci valószínűségek két független Poisson-eloszlású gólszámból."""
    ph = np.exp(-lh) * lh ** _K / _FACT
    pa = np.exp(-la) * la ** _K / _FACT
    grid = np.outer(ph, pa)
    home, draw, away = np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()
    tot = home + draw + away
    big_l = lh + la
    cdf = np.exp(-big_l) * np.cumsum(big_l ** _K / _FACT)  # P(összes gól <= k)
    return {"dc_over15": 1 - cdf[1], "dc_over25": 1 - cdf[2], "dc_over35": 1 - cdf[3],
            "dc_btts": (1 - np.exp(-lh)) * (1 - np.exp(-la)),
            "dc_home": home / tot, "dc_draw": draw / tot, "dc_away": away / tot}


def _mean(vals):
    return float(np.mean(vals)) if len(vals) else np.nan


def _nmean(vals):
    """Átlag a hiányzó (NaN) értékek nélkül; ha nincs érték, NaN."""
    v = [x for x in vals if x == x]
    return float(np.mean(v)) if v else np.nan


def _regulars(dq) -> dict | None:
    """Rendszeres játékosok az utolsó meccsek alapján: {id: (súly, gól+gólpassz meccsenként)}."""
    n = len(dq)
    if n < MIN_SQUAD_MATCHES:
        return None
    agg: dict = {}
    for match in dq:
        for pid, (mins, rating, ga) in match.items():
            a = agg.setdefault(pid, [0.0, 0.0, 0.0, 0.0])  # perc, értékelés*perc, értékelt perc, g+a
            a[0] += mins
            a[3] += ga
            if rating is not None:
                a[1] += rating * mins
                a[2] += mins
    out = {}
    for pid, (mins, rsum, rmin, ga) in agg.items():
        share = mins / (90.0 * n)
        if share >= REGULAR_SHARE:
            rating = rsum / rmin if rmin > 0 else 6.5
            out[pid] = (share * rating / 7.0, ga * 90.0 / mins * share)
    return out


def _missing(regulars: dict | None, absent_ids) -> tuple:
    if regulars is None or absent_ids is None:
        return np.nan, np.nan, np.nan
    miss = [regulars[p] for p in regulars if p in absent_ids]
    return float(len(miss)), float(sum(m[0] for m in miss)), float(sum(m[1] for m in miss))


def build_features(fx: pd.DataFrame, ratings: dict, cup_ids: set, players: dict | None = None,
                   injuries: tuple | None = None, stats: dict | None = None) -> pd.DataFrame:
    players = players or {}
    stats = stats or {}
    xhist = defaultdict(lambda: deque(maxlen=10))  # (xG+, xG-, lövés+, lövés-, kapura+, kapura-), hiány: NaN
    inj, inj_checked = injuries or ({}, set())
    att, dfn = defaultdict(float), defaultdict(float)
    glob = [0.0, 0.0, 0]  # hazai gólok, vendég gólok, meccsek (az összes ligában)
    squad = defaultdict(lambda: deque(maxlen=SQUAD_WINDOW))  # csapat -> utolsó meccsek {játékos: (perc, értékelés, g+a)}
    fx = fx.sort_values(["ts", "id"]).reset_index(drop=True)
    hist = defaultdict(lambda: deque(maxlen=10))  # (gf, ga, pont, ts, hazai?)
    rhist = defaultdict(lambda: deque(maxlen=5))  # utolsó 5 játékosértékelés-átlag
    last_ts = {}
    elo = defaultdict(lambda: ELO_START)
    table = defaultdict(dict)  # (liga, szezon) -> csapat -> [lejátszott, pont, lőtt, kapott]
    lg = defaultdict(lambda: [0, 0])  # (liga, szezon) -> [gólok, meccsek]
    rows = []

    for r in fx.itertuples(index=False):
        key = (r.league_id, r.season)
        tb = table[key]
        ranking = sorted(tb.items(), key=lambda kv: (-kv[1][1], -(kv[1][2] - kv[1][3]), -kv[1][2]))
        pos_map = {t: i + 1 for i, (t, _) in enumerate(ranking)}
        f = {"id": r.id}

        for side, team, is_home in (("h", r.home_id, True), ("a", r.away_id, False)):
            h = list(hist[team])
            l5, l10 = h[-5:], h
            ven = [x for x in h if x[4] == is_home][-5:]
            f[f"{side}_n"] = len(h)
            f[f"{side}_gf5"] = _mean([x[0] for x in l5])
            f[f"{side}_ga5"] = _mean([x[1] for x in l5])
            f[f"{side}_gf10"] = _mean([x[0] for x in l10])
            f[f"{side}_ga10"] = _mean([x[1] for x in l10])
            f[f"{side}_ov25_10"] = _mean([float(x[0] + x[1] > 2.5) for x in l10])
            f[f"{side}_btts10"] = _mean([float(x[0] > 0 and x[1] > 0) for x in l10])
            f[f"{side}_ppg5"] = _mean([x[2] for x in l5])
            f[f"{side}_vgf5"] = _mean([x[0] for x in ven])
            f[f"{side}_vga5"] = _mean([x[1] for x in ven])
            f[f"{side}_rest"] = min((r.ts - last_ts[team]) / 86400.0, 21.0) if team in last_ts else np.nan
            f[f"{side}_rating5"] = _mean(list(rhist[team]))
            f[f"{side}_elo"] = elo[team]
            xh = list(xhist[team])
            for nm, i in (("xgf", 0), ("xga", 1)):
                f[f"{side}_{nm}5"] = _nmean([x[i] for x in xh[-5:]])
                f[f"{side}_{nm}10"] = _nmean([x[i] for x in xh])
            for nm, i in (("sf10", 2), ("sa10", 3), ("sotf10", 4), ("sota10", 5)):
                f[f"{side}_{nm}"] = _nmean([x[i] for x in xh])
            regs = _regulars(squad[team])
            if (r.id, team) in players:  # a meccs tényleges összeállítása ismert
                absent = set(regs or ()) - {x[0] for x in players[(r.id, team)]}
            elif r.id in inj_checked:  # közelgő meccs: a sérültlista alapján
                absent = inj.get((r.id, team), set())
            else:
                absent = None
            f[f"{side}_miss_n"], f[f"{side}_miss_imp"], f[f"{side}_miss_ga"] = _missing(regs, absent)
            f[f"{side}_pos"] = pos_map.get(team, np.nan)
            t = tb.get(team)
            if t and t[0] > 0:
                f[f"{side}_ppg_t"] = t[1] / t[0]
                f[f"{side}_gdpg_t"] = (t[2] - t[3]) / t[0]
                f[f"{side}_played_t"] = t[0]
            else:
                f[f"{side}_ppg_t"] = f[f"{side}_gdpg_t"] = np.nan
                f[f"{side}_played_t"] = 0

        f["elo_diff"] = f["h_elo"] + ELO_HOME - f["a_elo"]
        f["pos_diff"] = f["h_pos"] - f["a_pos"]
        f["exp_goals"] = np.nanmean([f["h_gf10"], f["a_ga10"]]) + np.nanmean([f["a_gf10"], f["h_ga10"]]) \
            if not (np.isnan(f["h_gf10"]) or np.isnan(f["a_gf10"])) else np.nan
        goals, n = lg[key]
        f["lg_goals"] = goals / n if n >= 5 else np.nan
        f["is_cup"] = int(r.league_id in cup_ids)
        f["exp_xg"] = (f["h_xgf10"] + f["a_xga10"]) / 2 + (f["a_xgf10"] + f["h_xga10"]) / 2  # NaN, ha bármelyik hiányzik

        # Poisson-erősség: várható gólok és az ebből számolt piaci valószínűségek
        base = goals / (2 * n) if n >= 5 else (sum(glob[:2]) / (2 * glob[2]) if glob[2] >= 20 else 1.35)
        hfa = float(np.sqrt((glob[0] + 10) / (glob[1] + 10))) if glob[2] >= 20 else 1.12
        lam_h = float(np.clip(base * hfa * np.exp(att[r.home_id] + dfn[r.away_id]), 0.1, 5.0))
        lam_a = float(np.clip(base / hfa * np.exp(att[r.away_id] + dfn[r.home_id]), 0.1, 5.0))
        f["h_att"], f["h_dfn"], f["a_att"], f["a_dfn"] = att[r.home_id], dfn[r.home_id], att[r.away_id], dfn[r.away_id]
        f["dc_lam_h"], f["dc_lam_a"] = lam_h, lam_a
        f.update(_poisson_probs(lam_h, lam_a))
        rows.append(f)

        # --- állapot frissítése (csak lezárt meccs után) ---
        if r.status in FINISHED and pd.notna(r.hg) and pd.notna(r.ag):
            hg, ag = int(r.hg), int(r.ag)
            hp = 3 if hg > ag else 1 if hg == ag else 0
            ap = 3 if ag > hg else 1 if hg == ag else 0
            hist[r.home_id].append((hg, ag, hp, r.ts, True))
            hist[r.away_id].append((ag, hg, ap, r.ts, False))
            last_ts[r.home_id] = last_ts[r.away_id] = r.ts
            sh, sa = stats.get((r.id, r.home_id)), stats.get((r.id, r.away_id))
            if sh and sa:  # mindkét csapat statisztikája megvan
                nn = lambda v: np.nan if v is None else float(v)
                xh_, xa_ = [nn(v) for v in sh], [nn(v) for v in sa]
                xhist[r.home_id].append((xh_[0], xa_[0], xh_[1], xa_[1], xh_[2], xa_[2]))
                xhist[r.away_id].append((xa_[0], xh_[0], xa_[1], xh_[1], xa_[2], xh_[2]))
            exp_h = 1 / (1 + 10 ** (-(elo[r.home_id] + ELO_HOME - elo[r.away_id]) / 400))
            score = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
            delta = ELO_K * (np.log(abs(hg - ag) + 1) + 1) * (score - exp_h)
            elo[r.home_id] += delta
            elo[r.away_id] -= delta
            for team, gf, ga, pts in ((r.home_id, hg, ag, hp), (r.away_id, ag, hg, ap)):
                e = tb.setdefault(team, [0, 0, 0, 0])
                e[0] += 1; e[1] += pts; e[2] += gf; e[3] += ga
            lg[key][0] += hg + ag
            lg[key][1] += 1
            glob[0] += hg; glob[1] += ag; glob[2] += 1
            for team_a, team_d, scored, lam in ((r.home_id, r.away_id, hg, lam_h), (r.away_id, r.home_id, ag, lam_a)):
                err = scored - lam
                att[team_a] = float(np.clip(att[team_a] * (1 - DC_SHRINK) + DC_ETA * err, -DC_CLIP, DC_CLIP))
                dfn[team_d] = float(np.clip(dfn[team_d] * (1 - DC_SHRINK) + DC_ETA * err, -DC_CLIP, DC_CLIP))
            for team in (r.home_id, r.away_id):
                rt = ratings.get((r.id, team))
                if rt is not None:
                    rhist[team].append(rt)
                if (r.id, team) in players:
                    squad[team].append({p: (m, rt_, g + a) for p, m, rt_, g, a in players[(r.id, team)]})

    out = fx.merge(pd.DataFrame(rows), on="id")
    fin = out["status"].isin(FINISHED) & out["hg"].notna() & out["ag"].notna()
    tot = out["hg"] + out["ag"]
    out["over15"] = np.where(fin, (tot > 1.5).astype(float), np.nan)
    out["over25"] = np.where(fin, (tot > 2.5).astype(float), np.nan)
    out["over35"] = np.where(fin, (tot > 3.5).astype(float), np.nan)
    out["btts"] = np.where(fin, ((out["hg"] > 0) & (out["ag"] > 0)).astype(float), np.nan)
    home_win, away_win = out["hg"] > out["ag"], out["ag"] > out["hg"]
    targets = {"btts_home": (out["hg"] > 0) & (out["ag"] > 0) & home_win,
               "btts_away": (out["hg"] > 0) & (out["ag"] > 0) & away_win}
    for line, key in ((1.5, "15"), (2.5, "25"), (3.5, "35")):
        targets[f"home_o{key}"] = home_win & (tot > line)
        targets[f"away_o{key}"] = away_win & (tot > line)
    for name, cond in targets.items():
        out[name] = np.where(fin, cond.astype(float), np.nan)
    out["result"] = np.where(fin, np.where(out["hg"] > out["ag"], 0, np.where(out["hg"] == out["ag"], 1, 2)), np.nan)
    out["finished"] = fin
    return out
