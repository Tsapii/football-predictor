"""A dashboardnak szánt JSON-ok előállítása (tippek, élő nyomkövetés, tanulási előzmények)."""
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import db, picks
from .config import LEAGUES
from .model import BINARY, CORE_BINARY, DERIVED

CTX_KEYS = {
    "h_pos": "home_pos", "a_pos": "away_pos", "h_gf5": "home_gf5", "h_ga5": "home_ga5",
    "a_gf5": "away_gf5", "a_ga5": "away_ga5", "h_ov25_10": "home_ov25", "a_ov25_10": "away_ov25",
    "h_ppg5": "home_ppg5", "a_ppg5": "away_ppg5", "h_elo": "home_elo", "a_elo": "away_elo",
    "h_rating5": "home_rating", "a_rating5": "away_rating", "exp_goals": "exp_goals",
    "dc_lam_h": "dc_lam_h", "dc_lam_a": "dc_lam_a",
    "h_miss_n": "home_miss_n", "a_miss_n": "away_miss_n", "h_miss_ga": "home_miss_ga", "a_miss_ga": "away_miss_ga",
}
MARKETS = list(BINARY) + list(DERIVED) + ["home", "draw", "away"]
# (magas, közepes) küszöb piaconként: a dashboard zöld/sárga sávja és az élő nyomkövetés "magabiztos tippje"
THRESHOLDS = {**{m: (0.70, 0.60) for m in CORE_BINARY},
              "home": (0.55, 0.42), "draw": (0.55, 0.42), "away": (0.55, 0.42),
              "btts_home": (0.40, 0.30), "btts_away": (0.35, 0.25),
              "home_o15": (0.50, 0.40), "home_o25": (0.40, 0.32), "home_o35": (0.25, 0.18),
              "away_o15": (0.40, 0.30), "away_o25": (0.30, 0.22), "away_o35": (0.18, 0.12),
              "home_u25": (0.30, 0.22), "home_u35": (0.50, 0.40), "away_u25": (0.20, 0.14), "away_u35": (0.35, 0.27)}


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if (math.isnan(v) or math.isinf(v)) else round(float(v), 3)
    if isinstance(v, np.integer):
        return int(v)
    return v


def store_predictions(con, df: pd.DataFrame, items: list[dict], now_iso: str):
    """A meccs kezdetéig minden futás felülírja; kezdés után a legutolsó tipp rögzül."""
    by_id = df.set_index("id")
    for it in items:
        row = by_id.loc[it["id"]]
        missing = {"home": [], "away": []}
        for team_id, name, reason in con.execute(
                "SELECT team_id, name, reason FROM injuries WHERE fixture_id = ? AND player_id > 0", (it["id"],)):
            side = "home" if team_id == row["home_id"] else "away" if team_id == row["away_id"] else None
            if side and len(missing[side]) < 6:
                missing[side].append(f"{name} ({reason})" if reason else name)
        payload = {"probs": it["probs"], "probs_base": it["probs_base"], "market": it["market"],
                   "source": it["source"], "missing": missing, "odds": it.get("odds"),
                   "ctx": {out: _clean(row[src]) for src, out in CTX_KEYS.items()}}
        db.save_prediction(con, it["id"], now_iso, payload)
    con.commit()


def _actuals(hg, ag):
    return {"over15": hg + ag > 1.5, "over25": hg + ag > 2.5, "over35": hg + ag > 3.5,
            "btts": hg > 0 and ag > 0, "home": hg > ag, "draw": hg == ag, "away": ag > hg,
            "btts_home": hg > 0 and ag > 0 and hg > ag, "btts_away": hg > 0 and ag > 0 and ag > hg,
            **{f"{s}_{k}{l}": w and (hg + ag > t) if k == "o" else w and (hg + ag < t)
               for s, w in (("home", hg > ag), ("away", ag > hg))
               for k, l, t in (("o", "15", 1.5), ("o", "25", 2.5), ("o", "35", 3.5), ("u", "25", 2.5), ("u", "35", 3.5))}}


def _live_track(settled: list[dict]):
    out = {}
    for m in MARKETS:
        ps = np.array([s["probs"][m] for s in settled if m in s["probs"]])
        ys = np.array([float(s["actual"][m]) for s in settled if m in s["probs"]])
        if len(ps) == 0:
            continue
        rec = {"n": int(len(ps)), "brier": round(float(np.mean((ps - ys) ** 2)), 4),
               "accuracy": round(float(np.mean((ps > 0.5) == (ys > 0.5))), 4) if m in BINARY else None}
        if m in CORE_BINARY:
            conf = np.maximum(ps, 1 - ps) >= 0.65
            rec["conf_n"] = int(conf.sum())
            rec["conf_hit"] = round(float(np.mean((ps[conf] > 0.5) == (ys[conf] > 0.5))), 4) if conf.any() else None
        else:
            top = ps >= THRESHOLDS[m][0]
            rec["conf_n"] = int(top.sum())
            rec["conf_hit"] = round(float(ys[top].mean()), 4) if top.any() else None
        out[m] = rec
    return out


def export(con, df: pd.DataFrame, items: list[dict], info: dict, demo: bool, export_dir: Path, now: datetime,
           stack_info: dict | None = None):
    export_dir.mkdir(parents=True, exist_ok=True)
    by_id = df.set_index("id")

    upcoming = []
    for it in sorted(items, key=lambda i: by_id.loc[i["id"], "ts"]):
        row = by_id.loc[it["id"]]
        stored = json.loads(con.execute("SELECT payload FROM predictions WHERE fixture_id=?", (it["id"],)).fetchone()[0])
        upcoming.append({
            "id": int(it["id"]), "ts": int(row["ts"]), "league_id": int(row["league_id"]),
            "league": LEAGUES.get(int(row["league_id"]), {}).get("name", str(row["league_id"])),
            "home": row["home_name"], "away": row["away_name"], "round": row["round"],
            "probs": stored["probs"], "probs_base": stored["probs_base"], "market": stored["market"],
            "source": stored["source"], "ctx": stored["ctx"], "missing": stored.get("missing"),
            "odds": stored.get("odds"),
        })

    q = con.execute(
        "SELECT p.fixture_id, p.payload, f.league_id, f.ts, f.home_name, f.away_name, f.hg, f.ag "
        "FROM predictions p JOIN fixtures f ON f.id = p.fixture_id "
        "WHERE f.status IN ('FT','AET','PEN') AND f.hg IS NOT NULL ORDER BY f.ts DESC").fetchall()
    settled = []
    for fid, payload, lid, ts, home, away, hg, ag in q:
        pl = json.loads(payload)
        settled.append({"id": fid, "ts": ts, "league": LEAGUES.get(lid, {}).get("name", str(lid)),
                        "home": home, "away": away, "score": f"{hg}-{ag}",
                        "probs": pl["probs"], "actual": _actuals(hg, ag)})

    if "error" not in info:
        db.add_history(con, now.isoformat(timespec="seconds"), {
            "n_train": info.get("n_train"),
            "brier_skill": {m: round(1 - h["brier"] / h["brier_base"], 4)
                            for m, h in info.get("holdout", {}).items() if h.get("brier_base")}})

    payload = {
        "generated_at": now.isoformat(timespec="seconds"), "demo": demo,
        "error": info.get("error"), "n_train": info.get("n_train"),
        "markets": {**BINARY, **DERIVED, "home": "Hazai győzelem", "draw": "Döntetlen", "away": "Vendég győzelem"},
        "thresholds": {m: list(t) for m, t in THRESHOLDS.items()},
        "leagues": sorted({u["league"] for u in upcoming}),
        "upcoming": upcoming, "settled": settled[:80],
        "live_track": _live_track(settled), "holdout": info.get("holdout", {}),
        "history": db.load_history(con),
        "odds": {"with_odds": sum(1 for u in upcoming if u["market"]), "stack": stack_info or {}},
        "picks": picks.run(con, upcoming, now),
        "health": json.loads(db.meta_get(con, "health", "null")),
        "tuning": {"cfg": info.get("cfg"), "tuned_at": db.meta_get(con, "tuned_at"),
                   "log": json.loads(db.meta_get(con, "tuning_log", "[]"))},
    }
    (export_dir / "predictions.json").write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return payload
