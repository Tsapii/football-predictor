"""Szintetikus demó adat: az API nélkül kipróbálható a teljes pipeline és a dashboard."""
from datetime import datetime, timedelta, timezone

import numpy as np

from . import db

DEMO_LEAGUES = [39, 78, 271]


def _round_robin(ids):
    ids = list(ids)
    n = len(ids)
    rounds = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = ids[i], ids[n - 1 - i]
            pairs.append((a, b) if (r + i) % 2 == 0 else (b, a))
        rounds.append(pairs)
        ids = [ids[0]] + [ids[-1]] + ids[1:-1]
    return rounds + [[(b, a) for a, b in rd] for rd in rounds]


def fake_odds(preds: list[dict], seed: int = 3) -> dict:
    """Szintetikus oddsok a közelgő meccsekre (csak a demó dashboardhoz): a modell tippje + zaj + 5-6% árrés."""
    rng = np.random.default_rng(seed)
    out = {}
    for p in preds:
        def q(x):
            return float(np.clip(x * np.exp(rng.normal(0, 0.07)), 0.03, 0.97))

        o = {}
        for k in ("15", "25", "35"):
            x = q(p["over" + k])
            o["over" + k], o["under" + k] = round(1 / (x * 1.05), 2), round(1 / ((1 - x) * 1.05), 2)
        x = q(p["btts"])
        o["btts_yes"], o["btts_no"] = round(1 / (x * 1.05), 2), round(1 / ((1 - x) * 1.05), 2)
        r = np.array([q(p["home"]), q(p["draw"]), q(p["away"])])
        r = r / r.sum()
        o["home"], o["draw"], o["away"] = (round(float(1 / (v * 1.06)), 2) for v in r)
        out[p["id"]] = o
    return out


def populate(con, current_season: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc)
    fid, tid = 900000, 5000
    for lid in DEMO_LEAGUES:
        teams = {}
        for k in range(16):
            tid += 1
            teams[tid] = {"name": f"Demó {lid}-{k + 1}", "atk": rng.normal(0, 0.25), "dfn": rng.normal(0, 0.25)}
        for season in range(current_season - 2, current_season + 1):
            for t in teams.values():  # szezononkénti erőviszony-változás
                t["atk"] += rng.normal(0, 0.05)
                t["dfn"] += rng.normal(0, 0.05)
            # a jelenlegi szezon 15. fordulója "most + 2 nap"
            start = now + timedelta(days=2) - timedelta(weeks=15) - timedelta(days=365 * (current_season - season))
            rating_rows, fixtures = [], []
            for k, rd in enumerate(_round_robin(teams)):
                date = start + timedelta(weeks=k)
                for h, a in rd:
                    fid += 1
                    finished = date < now
                    lam_h = 1.45 * np.exp(teams[h]["atk"] + teams[a]["dfn"])
                    lam_a = 1.15 * np.exp(teams[a]["atk"] + teams[h]["dfn"])
                    hg, ag = (int(rng.poisson(lam_h)), int(rng.poisson(lam_a))) if finished else (None, None)
                    fixtures.append({
                        "id": fid, "league_id": lid, "season": season, "date": date.isoformat(),
                        "ts": int(date.timestamp()), "status": "FT" if finished else "NS",
                        "home_id": h, "home_name": teams[h]["name"], "away_id": a, "away_name": teams[a]["name"],
                        "hg": hg, "ag": ag, "round": f"Regular Season - {k + 1}"})
                    if finished:
                        for t, x, y in ((h, teams[h]["atk"], teams[h]["dfn"]), (a, teams[a]["atk"], teams[a]["dfn"])):
                            rating_rows.append((fid, t, float(6.6 + 0.8 * (x - y) + rng.normal(0, 0.15))))
            db.upsert_fixtures(con, fixtures)
            con.executemany("INSERT OR REPLACE INTO team_ratings(fixture_id, team_id, avg_rating) VALUES(?,?,?)",
                            rating_rows)
    con.commit()
