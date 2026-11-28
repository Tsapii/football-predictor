"""Adatletöltés az API-Football-ról (inkrementálisan)."""
import time
from datetime import datetime

from . import db
from .config import FINISHED, LEAGUES, MIN_REMAINING_REQUESTS


def parse_fixture(x: dict) -> dict:
    f, t, s, g = x["fixture"], x["teams"], x["score"], x["goals"]
    status = f["status"]["short"]
    ft = s.get("fulltime") or {}
    hg, ag = ft.get("home"), ft.get("away")  # 90 perces eredmény (hosszabbítás nélkül)
    if hg is None and status == "FT":
        hg, ag = g.get("home"), g.get("away")
    ts = int(f["timestamp"]) if f.get("timestamp") else int(datetime.fromisoformat(f["date"]).timestamp())
    return {
        "id": f["id"], "league_id": x["league"]["id"], "season": x["league"]["season"],
        "date": f["date"], "ts": ts, "status": status,
        "home_id": t["home"]["id"], "home_name": t["home"]["name"],
        "away_id": t["away"]["id"], "away_name": t["away"]["name"],
        "hg": hg if status in FINISHED else None, "ag": ag if status in FINISHED else None,
        "round": x["league"].get("round"),
    }


def update_fixtures(api, con, seasons: list[int], current: int, log=print):
    """Ligánként/szezononként 1 kérés. A lezárt szezonokat csak egyszer töltjük le."""
    for league_id, info in LEAGUES.items():
        for season in seasons:
            key = f"complete:{league_id}:{season}"
            if season < current and db.meta_get(con, key):
                continue
            resp = api.get("fixtures", league=league_id, season=season)
            rows = [parse_fixture(x) for x in resp]
            if rows:
                db.upsert_fixtures(con, rows)
            if season < current and rows:
                db.meta_set(con, key, "1")
            log(f"  {info['name']} {season}: {len(rows)} meccs")


def update_player_ratings(api, con, budget: int, log=print):
    """Lezárt meccsenként 1 kérés: a csapat kezdő/becserélt játékosainak percekkel súlyozott átlag értékelése."""
    todo = con.execute(
        "SELECT id FROM fixtures WHERE status IN ('FT','AET','PEN') "
        "AND id NOT IN (SELECT fixture_id FROM players_done) ORDER BY ts DESC LIMIT ?", (budget,)
    ).fetchall()
    done = 0
    for (fid,) in todo:
        if api.remaining is not None and api.remaining < MIN_REMAINING_REQUESTS:
            log(f"  napi keret közel a határhoz ({api.remaining}), leállok")
            break
        resp = api.get("fixtures/players", fixture=fid)
        for entry in resp:
            team_id = entry["team"]["id"]
            num = den = 0.0
            for p in entry.get("players", []):
                st = (p.get("statistics") or [{}])[0]
                games, goals = st.get("games") or {}, st.get("goals") or {}
                rating, minutes = games.get("rating"), games.get("minutes") or 0
                if minutes > 0:
                    con.execute(
                        "INSERT OR REPLACE INTO player_matches(fixture_id, team_id, player_id, minutes, rating, goals, assists) "
                        "VALUES(?,?,?,?,?,?,?)",
                        (fid, team_id, p["player"]["id"], minutes, float(rating) if rating is not None else None,
                         goals.get("total") or 0, goals.get("assists") or 0))
                if rating is None or minutes <= 0:
                    continue
                num += float(rating) * minutes
                den += minutes
            if den > 0:
                con.execute("INSERT OR REPLACE INTO team_ratings(fixture_id, team_id, avg_rating) VALUES(?,?,?)",
                            (fid, team_id, num / den))
        con.execute("INSERT OR REPLACE INTO players_done(fixture_id) VALUES(?)", (fid,))
        done += 1
        if done % 100 == 0:
            con.commit()
        time.sleep(0.2)  # percenkénti limit védelem
    con.commit()
    remaining = con.execute(
        "SELECT COUNT(*) FROM fixtures WHERE status IN ('FT','AET','PEN') "
        "AND id NOT IN (SELECT fixture_id FROM players_done)").fetchone()[0]
    log(f"  játékos-értékelések: {done} meccs most, még hátra: {remaining}")


def update_injuries(api, con, now_ts: int, days: int, log=print):
    """Közelgő meccsenként 1 kérés: ki hiányzik (sérült/eltiltott). Minden futáskor frissítjük."""
    ids = [r[0] for r in con.execute(
        "SELECT id FROM fixtures WHERE status = 'NS' AND ts > ? AND ts <= ? ORDER BY ts",
        (now_ts, now_ts + days * 86400))]
    n_players = 0
    for fid in ids:
        resp = api.get("injuries", fixture=fid)
        con.execute("DELETE FROM injuries WHERE fixture_id = ?", (fid,))
        for x in resp:
            player, team = x.get("player") or {}, x.get("team") or {}
            if player.get("id") and team.get("id"):
                con.execute("INSERT OR REPLACE INTO injuries(fixture_id, team_id, player_id, name, reason) VALUES(?,?,?,?,?)",
                            (fid, team["id"], player["id"], player.get("name") or "", player.get("reason") or player.get("type") or ""))
                n_players += 1
        con.execute("INSERT OR REPLACE INTO injuries(fixture_id, team_id, player_id, name, reason) VALUES(?,?,?,?,?)",
                    (fid, 0, 0, "", "checked"))  # jelző: a lekérdezés megtörtént
        time.sleep(0.2)
    con.commit()
    log(f"  sérültek: {len(ids)} meccs, {n_players} hiányzó játékos")


def check_leagues(api, log=print):
    for league_id in LEAGUES:
        resp = api.get("leagues", id=league_id)
        if resp:
            l, c = resp[0]["league"], resp[0]["country"]
            log(f"  {league_id}: {l['name']} ({c['name']})")
        else:
            log(f"  {league_id}: NEM TALÁLHATÓ")
