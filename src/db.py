"""SQLite tárolás."""
import json
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS fixtures(
  id INTEGER PRIMARY KEY, league_id INTEGER, season INTEGER, date TEXT, ts INTEGER, status TEXT,
  home_id INTEGER, home_name TEXT, away_id INTEGER, away_name TEXT, hg INTEGER, ag INTEGER, round TEXT);
CREATE INDEX IF NOT EXISTS ix_fx_ts ON fixtures(ts);
CREATE TABLE IF NOT EXISTS team_ratings(
  fixture_id INTEGER, team_id INTEGER, avg_rating REAL, PRIMARY KEY(fixture_id, team_id));
CREATE TABLE IF NOT EXISTS players_done(fixture_id INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS predictions(fixture_id INTEGER PRIMARY KEY, created_at TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS history(run_at TEXT PRIMARY KEY, payload TEXT);
CREATE TABLE IF NOT EXISTS player_matches(
  fixture_id INTEGER, team_id INTEGER, player_id INTEGER, minutes INTEGER, rating REAL,
  goals INTEGER, assists INTEGER, PRIMARY KEY(fixture_id, team_id, player_id));
CREATE TABLE IF NOT EXISTS match_stats(
  fixture_id INTEGER, team_id INTEGER, xg REAL, shots INTEGER, sot INTEGER, PRIMARY KEY(fixture_id, team_id));
CREATE TABLE IF NOT EXISTS stats_done(fixture_id INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS injuries(
  fixture_id INTEGER, team_id INTEGER, player_id INTEGER, name TEXT, reason TEXT,
  PRIMARY KEY(fixture_id, team_id, player_id));
"""

FIXTURE_COLS = ["id", "league_id", "season", "date", "ts", "status", "home_id", "home_name",
                "away_id", "away_name", "hg", "ag", "round"]


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    _migrate(con)
    return con


def _migrate(con):
    """Egyszeri migráció: a játékos-szintű adat bevezetése előtt "kész"-nek jelölt meccseket újra le kell tölteni."""
    if meta_get(con, "squad_v1"):
        return
    con.execute("DELETE FROM players_done WHERE fixture_id NOT IN (SELECT DISTINCT fixture_id FROM player_matches)")
    meta_set(con, "squad_v1", "1")


def upsert_fixtures(con, rows: list[dict]):
    sql = (f"INSERT OR REPLACE INTO fixtures({','.join(FIXTURE_COLS)}) "
           f"VALUES({','.join(':' + c for c in FIXTURE_COLS)})")
    con.executemany(sql, rows)
    con.commit()


def fixtures_df(con) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM fixtures ORDER BY ts, id", con)


def ratings_map(con) -> dict[tuple[int, int], float]:
    cur = con.execute("SELECT fixture_id, team_id, avg_rating FROM team_ratings")
    return {(f, t): r for f, t, r in cur.fetchall()}


def players_map(con) -> dict[tuple[int, int], list[tuple]]:
    """(meccs, csapat) -> [(játékos, percek, értékelés, gól, gólpassz)] azokról, akik pályára léptek."""
    out: dict[tuple[int, int], list[tuple]] = {}
    for f, t, p, m, r, g, a in con.execute(
            "SELECT fixture_id, team_id, player_id, minutes, rating, goals, assists FROM player_matches WHERE minutes > 0"):
        out.setdefault((f, t), []).append((p, m, r, g or 0, a or 0))
    return out


def stats_map(con) -> dict[tuple[int, int], tuple]:
    """(meccs, csapat) -> (xG, lövések, kapura lövések); ami hiányzik, None."""
    return {(f, t): (xg, sh, sot) for f, t, xg, sh, sot in
            con.execute("SELECT fixture_id, team_id, xg, shots, sot FROM match_stats")}


def injuries_map(con) -> tuple[dict[tuple[int, int], set], set]:
    """Sérült/eltiltott játékosok közelgő meccsekre + azon meccsek, ahol a lekérdezés megtörtént."""
    inj: dict[tuple[int, int], set] = {}
    checked: set = set()
    for f, t, p in con.execute("SELECT fixture_id, team_id, player_id FROM injuries"):
        if p == 0:
            checked.add(f)
        else:
            inj.setdefault((f, t), set()).add(p)
    return inj, checked


def meta_get(con, key, default=None):
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def meta_set(con, key, value):
    con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, str(value)))
    con.commit()


def save_prediction(con, fixture_id: int, created_at: str, payload: dict):
    con.execute("INSERT OR REPLACE INTO predictions(fixture_id, created_at, payload) VALUES(?,?,?)",
                (fixture_id, created_at, json.dumps(payload)))


def add_history(con, run_at: str, payload: dict):
    con.execute("INSERT OR REPLACE INTO history(run_at, payload) VALUES(?,?)", (run_at, json.dumps(payload)))
    con.commit()


def load_history(con, limit=60) -> list[dict]:
    rows = con.execute("SELECT run_at, payload FROM history ORDER BY run_at DESC LIMIT ?", (limit,)).fetchall()
    return [{"run_at": r, **json.loads(p)} for r, p in reversed(rows)]
