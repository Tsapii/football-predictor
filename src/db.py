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
"""

FIXTURE_COLS = ["id", "league_id", "season", "date", "ts", "status", "home_id", "home_name",
                "away_id", "away_name", "hg", "ag", "round"]


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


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
