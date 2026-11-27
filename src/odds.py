"""Bookmaker oddsok lekérése és a piac által beárazott valószínűségek (vig nélkül)."""
from .config import LEAGUES

# API-Football fogadási piac ID-k: 1 = Match Winner, 5 = Goals Over/Under, 8 = Both Teams Score
LINES = (("1.5", "15"), ("2.5", "25"), ("3.5", "35"))


def parse_odds(entry: dict) -> dict | None:
    bookmakers = entry.get("bookmakers") or []
    if not bookmakers:
        return None
    out = {}
    for bet in bookmakers[0].get("bets", []):
        vals = {v["value"]: float(v["odd"]) for v in bet.get("values", []) if v.get("odd")}
        if bet["id"] == 1:
            out.update(home=vals.get("Home"), draw=vals.get("Draw"), away=vals.get("Away"))
        elif bet["id"] == 5:
            for line, k in LINES:
                out["over" + k] = vals.get("Over " + line)
                out["under" + k] = vals.get("Under " + line)
        elif bet["id"] == 8:
            out.update(btts_yes=vals.get("Yes"), btts_no=vals.get("No"))
    return {k: v for k, v in out.items() if v} or None


def fetch_odds(api, season: int, bookmaker: int, log=print) -> dict[int, dict]:
    """A közelgő meccsek oddsai ligánként (lapozva). Fixture ID -> odds szótár."""
    result = {}
    for league_id, info in LEAGUES.items():
        try:
            rows = api.get_paged("odds", league=league_id, season=season, bookmaker=bookmaker)
        except RuntimeError as e:
            log(f"  odds hiba ({info['name']}): {e}")
            continue
        n = 0
        for entry in rows:
            o = parse_odds(entry)
            if o:
                result[entry["fixture"]["id"]] = o
                n += 1
        log(f"  {info['name']}: {n} meccs odds")
    return result


def _pair(a, b):
    return (1 / a) / (1 / a + 1 / b) if a and b else None


def implied(o: dict) -> dict:
    """Piaci valószínűségek a bookmaker árrésének (overround) levonása után."""
    out = {}
    for m, (k1, k2) in {"over15": ("over15", "under15"), "over25": ("over25", "under25"),
                        "over35": ("over35", "under35"), "btts": ("btts_yes", "btts_no")}.items():
        v = _pair(o.get(k1), o.get(k2))
        if v is not None:
            out[m] = round(v, 4)
    if all(o.get(k) for k in ("home", "draw", "away")):
        inv = [1 / o[k] for k in ("home", "draw", "away")]
        s = sum(inv)
        out.update(home=round(inv[0] / s, 4), draw=round(inv[1] / s, 4), away=round(inv[2] / s, 4))
    return out
