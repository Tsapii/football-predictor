"""Központi beállítások."""
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
DB_PATH = DATA_DIR / "football.db"
EXPORT_DIR = DOCS_DIR / "data"

API_BASE = "https://v3.football.api-sports.io"
API_KEY = os.environ.get("API_FOOTBALL_KEY", "")

# API-Football liga ID-k. A `python -m src.run --check` kiírja a neveket, hogy ellenőrizhesd őket.
LEAGUES = {
    2: {"name": "Bajnokok Ligája", "country": "Világ", "cup": True},
    3: {"name": "Európa-liga", "country": "Világ", "cup": True},
    39: {"name": "Premier League", "country": "Anglia", "cup": False},
    40: {"name": "Championship", "country": "Anglia", "cup": False},
    61: {"name": "Ligue 1", "country": "Franciaország", "cup": False},
    78: {"name": "Bundesliga", "country": "Németország", "cup": False},
    135: {"name": "Serie A", "country": "Olaszország", "cup": False},
    140: {"name": "La Liga", "country": "Spanyolország", "cup": False},
    271: {"name": "NB I", "country": "Magyarország", "cup": False},
}
CUP_IDS = {lid for lid, v in LEAGUES.items() if v["cup"]}


def current_season(now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    return now.year if now.month >= 7 else now.year - 1


# Hány lezárt szezont töltsünk le a jelenlegi mellé (több adat = jobb modell, több API-kérés egyszer)
HISTORY_SEASONS = int(os.environ.get("HISTORY_SEASONS", "4"))

# Napi/futásonkénti keret a meccsenkénti játékosértékelés-lekérésre (1 kérés / meccs).
# A backfill több futás alatt fokozatosan fejeződik be, a legfrissebb meccsekkel kezdve.
PLAYER_BUDGET = int(os.environ.get("PLAYER_BUDGET", "2500"))
# Meccsenkénti statisztika (xG, lövések): 1 kérés / meccs, a backfill néhány nap alatt fejeződik be.
STATS_BUDGET = int(os.environ.get("STATS_BUDGET", "2500"))
MIN_REMAINING_REQUESTS = 300  # ennyi napi kérést mindig meghagyunk

UPCOMING_DAYS = int(os.environ.get("UPCOMING_DAYS", "7"))

# Melyik bookmaker oddsait használjuk (API-Football ID, 8 = Bet365)
ODDS_BOOKMAKER = int(os.environ.get("ODDS_BOOKMAKER", "8"))
FINISHED = ("FT", "AET", "PEN")
