"""Belépési pont.

  python -m src.run             # éles: adatfrissítés -> tuning -> tanulás -> odds -> tippek -> dashboard JSON
  python -m src.run --check     # liga ID-k ellenőrzése
  python -m src.run --demo      # szintetikus adattal (API kulcs nélkül)
"""
import argparse
from datetime import datetime, timezone

from . import db, demo, export, odds, stack, tuning
from .api import ApiFootball
from .config import (API_KEY, CUP_IDS, DATA_DIR, DB_PATH, EXPORT_DIR, HISTORY_SEASONS, ODDS_BOOKMAKER,
                     PLAYER_BUDGET, UPCOMING_DAYS, current_season)
from .features import build_features
from .model import train_and_predict
from .update import check_leagues, update_fixtures, update_injuries, update_player_ratings


def log(msg):
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-update", action="store_true", help="API hívás nélkül, csak a meglévő adatból")
    ap.add_argument("--force-tune", action="store_true", help="a heti tuning azonnali lefuttatása")
    ap.add_argument("--player-budget", type=int, default=PLAYER_BUDGET)
    args = ap.parse_args()

    now = datetime.now(timezone.utc)
    season = current_season(now)

    if args.check:
        check_leagues(ApiFootball(API_KEY), log)
        return

    api = None
    if args.demo:
        path = DATA_DIR / "demo.db"
        path.unlink(missing_ok=True)
        con = db.connect(path)
        log("Demó adat generálása...")
        demo.populate(con, season)
    else:
        con = db.connect(DB_PATH)
        if not args.no_update:
            api = ApiFootball(API_KEY)
            seasons = list(range(season - HISTORY_SEASONS, season + 1))
            log(f"Meccsek letöltése ({seasons[0]}–{season})...")
            update_fixtures(api, con, seasons, season, log)
            log("Játékosértékelések...")
            try:
                update_player_ratings(api, con, args.player_budget, log)
            except Exception as e:  # nem kritikus: a tanítás a meglévő adattal folytatódik
                con.commit()
                log(f"FIGYELEM: a játékosértékelések letöltése megszakadt: {e}")
            log("Sérültek...")
            try:
                update_injuries(api, con, int(now.timestamp()), UPCOMING_DAYS, log)
            except Exception as e:  # nem kritikus: sérültadat nélkül a hiányzó-jellemzők hiányoznak
                con.commit()
                log(f"FIGYELEM: a sérültek letöltése megszakadt: {e}")

    fx = db.fixtures_df(con)
    log(f"Adatbázis: {len(fx)} meccs, ebből lezárt: {int(fx['hg'].notna().sum())}")
    df = build_features(fx, db.ratings_map(con), CUP_IDS, db.players_map(con), db.injuries_map(con))

    log("Modellválasztás...")
    cfg = tuning.maybe_tune(con, df, now, force=args.force_tune, log=log)

    log("Tanulás és tippek...")
    info, preds = train_and_predict(df, int(now.timestamp()), cfg)
    if "error" in info:
        log(f"FIGYELEM: {info['error']}")
    else:
        for m, h in info["holdout"].items():
            skill = 1 - h["brier"] / h["brier_base"]
            log(f"  {m:7s} teszt: Brier {h['brier']:.4f} (alap {h['brier_base']:.4f}, javulás {skill:+.1%}), "
                f"pontosság {h['accuracy']:.1%}, n={h['n']}")

    log("Oddsok...")
    if args.demo:
        odds_map = demo.fake_odds(preds)
    elif api is not None:
        odds_map = odds.fetch_odds(api, season, ODDS_BOOKMAKER, log)
    else:
        odds_map = {}
    models, stack_info = stack.fit(con)
    for m, s in stack_info.items():
        log(f"  {m:7s} odds-integráció: {s['method']} (n={s['n']})")
    items = stack.apply(preds, odds_map, models, stack_info)
    if api is not None:
        log(f"API kérések ebben a futásban: {api.requests_made}, napi hátralévő: {api.remaining}")

    export.store_predictions(con, df, items, now.isoformat(timespec="seconds"))
    out = export.export(con, df, items, info, args.demo, EXPORT_DIR, now, stack_info)
    log(f"Kész: {len(out['upcoming'])} jövőbeli meccs tippje ({out['odds']['with_odds']} oddsszal), "
        f"{len(out['settled'])} lezárt nyomkövetve -> {EXPORT_DIR / 'predictions.json'}")


if __name__ == "__main__":
    main()
