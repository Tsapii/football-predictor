"""Belépési pont.

  python -m src.run             # éles: adatfrissítés -> tuning -> tanulás -> odds -> tippek -> dashboard JSON
  python -m src.run --check     # liga ID-k ellenőrzése
  python -m src.run --demo      # szintetikus adattal (API kulcs nélkül)
"""
import argparse
import json
import sys
from datetime import datetime, timezone

from . import db, demo, export, odds, stack, tuning
from .api import ApiFootball, QuotaExceeded
from .config import (API_KEY, CUP_IDS, DATA_DIR, DB_PATH, EXPORT_DIR, HISTORY_SEASONS, ODDS_BOOKMAKER,
                     PLAYER_BUDGET, STATS_BUDGET, UPCOMING_DAYS, current_season)
from .features import build_features
from .model import train_and_predict
from .update import (check_leagues, update_fixtures, update_injuries, update_match_stats,
                     update_player_ratings)


QUOTA_FLOOR = 50   # ennyi kérés alatt nem is próbálkozunk
RESERVE = 600      # a játékos-letöltés ennyit hagy meg a sérültekre, oddsokra és tartalékra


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
    problems: list[str] = []  # letöltési hibák: ha van, a futás piros lesz és a dashboardon figyelmeztetés jelenik meg
    status: dict[str, str] = {}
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
            remaining = api.refresh_quota()
            log(f"API napi keret: még {remaining} kérés" if remaining is not None else "API napi keret: ismeretlen")
            dead = remaining is not None and remaining <= QUOTA_FLOOR  # elfogyott: csak a meglévő adatból dolgozunk
            if dead:
                log("FIGYELEM: a napi API-keret gyakorlatilag elfogyott, a letöltést kihagyom (a tanítás a meglévő adattal fut).")

            def step(name, fn, *a):
                """Egy letöltési lépés; hiba esetén a futás a meglévő adattal folytatódik. True, ha elfogyott a keret."""
                try:
                    fn(*a)
                    status[name] = "ok"
                    return False
                except QuotaExceeded as e:
                    con.commit()
                    status[name] = "quota"
                    log(f"FIGYELEM: {name}: elfogyott a napi API-keret ({e}). A további letöltést kihagyom.")
                    if name == "meccsek":
                        problems.append(f"a napi API-keret elfogyott a meccsletöltés előtt ({e})")
                    return True
                except Exception as e:  # nem kritikus: a tanítás a meglévő adattal folytatódik, de a futás piros lesz
                    con.commit()
                    status[name] = "fail"
                    log(f"FIGYELEM: {name} megszakadt: {e}")
                    problems.append(f"{name}: {str(e)[:200]}")
                    return False

            if not dead:
                seasons = list(range(season - HISTORY_SEASONS, season + 1))
                log(f"Meccsek letöltése ({seasons[0]}–{season})...")
                dead = step("meccsek", update_fixtures, api, con, seasons, season, log)
            if not dead:
                log("Játékosértékelések...")
                # a keretből meghagyjuk a sérültekre, oddsokra és tartalékra szánt részt
                budget = args.player_budget if api.remaining is None else max(0, min(args.player_budget, api.remaining - RESERVE))
                dead = step("játékosértékelések", update_player_ratings, api, con, budget, log)
            if not dead:
                log("Meccsstatisztika (xG, lövések)...")
                budget = max(0, min(STATS_BUDGET, api.remaining - RESERVE)) if api.remaining is not None else STATS_BUDGET
                dead = step("meccsstatisztika", update_match_stats, api, con, budget, int(now.timestamp()), log)
            if not dead:
                log("Sérültek...")
                dead = step("sérültek", update_injuries, api, con, int(now.timestamp()), UPCOMING_DAYS, log)
            if status.get("meccsek") == "ok":
                db.meta_set(con, "fixtures_ok_at", now.isoformat(timespec="seconds"))
            if dead:
                api.remaining = 0  # az odds-lekérést is kihagyjuk

    fx = db.fixtures_df(con)
    log(f"Adatbázis: {len(fx)} meccs, ebből lezárt: {int(fx['hg'].notna().sum())}")
    df = build_features(fx, db.ratings_map(con), CUP_IDS, db.players_map(con), db.injuries_map(con),
                          db.stats_map(con))

    log("Modellválasztás...")
    if status.get("meccsek") in ("fail", "quota"):
        log("  tuning kihagyva: a meccsletöltés nem sikerült, nincs új adat")
        cfg = tuning.load_cfg(con)
    else:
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
    elif api is not None and api.remaining != 0:
        odds_map = odds.fetch_odds(api, season, ODDS_BOOKMAKER, log)
    else:
        odds_map = {}
    models, stack_info = stack.fit(con)
    for m, s in stack_info.items():
        log(f"  {m:7s} odds-integráció: {s['method']} (n={s['n']})")
    items = stack.apply(preds, odds_map, models, stack_info)
    for it in items:
        it["odds"] = odds_map.get(it["id"])  # nyers szorzók: a napi ajánlat szelvényei ezekből számolnak
    if api is not None:
        log(f"API kérések ebben a futásban: {api.requests_made}, napi hátralévő: {api.remaining}")

    if api is not None:
        ok_at = db.meta_get(con, "fixtures_ok_at")
        if ok_at:
            age = (now - datetime.fromisoformat(ok_at)).days
            if age >= 2 and not any("meccsletöltés" in p or p.startswith("meccsek") for p in problems):
                problems.append(f"{age} napja nem sikerült új meccsadatot letölteni")
        elif status.get("meccsek") not in ("fail", "quota"):
            # első futás a hibajelzéssel: az eddigi adat rendben volt, innen számoljuk az "utolsó sikeres" időpontot
            db.meta_set(con, "fixtures_ok_at", now.isoformat(timespec="seconds"))
    db.meta_set(con, "health", json.dumps({"ok": not problems, "problems": problems, "fixtures_ok_at": db.meta_get(con, "fixtures_ok_at")}))
    export.store_predictions(con, df, items, now.isoformat(timespec="seconds"))
    out = export.export(con, df, items, info, args.demo, EXPORT_DIR, now, stack_info)
    log(f"Kész: {len(out['upcoming'])} jövőbeli meccs tippje ({out['odds']['with_odds']} oddsszal), "
        f"{len(out['settled'])} lezárt nyomkövetve -> {EXPORT_DIR / 'predictions.json'}")
    if problems:
        log("HIBA: " + "; ".join(problems))
        sys.exit(1)  # piros futás: a mentés és a telepítés ettől még lefut (lásd a workflow-t)


if __name__ == "__main__":
    main()
