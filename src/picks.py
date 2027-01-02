"""Napi ajánlat: rendszerfogadás-szelvények (3/4 és 4/5) a modell valószínűségeiből és a bookmaker oddsaiból.

Egy k/n szelvény n tippet tartalmaz, a tét egyenlően oszlik az n-ből k-t tartalmazó összes kötés között
(pl. 3/4 = 4 hármas kötés), ezért n-k tipp elbukhat. A kifizetést és a várható értéket az összes kimeneten
(feltételezve, hogy a meccsek függetlenek) pontosan kiszámoljuk. Minden szelvényből háromfélét építünk:
  safe  – a legnagyobb eséllyel talál legalább k tippet,
  value – a legnagyobb várható kifizetés (a modell valószínűségei × az oddsok),
  high  – a legnagyobb kifizetés, ha mind bejön, de még elfogadható eséllyel.
A szelvényeket naponta egyszer rögzítjük, és a meccsek után kiértékeljük (papíros követés, 1 egység/szelvény).
"""
import itertools
import json
import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

BUDAPEST = ZoneInfo("Europe/Budapest")
SYSTEMS = ((3, 4),)
POOLS = {"mixed": "Vegyes (1X2, gólszám, BTTS)"}
OBJECTIVES = {"safe": "Tuti", "value": "Rizikósabb", "high": "Nagy odds", "buli": "Buli"}
BULI_ODDS = (1.9, 2.5)   # a "Buli" szelvény eredő szorzója ebben a sávban legyen
BULI_MIN_P = 0.30        # és mind bejöjjön legalább ennyi eséllyel
TOP = 12  # ennyi meccs közül keressük a legjobb kombinációt
# Legalább ekkora eséllyel kell a szelvénynek k találatot elérnie (különben az "érték" és a "nagy odds" értelmetlenül kockázatos)
SAFE_MIN_ODDS = 1.30   # a "Tuti" tippjeinek minimális szorzója
SAFE_MIN_RET = 2.0     # a "Tuti" szelvény kifizetése (mind bejön) legalább a tét kétszerese legyen
MAX_SAME_MARKET = 2    # egy szelvényen legfeljebb ennyi tipp lehet ugyanabból a piacból (a gólszint közös kockázat)
MIN_EV = 0.85          # ennél rosszabb várható kifizetésű szelvényt nem ajánlunk
UNDER_HAIRCUT = 0.02   # az idei gólszint miatt a modell az Under/Nem tippeket túlbecsüli
MIN_P = {"value": {(3, 4): 0.45, (4, 5): 0.30, (3, 3): 0.30}, "high": {(3, 4): 0.20, (4, 5): 0.12, (3, 3): 0.10}}
# Háttérben (a dashboardon nem látszva, csak a papíros követésben) mért további formátumok: megmutatják, melyik hoz a legtöbbet
SHADOW_SYSTEMS = ((4, 5), (3, 3))
VOID_STATUS = ("PST", "CANC", "ABD", "AWD", "WO", "SUSP", "INT")

VERSION = 4  # a szelvények építési módja; a régebbi, még le nem zárt mai szelvényeket újraépítjük
SHRINK = 0.5  # a modell súlya a piaccal szemben, amíg az odds-integráció nem választotta a modellt (lásd stack.py)

SCHEMA = """
CREATE TABLE IF NOT EXISTS slips(
  day TEXT, key TEXT, created_at TEXT, payload TEXT, PRIMARY KEY(day, key));
"""


def outcome(market: str, hg: int, ag: int) -> bool:
    t = hg + ag
    return {"home": hg > ag, "draw": hg == ag, "away": ag > hg,
            "over15": t > 1.5, "under15": t < 1.5, "over25": t > 2.5, "under25": t < 2.5,
            "over35": t > 3.5, "under35": t < 3.5,
            "btts_yes": hg > 0 and ag > 0, "btts_no": not (hg > 0 and ag > 0)}[market]


def _adj(m: dict, mkey: str, p: float, negate: bool = False) -> float:
    """Amíg egy piacon a csak-modell módszer dönt, a valószínűséget a piaci (árrés nélküli) értékkel átlagoljuk.
    Különben a szelvényépítő éppen ott találna "értéket", ahol a modell a legtöbbet téved a piachoz képest."""
    mk = (m.get("market") or {}).get(mkey)
    if mk is None or (m.get("source") or {}).get(mkey, "base") != "base":
        return p
    return SHRINK * p + (1 - SHRINK) * (1 - mk if negate else mk)


def legs_for(m: dict, pool: str) -> list[dict]:
    probs, odds = m["probs"], m.get("odds") or {}
    cand = [(k, lab, _adj(m, k, probs[k])) for k, lab in
            (("home", "Hazai győzelem"), ("draw", "Döntetlen"), ("away", "Vendég győzelem")) if probs.get(k) is not None]
    if pool == "mixed":
        for k, lab in (("15", "1.5"), ("25", "2.5"), ("35", "3.5")):
            p = probs.get("over" + k)
            if p is not None:
                cand += [("over" + k, f"Over {lab}", _adj(m, "over" + k, p)),
                         ("under" + k, f"Under {lab}", _adj(m, "over" + k, 1 - p, negate=True))]
        p = probs.get("btts")
        if p is not None:
            cand += [("btts_yes", "Mindkét csapat lő gólt", _adj(m, "btts", p)),
                     ("btts_no", "Nem lő mindkét csapat", _adj(m, "btts", 1 - p, negate=True))]
    out = []
    for key, label, p in cand:
        o = odds.get(key)
        if p is None or not o or o < 1.05:
            continue
        if key.startswith("under") or key == "btts_no":
            p -= UNDER_HAIRCUT
        out.append({"fixture": m["id"], "market": key, "label": label, "p": float(p), "odds": float(o),
                    "ev": float(p) * float(o)})
    return out


def eval_system(legs: list[dict], k: int) -> dict:
    """k/n rendszer pontos értékelése. A kifizetés a tét többszöröse (1 = a tét visszajön)."""
    n = len(legs)
    ps, os_ = [l["p"] for l in legs], [l["odds"] for l in legs]
    combos = list(itertools.combinations(range(n), k))
    prods = {c: float(math.prod(os_[i] for i in c)) for c in combos}
    p_at = p_all = ev = 0.0
    ret_all, ret_k = None, []
    for mask in range(1 << n):
        hit = {i for i in range(n) if mask >> i & 1}
        prob = 1.0
        for i in range(n):
            prob *= ps[i] if i in hit else 1 - ps[i]
        if len(hit) < k:
            continue
        pay = sum(v for c, v in prods.items() if set(c) <= hit) / len(combos)
        p_at += prob
        ev += prob * pay
        if len(hit) == n:
            p_all, ret_all = prob, pay
        if len(hit) == k:
            ret_k.append(pay)
    return {"p_atleast": p_at, "p_all": p_all, "ev": ev, "ret_all": ret_all,
            "ret_k_min": min(ret_k) if ret_k else None, "ret_k_max": max(ret_k) if ret_k else None}


def _best_leg(legs: list[dict], objective: str):
    if objective == "safe":
        return max((l for l in legs if l["odds"] >= SAFE_MIN_ODDS), key=lambda l: l["p"], default=None)
    if objective == "value":
        ok = [l for l in legs if l["p"] >= 0.40]
        return max(ok, key=lambda l: l["ev"], default=None)
    ok = [l for l in legs if l["p"] >= 0.30 and l["ev"] >= 0.80]
    return max(ok, key=lambda l: l["odds"], default=None)


def _score_leg(l: dict, objective: str) -> float:
    return {"safe": l["p"], "value": l["ev"], "high": l["odds"]}[objective]


def build_slip(matches: list[dict], pool: str, k: int, n: int, objective: str):
    picked = []
    for m in matches:
        leg = _best_leg(legs_for(m, pool), objective)
        if leg:
            picked.append((leg, m))
    if len(picked) < n:
        return None
    picked.sort(key=lambda x: _score_leg(x[0], objective), reverse=True)
    picked = picked[:TOP]
    best = None
    for combo in itertools.combinations(picked, n):
        legs = [c[0] for c in combo]
        if max(sum(1 for l in legs if l["market"] == mk) for mk in {l["market"] for l in legs}) > MAX_SAME_MARKET:
            continue
        s = eval_system(legs, k)
        if objective == "safe":
            ok = (s["ret_all"] or 0) >= SAFE_MIN_RET
            crit = (ok, s["p_atleast"], s["ev"])
        else:
            ok = s["p_atleast"] >= MIN_P[objective][(k, n)]
            metric = s["ev"] if objective == "value" else (s["ret_all"] or 0)
            crit = (ok, metric if ok else s["p_atleast"], 0)
        if best is None or crit > best[0]:
            best = (crit, combo, s)
    if best is None or best[2]["ev"] < MIN_EV:
        return None
    if objective == "high" and best[2]["p_atleast"] < MIN_P["high"][(k, n)]:
        return None  # a nagy szorzó csak akkor ajánlat, ha az esélye is elfogadható; különben inkább nincs szelvény
    _, combo, stats = best
    legs = []
    for leg, m in sorted(combo, key=lambda x: x[1]["ts"]):
        legs.append({**leg, "ts": m["ts"], "league": m["league"], "home": m["home"], "away": m["away"]})
    return {"v": VERSION, "key": f"{pool}|{k}/{n}|{objective}", "pool": pool, "system": f"{k}/{n}", "k": k, "n": n,
            "objective": objective, "legs": legs, "stats": stats}


def build_buli(matches: list[dict], pool: str):
    """Sima kötés (mind bejön), 2-3 tippel, az eredő szorzó ~2,0-2,5; a legnagyobb találati eséllyel."""
    picked = []
    for m in matches:
        ok = [l for l in legs_for(m, pool) if l["odds"] >= 1.25 and l["ev"] >= 0.90]
        if ok:
            picked.append((max(ok, key=lambda l: l["p"]), m))
    picked.sort(key=lambda x: x[0]["p"], reverse=True)
    picked = picked[:TOP]
    best = None
    for n in (2, 3):
        for combo in itertools.combinations(picked, n):
            legs = [c[0] for c in combo]
            if max(sum(1 for l in legs if l["market"] == mk) for mk in {l["market"] for l in legs}) > MAX_SAME_MARKET:
                continue
            tot = math.prod(l["odds"] for l in legs)
            if not BULI_ODDS[0] <= tot <= BULI_ODDS[1]:
                continue
            st = eval_system(legs, n)
            if st["p_all"] < BULI_MIN_P or st["ev"] < MIN_EV:
                continue
            crit = (st["p_all"], st["ev"])
            if best is None or crit > best[0]:
                best = (crit, combo, st, n)
    if best is None:
        return None
    _, combo, stats, n = best
    legs = [{**leg, "ts": m["ts"], "league": m["league"], "home": m["home"], "away": m["away"]}
            for leg, m in sorted(combo, key=lambda x: x[1]["ts"])]
    return {"v": VERSION, "key": f"{pool}|{n}/{n}|buli", "pool": pool, "system": f"{n}/{n}", "k": n, "n": n,
            "objective": "buli", "legs": legs, "stats": stats}


def build_all(matches: list[dict], shadow: bool = False) -> list[dict]:
    slips = []
    for pool in POOLS:
        for k, n in (SHADOW_SYSTEMS if shadow else SYSTEMS):
            for obj in ("safe", "value"):
                s = build_slip(matches, pool, k, n, obj)
                if s:
                    if shadow:
                        s["shadow"] = True
                    slips.append(s)
        if not shadow:
            b = build_buli(matches, pool)
            if b:
                slips.append(b)
    return slips


def _day_bounds(day):
    start = datetime(day.year, day.month, day.day, tzinfo=BUDAPEST)
    return int(start.timestamp()), int((start + timedelta(days=1)).timestamp())


def _matches_on(upcoming: list[dict], day, now_ts: int) -> list[dict]:
    lo, hi = _day_bounds(day)
    return [m for m in upcoming if max(lo, now_ts + 900) <= m["ts"] < hi and m.get("odds")]


def store_slips(con, day_str: str, slips: list[dict], created_at: str):
    con.executescript(SCHEMA)
    for s in slips:
        con.execute("INSERT OR IGNORE INTO slips(day, key, created_at, payload) VALUES(?,?,?,?)",
                    (day_str, s["key"], created_at, json.dumps(s)))
    con.commit()


def settle(con):
    """Lezárja azokat a tárolt szelvényeket, amelyeknek minden meccse véget ért (1 egység tét)."""
    con.executescript(SCHEMA)
    for day, key, payload in con.execute("SELECT day, key, payload FROM slips").fetchall():
        s = json.loads(payload)
        if "result" in s or not s.get("legs"):
            continue
        fx = {}
        for leg in s["legs"]:
            r = con.execute("SELECT status, hg, ag FROM fixtures WHERE id = ?", (leg["fixture"],)).fetchone()
            fx[leg["fixture"]] = r
        if any(r is None for r in fx.values()):
            continue
        if any(r[0] in VOID_STATUS for r in fx.values()):
            s["result"] = {"status": "void", "payout": 1.0, "hits": None}
        elif all(r[0] in ("FT", "AET", "PEN") and r[1] is not None for r in fx.values()):
            hits = [outcome(l["market"], fx[l["fixture"]][1], fx[l["fixture"]][2]) for l in s["legs"]]
            h = [i for i, v in enumerate(hits) if v]
            combos = list(itertools.combinations(range(s["n"]), s["k"]))
            pay = sum(math.prod(s["legs"][i]["odds"] for i in c)
                      for c in combos if set(c) <= set(h)) / len(combos)
            s["result"] = {"status": "settled", "payout": pay, "hits": len(h), "legs": hits}
        else:
            continue
        con.execute("UPDATE slips SET payload = ? WHERE day = ? AND key = ?", (json.dumps(s), day, key))
    con.commit()


def tracking(con) -> list[dict]:
    """Szelvénytípusonként: lezárt darabszám, összes tét és visszaváltott összeg (1 egység/szelvény)."""
    con.executescript(SCHEMA)
    agg = {}
    for (payload,) in con.execute("SELECT payload FROM slips"):
        s = json.loads(payload)
        a = agg.setdefault(s["key"], {"key": s["key"], "pool": s["pool"], "system": s["system"],
                                      "objective": s["objective"], "shadow": bool(s.get("shadow")), "n": 0, "open": 0, "returned": 0.0,
                                      "won": 0, "expected": 0.0})
        r = s.get("result")
        if not r:
            a["open"] += 1
        elif r["status"] == "settled":
            a["n"] += 1
            a["returned"] += r["payout"]
            a["won"] += r["payout"] > 0
            a["expected"] += s["stats"]["ev"]
    for a in agg.values():
        a["roi"] = (a["returned"] / a["n"] - 1) if a["n"] else None
        a["expected_roi"] = (a["expected"] / a["n"] - 1) if a["n"] else None
    return sorted(agg.values(), key=lambda a: (a["shadow"], a["pool"], a["system"], a["objective"]))


def run(con, upcoming: list[dict], now: datetime) -> dict:
    """A dashboardnak szánt rész: a mai (rögzített) és a holnapi (előzetes) ajánlatok + a papíros követés."""
    now_b = now.astimezone(BUDAPEST)
    today, tomorrow = now_b.date(), (now_b + timedelta(days=1)).date()
    now_ts = int(now.timestamp())
    settle(con)
    con.executescript(SCHEMA)
    today_str = today.isoformat()
    con.execute("DELETE FROM slips WHERE day = ? AND COALESCE(json_extract(payload, '$.v'), 0) != ? "
                "AND json_extract(payload, '$.result') IS NULL", (today_str, VERSION))
    stored = [json.loads(p) for (p,) in con.execute("SELECT payload FROM slips WHERE day = ?", (today_str,))]
    if not stored:
        stored = build_all(_matches_on(upcoming, today, now_ts))
        store_slips(con, today_str, stored, now.isoformat(timespec="seconds"))
    if not any(s["objective"] == "buli" for s in stored):  # a napközben bevezetett típus pótlása a már rögzített napra
        extra = [b for pool in POOLS if (b := build_buli(_matches_on(upcoming, today, now_ts), pool))]
        if extra:
            store_slips(con, today_str, extra, now.isoformat(timespec="seconds"))
            stored += extra
    if not any(s.get("shadow") for s in stored):
        store_slips(con, today_str, build_all(_matches_on(upcoming, today, now_ts), shadow=True),
                    now.isoformat(timespec="seconds"))
        stored = [json.loads(p) for (p,) in con.execute("SELECT payload FROM slips WHERE day = ?", (today_str,))]
    stored = [s for s in stored if not s.get("shadow") and s["objective"] != "high"]
    prev = build_all(_matches_on(upcoming, tomorrow, now_ts))
    order = {f"{p}|{k}/{n}|{o}": i for i, (p, (k, n), o) in enumerate(
        itertools.product(POOLS, SYSTEMS, OBJECTIVES))}
    rank = lambda s: (s["objective"] == "buli", order.get(s["key"], 99))
    stored.sort(key=rank)
    prev.sort(key=rank)
    return {"today": {"day": today_str, "slips": stored},
            "tomorrow": {"day": tomorrow.isoformat(), "slips": prev},
            "tracking": [a for a in tracking(con) if a["objective"] != "high"], "pools": POOLS, "objectives": OBJECTIVES}
