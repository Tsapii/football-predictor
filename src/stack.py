"""Az alapmodell és a piaci (odds) valószínűségek összekapcsolása.

Az oddsok múltja nem kérhető le, ezért a rendszer a futások során gyűjti őket: minden tippel együtt
eltárolja a meccs előtti odds-ból számolt piaci valószínűséget. Ha egy piacon összegyűlt elég lezárt
meccs (MIN_STACK), időrendi teszten összeméri a három lehetőséget (csak alapmodell / csak piac / kettő
kombinálva logisztikus regresszióval), és a legjobb Brier-hibájút használja. Addig az alapmodell dönt.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from .model import make_coherent
from .odds import implied

MIN_STACK = 200
BIN = ["over15", "over25", "over35", "btts"]
MARKETS = BIN + ["home", "draw", "away"]
RESULT = ["home", "draw", "away"]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _fb(pb, pm):
    return np.column_stack([_logit(pb), _logit(pm)])


def _fm(Pb, Pm):
    return np.hstack([np.log(np.clip(Pb, 1e-4, 1)), np.log(np.clip(Pm, 1e-4, 1))])


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def _brier3(P, y):
    return float(np.mean(np.sum((P - np.eye(3)[y.astype(int)]) ** 2, axis=1)))


def _truth(m, hg, ag):
    return {"over15": hg + ag > 1.5, "over25": hg + ag > 2.5, "over35": hg + ag > 3.5,
            "btts": hg > 0 and ag > 0}[m]


def load_settled(con):
    rows = con.execute(
        "SELECT p.payload, f.hg, f.ag FROM predictions p JOIN fixtures f ON f.id = p.fixture_id "
        "WHERE f.status IN ('FT','AET','PEN') AND f.hg IS NOT NULL ORDER BY f.ts").fetchall()
    out = []
    for payload, hg, ag in rows:
        pl = json.loads(payload)
        if pl.get("market") and pl.get("probs_base"):
            out.append((pl, hg, ag))
    return out


def fit(con):
    """Visszaadja: (modellek, info). info[piac] = módszer és a teszt-Brier értékek."""
    data = load_settled(con)
    models, info = {}, {}
    for m in BIN:
        rows = [(pl["probs_base"][m], pl["market"][m], float(_truth(m, hg, ag)))
                for pl, hg, ag in data if m in pl["market"] and m in pl["probs_base"]]
        n = len(rows)
        if n < MIN_STACK:
            info[m] = {"n": n, "method": "base"}
            continue
        a = np.array(rows)
        pb, pm, y = a[:, 0], a[:, 1], a[:, 2]
        cut = int(n * 0.7)
        lr = LogisticRegression(C=1.0).fit(_fb(pb[:cut], pm[:cut]), y[:cut])
        b = {"base": _brier(pb[cut:], y[cut:]), "market": _brier(pm[cut:], y[cut:]),
             "stack": _brier(lr.predict_proba(_fb(pb[cut:], pm[cut:]))[:, 1], y[cut:])}
        method = min(b, key=b.get)
        if method == "stack":
            models[m] = LogisticRegression(C=1.0).fit(_fb(pb, pm), y)
        info[m] = {"n": n, "method": method, **{f"brier_{k}": round(v, 4) for k, v in b.items()}}

    rows = [([pl["probs_base"][k] for k in RESULT], [pl["market"][k] for k in RESULT],
             0 if hg > ag else 1 if hg == ag else 2)
            for pl, hg, ag in data if all(k in pl["market"] and k in pl["probs_base"] for k in RESULT)]
    n = len(rows)
    if n < MIN_STACK:
        info["result"] = {"n": n, "method": "base"}
    else:
        Pb, Pm, y = (np.array([r[i] for r in rows], dtype=float) for i in range(3))
        cut = int(n * 0.7)
        lr = LogisticRegression(C=1.0, max_iter=500).fit(_fm(Pb[:cut], Pm[:cut]), y[:cut])
        b = {"base": _brier3(Pb[cut:], y[cut:]), "market": _brier3(Pm[cut:], y[cut:]),
             "stack": _brier3(lr.predict_proba(_fm(Pb[cut:], Pm[cut:])), y[cut:])}
        method = min(b, key=b.get)
        if method == "stack":
            models["result"] = LogisticRegression(C=1.0, max_iter=500).fit(_fm(Pb, Pm), y)
        info["result"] = {"n": n, "method": method, **{f"brier_{k}": round(v, 4) for k, v in b.items()}}
    return models, info


def apply(preds: list[dict], odds_map: dict, models: dict, info: dict) -> list[dict]:
    """Az alapmodell tippjeiből végső tippeket készít, ahol van odds és a módszer ezt indokolja."""
    items = []
    for p in preds:
        base = {k: v for k, v in p.items() if k != "id"}
        o = odds_map.get(p["id"])
        mk = implied(o) if o else {}
        final, source = dict(base), {k: "base" for k in base}
        for m in BIN:
            if m not in mk or m not in base:
                continue
            method = info.get(m, {}).get("method", "base")
            if method == "market":
                final[m], source[m] = mk[m], "market"
            elif method == "stack" and m in models:
                x = _fb(np.array([base[m]]), np.array([mk[m]]))
                final[m], source[m] = float(models[m].predict_proba(x)[0, 1]), "stack"
        if all(k in mk and k in base for k in RESULT):
            method = info.get("result", {}).get("method", "base")
            if method == "market":
                for k in RESULT:
                    final[k], source[k] = mk[k], "market"
            elif method == "stack" and "result" in models:
                x = _fm(np.array([[base[k] for k in RESULT]]), np.array([[mk[k] for k in RESULT]]))
                P = models["result"].predict_proba(x)[0]
                for i, k in enumerate(RESULT):
                    final[k], source[k] = float(P[i]), "stack"
        items.append({"id": p["id"], "probs": {k: round(v, 4) for k, v in make_coherent(final).items()},
                      "probs_base": {k: round(v, 4) for k, v in make_coherent(base).items()},
                      "market": mk, "source": source})
    return items
