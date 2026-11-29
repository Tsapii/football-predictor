"""Vékony API-Football kliens (v3.football.api-sports.io)."""
import time

import requests

from .config import API_BASE


class QuotaExceeded(RuntimeError):
    """Elfogyott a napi API-keret."""


class ApiFootball:
    def __init__(self, key: str):
        if not key:
            raise RuntimeError("Hiányzik az API_FOOTBALL_KEY környezeti változó.")
        self.session = requests.Session()
        self.session.headers["x-apisports-key"] = key
        self.requests_made = 0
        self.remaining: int | None = None  # napi hátralévő kérések

    def _call(self, path: str, **params) -> dict:
        for attempt in range(5):
            r = self.session.get(f"{API_BASE}/{path}", params=params, timeout=30)
            self.requests_made += 1
            rem = r.headers.get("x-ratelimit-requests-remaining")
            if rem is not None:
                try:
                    self.remaining = int(rem)
                except ValueError:
                    pass
            if r.status_code == 429:
                time.sleep(20 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            errors = data.get("errors")
            if errors:
                if isinstance(errors, dict) and "rateLimit" in errors:
                    time.sleep(15 * (attempt + 1))  # percenkénti limit
                    continue
                if isinstance(errors, dict) and "requests" in errors:
                    self.remaining = 0
                    raise QuotaExceeded(str(errors["requests"]))
                raise RuntimeError(f"API-Football hiba ({path} {params}): {errors}")
            return data
        raise RuntimeError(f"API-Football: túl sok újrapróbálkozás ({path} {params})")

    def refresh_quota(self) -> int | None:
        """Hátralévő napi kérések száma (a /status végpont nem fogyaszt keretet). Hiba esetén None."""
        try:
            r = self.session.get(f"{API_BASE}/status", timeout=30)
            req = (r.json().get("response") or {}).get("requests") or {}
            if "limit_day" in req and "current" in req:
                self.remaining = int(req["limit_day"]) - int(req["current"])
        except Exception:
            pass
        return self.remaining

    def get(self, path: str, **params):
        return self._call(path, **params).get("response", [])

    def get_paged(self, path: str, **params):
        """Lapozós végpontok (pl. odds): minden oldalt végigjár."""
        out, page = [], 1
        while True:
            data = self._call(path, page=page, **params)
            out += data.get("response", [])
            total = (data.get("paging") or {}).get("total", 1) or 1
            if page >= total:
                return out
            page += 1
