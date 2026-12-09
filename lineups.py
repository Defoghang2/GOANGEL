import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

NAME_KEYS = ("name", "player_name", "short_name", "full_name")
STATUS_KEYS = ("status", "availability", "injury_status", "state", "type", "reason")
ROLE_KEYS = ("position", "role", "pos", "position_group")
SCORE_KEYS = ("ai_score", "score", "rating", "importance")
APPS_KEYS = ("apps_365d", "appearances_365d", "apps")
START_KEYS = ("is_starter", "starter", "starting", "is_starting", "lineup", "in_lineup")
PLAYER_LISTS = ("starters", "starting_xi", "lineup", "startxi", "players", "predicted_lineup", "xi")
OUT_LISTS = ("missing", "unavailable", "absent", "absentees", "injuries", "injured", "suspended", "suspensions", "doubtful", "out")

DOUBTFUL_PLAY_PROB = 0.5
ROLE_ATTACK = {"F": 1.0, "M": 0.55, "D": 0.15, "G": 0.0}
ROLE_DEFENCE = {"F": 0.10, "M": 0.35, "D": 0.80, "G": 1.0}
MAX_LOSS_ATTACK = 0.20
MAX_LOSS_DEFENCE = 0.18
LOSS_PER_UNIT = 0.14
DEFAULT_IMPORTANCE = 0.5
UNKNOWN_ROLE = "M"
MAX_NAMES_SHOWN = 4

_SUSPENDED = re.compile(r"suspen|ban|red_card|yellow_card_ban")
_INJURED = re.compile(r"injur|hurt|knock|ill|medical|surgery|fitness")
_DOUBTFUL = re.compile(r"doubt|question|uncertain|late|50")
_ABSENT = re.compile(r"absent|unavail|out|missing|not_in_squad|international|personal|rest")


def _norm(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def _first(d: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def _name(d: Dict[str, Any]) -> Optional[str]:
    v = _first(d, NAME_KEYS)
    if isinstance(v, str) and v.strip():
        return v.strip()
    nested = d.get("player")
    if isinstance(nested, dict):
        return _name(nested)
    if isinstance(nested, str) and nested.strip():
        return nested.strip()
    return None


def _role(raw: Any) -> str:
    t = _norm(raw)
    if not t:
        return UNKNOWN_ROLE
    if t.startswith("g") or "keeper" in t:
        return "G"
    if t.startswith("d") or "back" in t or "defen" in t:
        return "D"
    if t.startswith("f") or t.startswith("a") or "forward" in t or "striker" in t or "wing" in t or "attack" in t:
        return "F"
    return "M"


def classify_status(raw: Any, list_name: str = "") -> str:
    t = _norm(raw) + "_" + _norm(list_name)
    if _SUSPENDED.search(t):
        return "suspended"
    if _INJURED.search(t):
        return "injured"
    if _DOUBTFUL.search(t):
        return "doubtful"
    if _ABSENT.search(t):
        return "absent"
    return "available"


def _player(d: Dict[str, Any], list_name: str, default_start: bool) -> Optional[Dict[str, Any]]:
    name = _name(d)
    if name is None:
        return None
    status = classify_status(_first(d, STATUS_KEYS) or "", list_name)
    nested = d.get("player") if isinstance(d.get("player"), dict) else {}
    role = _role(_first(d, ROLE_KEYS) or _first(nested, ROLE_KEYS))
    score = _num(_first(d, SCORE_KEYS))
    apps = _num(_first(d, APPS_KEYS))
    start = _first(d, START_KEYS)
    return {
        "name": name, "status": status, "role": role, "ai_score": score, "apps": apps,
        "starter": bool(start) if isinstance(start, (bool, int)) else default_start,
    }


def _side_of(key: str) -> Optional[str]:
    k = _norm(key)
    if re.search(r"(^|_)(home|h)(_|$)", k):
        return "home"
    if re.search(r"(^|_)(away|a)(_|$)", k):
        return "away"
    return None


def _collect(obj: Any, list_name: str, default_start: bool) -> Iterator[Dict[str, Any]]:
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                p = _player(item, list_name, default_start)
                if p is not None:
                    yield p
                else:
                    yield from _collect(item, list_name, default_start)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            nk = _norm(k)
            if nk in OUT_LISTS:
                yield from _collect(v, nk, False)
            elif nk in PLAYER_LISTS or nk in ("substitutes", "bench", "subs"):
                yield from _collect(v, nk, nk in PLAYER_LISTS)
            elif isinstance(v, (dict, list)):
                yield from _collect(v, list_name, default_start)


def _is_confirmed(payload: Any) -> Optional[bool]:
    if isinstance(payload, dict):
        for k, v in payload.items():
            nk = _norm(k)
            if nk in ("confirmed", "is_confirmed", "lineup_confirmed"):
                return bool(v) if isinstance(v, (bool, int)) else _norm(v) == "confirmed"
            if nk in ("lineup_type", "lineup_status", "type", "status") and isinstance(v, str):
                t = _norm(v)
                if t in ("confirmed", "official"):
                    return True
                if t in ("predicted", "probable", "expected"):
                    return False
        for v in payload.values():
            if isinstance(v, dict):
                r = _is_confirmed(v)
                if r is not None:
                    return r
    return None


def parse_lineups(payload: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"home": [], "away": [], "confirmed": None}
    if not isinstance(payload, dict):
        return out
    out["confirmed"] = _is_confirmed(payload)
    found = False
    for key, value in payload.items():
        side = _side_of(key)
        if side is not None and isinstance(value, (dict, list)):
            out[side].extend(_collect(value, "", False))
            found = True
    if not found:
        inner = payload.get("lineups") or payload.get("data")
        if isinstance(inner, dict):
            return parse_lineups(inner) if inner is not payload else out
    return out


def _importance(p: Dict[str, Any]) -> float:
    score = p.get("ai_score")
    if score is not None:
        s = score / 100.0 if score > 10 else score / 10.0
        return min(1.0, max(0.0, s))
    apps = p.get("apps")
    if apps is not None:
        return min(1.0, max(0.0, apps / 40.0))
    return DEFAULT_IMPORTANCE


def _lost_probability(p: Dict[str, Any], confirmed: Optional[bool]) -> float:
    st = p["status"]
    if st in ("suspended", "injured", "absent"):
        return 1.0
    if st == "doubtful":
        return 1.0 - DOUBTFUL_PLAY_PROB
    return 0.0


def team_summary(players: List[Dict[str, Any]], confirmed: Optional[bool]) -> Dict[str, Any]:
    groups: Dict[str, List[str]] = {"suspended": [], "injured": [], "absent": [], "doubtful": []}
    attack = defence = 0.0
    for p in players:
        lost = _lost_probability(p, confirmed)
        if lost <= 0:
            continue
        if p["status"] in groups and p["name"] not in groups[p["status"]]:
            groups[p["status"]].append(p["name"])
        imp = _importance(p)
        attack += lost * imp * ROLE_ATTACK[p["role"]]
        defence += lost * imp * ROLE_DEFENCE[p["role"]]
    starters = [p for p in players if p["starter"] and p["status"] == "available"]
    return {
        **groups,
        "attack_loss": min(MAX_LOSS_ATTACK, attack * LOSS_PER_UNIT),
        "defence_loss": min(MAX_LOSS_DEFENCE, defence * LOSS_PER_UNIT),
        "n_starters": len(starters),
    }


def analyse(payload: Any) -> Optional[Dict[str, Any]]:
    parsed = parse_lineups(payload)
    if not parsed["home"] and not parsed["away"]:
        return None
    confirmed = parsed["confirmed"]
    home = team_summary(parsed["home"], confirmed)
    away = team_summary(parsed["away"], confirmed)
    complete = home["n_starters"] >= 11 and away["n_starters"] >= 11
    return {
        "home": home, "away": away, "confirmed": confirmed,
        "lineup_state": "confirmée" if confirmed and complete else ("probable" if home["n_starters"] or away["n_starters"] else None),
        "xg_multipliers": (
            (1.0 - home["attack_loss"]) * (1.0 + away["defence_loss"]),
            (1.0 - away["attack_loss"]) * (1.0 + home["defence_loss"]),
        ),
    }


def adjust_lambdas(lambda_home: float, lambda_away: float, info: Optional[Dict[str, Any]]) -> Tuple[float, float]:
    if not info:
        return lambda_home, lambda_away
    mh, ma = info["xg_multipliers"]
    return lambda_home * mh, lambda_away * ma


def _names(groups: List[List[str]], home_name: str, away_name: str) -> str:
    parts = []
    for side_name, names in zip((home_name, away_name), groups):
        if names:
            shown = ", ".join(names[:MAX_NAMES_SHOWN]) + (f" +{len(names) - MAX_NAMES_SHOWN}" if len(names) > MAX_NAMES_SHOWN else "")
            parts.append(f"{side_name} ({shown})")
    return " | ".join(parts) if parts else ""


def display_fields(info: Optional[Dict[str, Any]], home_name: str, away_name: str) -> Dict[str, str]:
    empty = {"suspended": "", "injured": "", "absent": "", "lineup": ""}
    if not info:
        return empty
    h, a = info["home"], info["away"]
    absent = [list(dict.fromkeys(h["absent"] + h["doubtful"])), list(dict.fromkeys(a["absent"] + a["doubtful"]))]
    return {
        "suspended": _names([h["suspended"], a["suspended"]], home_name, away_name),
        "injured": _names([h["injured"], a["injured"]], home_name, away_name),
        "absent": _names(absent, home_name, away_name),
        "lineup": info.get("lineup_state") or "",
    }
