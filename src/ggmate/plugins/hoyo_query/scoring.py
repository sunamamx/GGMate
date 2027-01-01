"""Deterministic Genshin artifact substat & piece scoring engine (Miao-Plugin style)."""

from __future__ import annotations

from typing import Any

# Average max-roll reference per single roll (used to estimate roll counts & convert to score)
MAX_SINGLE_ROLL: dict[str, float] = {
    "crit_rate": 3.89,
    "crit_dmg": 7.77,
    "atk_pct": 5.83,
    "hp_pct": 5.83,
    "def_pct": 7.29,
    "em": 23.31,
    "er": 6.48,
    "atk_flat": 19.45,
    "hp_flat": 298.75,
    "def_flat": 23.15,
}

# Normalization factor to convert substat value into "crit-value equivalent" points
# (1 max crit roll ≈ 7.77 pts -> a 5-piece set with 30+ max rolls reaches ~240-260 ACE)
POINT_PER_UNIT: dict[str, float] = {
    "crit_rate": 2.0,
    "crit_dmg": 1.0,
    "atk_pct": 1.33,
    "hp_pct": 1.33,
    "def_pct": 1.06,
    "em": 0.33,
    "er": 1.2,
    "atk_flat": 0.12,
    "hp_flat": 0.008,
    "def_flat": 0.1,
}

# Default DPS weight profile (0.0 to 1.0)
DEFAULT_WEIGHTS: dict[str, float] = {
    "crit_rate": 1.0,
    "crit_dmg": 1.0,
    "atk_pct": 0.75,
    "em": 0.35,
    "er": 0.35,
    "hp_pct": 0.0,
    "def_pct": 0.0,
    "atk_flat": 0.2,
    "hp_flat": 0.0,
    "def_flat": 0.0,
}

# Character-specific weight overrides (by character Chinese name)
CHARACTER_WEIGHTS: dict[str, dict[str, float]] = {
    "钟离": {"hp_pct": 1.0, "crit_rate": 0.85, "crit_dmg": 0.85, "atk_pct": 0.5, "er": 0.4, "hp_flat": 0.35},
    "胡桃": {"crit_rate": 1.0, "crit_dmg": 1.0, "hp_pct": 0.85, "em": 0.75, "atk_pct": 0.3, "hp_flat": 0.25},
    "雷电将军": {"crit_rate": 1.0, "crit_dmg": 1.0, "er": 0.85, "atk_pct": 0.75, "em": 0.0},
    "纳西妲": {"em": 1.0, "crit_rate": 0.9, "crit_dmg": 0.9, "atk_pct": 0.4, "er": 0.35},
    "那维莱特": {"crit_rate": 1.0, "crit_dmg": 1.0, "hp_pct": 0.9, "er": 0.45, "hp_flat": 0.25, "atk_pct": 0.0},
    "芙宁娜": {"crit_rate": 1.0, "crit_dmg": 1.0, "hp_pct": 0.9, "er": 0.75, "hp_flat": 0.25, "atk_pct": 0.0},
    "夜兰": {"crit_rate": 1.0, "crit_dmg": 1.0, "hp_pct": 0.9, "er": 0.75, "hp_flat": 0.25, "atk_pct": 0.0},
    "玛薇卡": {"crit_rate": 1.0, "crit_dmg": 1.0, "atk_pct": 0.75, "em": 0.75, "er": 0.0},
    "阿蕾奇诺": {"crit_rate": 1.0, "crit_dmg": 1.0, "atk_pct": 0.8, "em": 0.55, "er": 0.0},
    "温迪": {"em": 1.0, "er": 0.75, "crit_rate": 0.75, "crit_dmg": 0.75, "atk_pct": 0.6},
    "枫原万叶": {"em": 1.0, "er": 0.85, "crit_rate": 0.35, "crit_dmg": 0.35, "atk_pct": 0.3},
    "班尼特": {"er": 1.0, "hp_pct": 0.85, "hp_flat": 0.3, "crit_rate": 0.3, "crit_dmg": 0.3},
    "香菱": {"crit_rate": 1.0, "crit_dmg": 1.0, "er": 0.85, "em": 0.75, "atk_pct": 0.7},
    "行秋": {"crit_rate": 1.0, "crit_dmg": 1.0, "er": 0.75, "atk_pct": 0.75},
    "希诺宁": {"def_pct": 1.0, "er": 0.9, "crit_rate": 0.4, "def_flat": 0.3},
    "丝柯克": {"crit_rate": 1.0, "crit_dmg": 1.0, "atk_pct": 0.8, "er": 0.0},
    "爱可菲": {"crit_rate": 1.0, "crit_dmg": 1.0, "atk_pct": 0.85, "er": 0.7},
    "米提亚": {"crit_rate": 1.0, "crit_dmg": 1.0, "em": 1.0, "er": 0.4, "atk_pct": 0.25},
    "安娜丝塔夏": {"crit_rate": 1.0, "crit_dmg": 1.0, "atk_pct": 0.8, "em": 0.5, "er": 0.4},
}


def grade_piece(score: float) -> str:
    if score >= 56:
        return "MAX"
    if score >= 48:
        return "ACE"
    if score >= 42:
        return "SSS"
    if score >= 36:
        return "SS"
    if score >= 30:
        return "S"
    if score >= 22:
        return "A"
    if score >= 14:
        return "B"
    return "C"


def grade_total(score: float) -> str:
    if score >= 265:
        return "MAX"
    if score >= 235:
        return "ACE"
    if score >= 210:
        return "SSS"
    if score >= 180:
        return "SS"
    if score >= 150:
        return "S"
    if score >= 115:
        return "A"
    if score >= 80:
        return "B"
    return "C"


def get_character_weights(char_name: str) -> dict[str, float]:
    base = dict(DEFAULT_WEIGHTS)
    override = CHARACTER_WEIGHTS.get(char_name)
    if override:
        base.update(override)
    return base


def score_character_artifacts(char: dict[str, Any]) -> dict[str, Any]:
    """Compute per-artifact scores, roll counts, effective substat highlights, and total grade."""
    name = str(char.get("name") or "")
    weights = get_character_weights(name)
    artifacts = char.get("artifacts") or []

    total_score = 0.0
    stat_summary: dict[str, dict[str, Any]] = {}
    scored_artifacts: list[dict[str, Any]] = []

    for art in artifacts:
        art_copy = dict(art)
        piece_score = 0.0
        scored_subs: list[dict[str, Any]] = []

        for sub in art.get("substats") or []:
            key = str(sub.get("key") or "")
            val = float(sub.get("value") or 0.0)
            w = weights.get(key, 0.0)
            pts = val * POINT_PER_UNIT.get(key, 0.0) * w
            piece_score += pts

            max_roll = MAX_SINGLE_ROLL.get(key, 1.0)
            rolls_est = max(0.5, round(val / max_roll, 1)) if max_roll > 0 else 1.0
            upgrade_arrows = max(0, min(5, int(round(val / (max_roll * 0.85))) - 1))
            useful = w >= 0.45

            sub_copy = dict(sub)
            sub_copy["weight"] = w
            sub_copy["useful"] = useful
            sub_copy["rolls"] = rolls_est
            sub_copy["arrows"] = "›" * upgrade_arrows if upgrade_arrows > 0 else ""
            sub_copy["score"] = round(pts, 1)
            scored_subs.append(sub_copy)

            if key not in stat_summary:
                stat_summary[key] = {
                    "key": key,
                    "label": sub.get("label", key),
                    "is_percent": bool(sub.get("is_percent", False)),
                    "total_value": 0.0,
                    "rolls": 0.0,
                    "useful": useful,
                    "weight": w,
                }
            stat_summary[key]["total_value"] += val
            stat_summary[key]["rolls"] += rolls_est

        # Main stat bonus on Sands / Goblet / Circlet (up to ~12 pts if matching useful stat)
        slot_idx = int(art.get("slot_index", 0))
        if slot_idx >= 2:
            main_key = str(art.get("main_key") or "")
            if main_key.startswith("dmg_"):
                piece_score += 11.0
            elif weights.get(main_key, 0.0) >= 0.7:
                piece_score += 10.0

        piece_score = round(piece_score, 1)
        total_score += piece_score
        art_copy["substats"] = scored_subs
        art_copy["score"] = piece_score
        art_copy["grade"] = grade_piece(piece_score)
        scored_artifacts.append(art_copy)

    total_score = round(total_score, 1)
    summary_list = sorted(
        stat_summary.values(),
        key=lambda x: (1 if x["useful"] else 0, x["weight"], x["rolls"]),
        reverse=True,
    )
    for item in summary_list:
        item["rolls"] = round(item["rolls"], 1)
        item["total_value"] = round(item["total_value"], 1)

    return {
        "total_score": total_score,
        "total_grade": grade_total(total_score),
        "artifacts": scored_artifacts,
        "substat_summary": summary_list[:9],
        "weights": weights,
    }
