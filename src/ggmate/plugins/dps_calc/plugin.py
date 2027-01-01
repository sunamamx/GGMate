"""Deterministic Genshin Impact & Honkai: Star Rail DPS/damage calculation engine.

All numerical math is executed deterministically in Python — LLMs only parse
natural-language parameters and present results.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ggmate.core.events import MessageEvent, ToolContext
from ggmate.core.plugin_sdk import BasePlugin, command, tool

ReactionType = Literal[
    "none",
    "vaporize_pyro",
    "vaporize_hydro",
    "melt_pyro",
    "melt_cryo",
]


class DPSCalcInput(BaseModel):
    game: Literal["genshin", "hsr"] = Field(default="genshin", description="Target game")
    base_stat: float = Field(gt=0, description="Scaling stat (ATK, HP, or DEF)")
    skill_multiplier: float = Field(gt=0, description="Skill motion value as decimal (e.g. 3.5 for 350%)")
    flat_damage_bonus: float = Field(default=0.0, ge=0.0, description="Flat additive damage bonus")
    dmg_bonus: float = Field(default=0.0, ge=0.0, description="Total DMG% bonus as decimal (e.g. 0.9 for 90%)")
    crit_rate: float = Field(default=0.5, ge=0.0, le=2.0, description="Crit Rate as decimal (e.g. 0.75 for 75%)")
    crit_dmg: float = Field(default=1.0, ge=0.0, description="Crit DMG as decimal (e.g. 1.8 for 180%)")
    char_level: int = Field(default=90, ge=1, le=100)
    enemy_level: int = Field(default=90, ge=1, le=120)
    def_shred: float = Field(default=0.0, ge=0.0, le=1.0, description="DEF reduction/ignore decimal")
    enemy_res: float = Field(default=0.1, ge=-1.0, le=2.0, description="Net enemy resistance decimal (e.g. 0.1 for 10%)")
    # Genshin specific
    reaction: ReactionType = Field(default="none", description="Amplifying reaction (Genshin)")
    em: float = Field(default=0.0, ge=0.0, description="Elemental Mastery (Genshin)")
    # HSR specific
    enemy_broken: bool = Field(default=True, description="Whether enemy toughness is broken (HSR)")
    vulnerability: float = Field(default=0.0, ge=0.0, description="Enemy vulnerability debuff decimal (HSR)")
    # DPS timing
    rotation_seconds: float = Field(default=1.0, gt=0.0, description="Rotation or hit duration in seconds")


def _genshin_res_multiplier(res: float) -> float:
    if res < 0.0:
        return 1.0 - res / 2.0
    if res < 0.75:
        return 1.0 - res
    return 1.0 / (4.0 * res + 1.0)


def _genshin_reaction_multiplier(reaction: ReactionType, em: float) -> float:
    base_map: dict[ReactionType, float] = {
        "none": 1.0,
        "vaporize_pyro": 1.5,
        "vaporize_hydro": 2.0,
        "melt_pyro": 2.0,
        "melt_cryo": 1.5,
    }
    base = base_map[reaction]
    if base == 1.0:
        return 1.0
    em_bonus = (2.78 * em) / (em + 1400.0) if em > 0 else 0.0
    return base * (1.0 + em_bonus)


def compute_dps(params: DPSCalcInput) -> dict[str, Any]:
    """Pure deterministic damage & DPS calculation for Genshin Impact and Honkai: Star Rail."""
    eff_cr = min(max(params.crit_rate, 0.0), 1.0)
    crit_expected_mult = 1.0 + eff_cr * params.crit_dmg
    base_dmg = params.base_stat * params.skill_multiplier + params.flat_damage_bonus
    dmg_mult = 1.0 + params.dmg_bonus

    if params.game == "genshin":
        def_mult = (params.char_level + 100.0) / (
            (params.char_level + 100.0) + (params.enemy_level + 100.0) * (1.0 - params.def_shred)
        )
        res_mult = _genshin_res_multiplier(params.enemy_res)
        extra_mult = _genshin_reaction_multiplier(params.reaction, params.em)
    else:
        # Honkai: Star Rail formula
        def_mult = (params.char_level + 20.0) / (
            (params.char_level + 20.0) + (params.enemy_level + 20.0) * (1.0 - params.def_shred)
        )
        res_mult = max(0.1, min(2.0, 1.0 - params.enemy_res))
        toughness_mult = 1.0 if params.enemy_broken else 0.9
        vuln_mult = 1.0 + params.vulnerability
        extra_mult = toughness_mult * vuln_mult

    non_crit = base_dmg * dmg_mult * def_mult * res_mult * extra_mult
    crit = non_crit * (1.0 + params.crit_dmg)
    expected = non_crit * crit_expected_mult
    dps = expected / params.rotation_seconds

    return {
        "game": params.game,
        "non_crit": round(non_crit, 2),
        "crit": round(crit, 2),
        "expected_damage": round(expected, 2),
        "dps": round(dps, 2),
        "multipliers": {
            "dmg_mult": round(dmg_mult, 4),
            "crit_expected_mult": round(crit_expected_mult, 4),
            "def_mult": round(def_mult, 4),
            "res_mult": round(res_mult, 4),
            "extra_mult": round(extra_mult, 4),
        },
    }


def _parse_kv_args(args_text: str) -> dict[str, Any]:
    alias_map = {
        "atk": "base_stat",
        "hp": "base_stat",
        "def": "base_stat",
        "stat": "base_stat",
        "mult": "skill_multiplier",
        "mv": "skill_multiplier",
        "dmg": "dmg_bonus",
        "cr": "crit_rate",
        "cd": "crit_dmg",
        "rot": "rotation_seconds",
        "res": "enemy_res",
        "shred": "def_shred",
        "vuln": "vulnerability",
        "broken": "enemy_broken",
    }
    parsed: dict[str, Any] = {}
    for token in args_text.split():
        if "=" not in token:
            continue
        k, _, v = token.partition("=")
        key = alias_map.get(k.strip().lower(), k.strip().lower())
        val = v.strip()
        if val.endswith("%"):
            parsed[key] = float(val[:-1]) / 100.0
        elif val.lower() in {"true", "false"}:
            parsed[key] = val.lower() == "true"
        else:
            try:
                parsed[key] = float(val) if "." in val else int(val)
            except ValueError:
                parsed[key] = val
    return parsed


class DPSCalcPlugin(BasePlugin):
    name = "dps_calc"
    version = "1.0.0"
    description = "Deterministic Genshin Impact & Honkai: Star Rail damage and DPS calculator"

    @command(
        "dps",
        aliases=("calc",),
        help="Calculate deterministic DPS: /dps atk=2200 mult=3.5 cr=75% cd=180% dmg=90% [game=genshin|hsr]",
    )
    async def cmd_dps(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        if not args.strip():
            return (
                "Usage: /dps atk=2200 mult=3.5 cr=75% cd=180% dmg=90% "
                "[game=genshin|hsr] [reaction=vaporize_pyro] [em=120] [rot=1]"
            )
        try:
            raw = _parse_kv_args(args)
            params = DPSCalcInput.model_validate(raw)
        except Exception as exc:
            return f"Invalid DPS parameters: {exc}"

        res = compute_dps(params)
        return (
            f"[{res['game'].upper()} DPS Calc]\n"
            f"  Non-Crit: {res['non_crit']:,.1f}\n"
            f"  Crit:     {res['crit']:,.1f}\n"
            f"  Expected: {res['expected_damage']:,.1f}\n"
            f"  DPS:      {res['dps']:,.1f} /s"
        )

    @tool(
        name="calculate_dps",
        description=(
            "Deterministically calculate Genshin Impact or Honkai: Star Rail hit damage and expected DPS "
            "(base stat, skill multiplier, crit rate/dmg, DMG bonus, DEF/RES, reaction/EM, or HSR break/vuln)."
        ),
        args_schema=DPSCalcInput,
    )
    async def tool_calculate_dps(self, args: DPSCalcInput, ctx: ToolContext) -> dict[str, Any]:
        return compute_dps(args)
