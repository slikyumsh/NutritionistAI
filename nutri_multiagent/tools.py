from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Dict, Any, Optional, Tuple
import math

Sex = Literal["male", "female"]


def calc_bmi(height_cm: float, weight_kg: float) -> float:
    if height_cm <= 0:
        raise ValueError("height_cm must be > 0")
    h = height_cm / 100.0
    return round(weight_kg / (h * h), 2)


def mifflin_st_jeor_bmr(sex: Sex, height_cm: float, weight_kg: float, age: int) -> float:
    # BMR = 10*w + 6.25*h - 5*a + s, s = +5 (men) / -161 (women)
    s = 5 if sex == "male" else -161
    return 10 * weight_kg + 6.25 * height_cm - 5 * age + s


_ACTIVITY = {
    "low": 1.2,
    "light": 1.375,
    "moderate": 1.55,
    "high": 1.725,
    "very_high": 1.9,
}


def calc_calorie_targets(
    sex: Sex,
    height_cm: float,
    weight_kg: float,
    age: int,
    activity: str,
    goal: str,
) -> Dict[str, float]:
    activity = activity.lower().strip()
    if activity not in _ACTIVITY:
        raise ValueError(f"activity must be one of {list(_ACTIVITY.keys())}")
    bmr = mifflin_st_jeor_bmr(sex, height_cm, weight_kg, age)
    tdee = bmr * _ACTIVITY[activity]

    # простая схема цели:
    # похудение: -15%, набор: +10%, поддержание: 0%
    goal = goal.lower().strip()
    if goal in ("cut", "lose", "похудение", "снижение", "похудеть"):
        target = tdee * 0.85
    elif goal in ("bulk", "gain", "набор", "масса", "набрать"):
        target = tdee * 1.10
    else:
        target = tdee

    return {
        "bmr": round(bmr, 0),
        "tdee": round(tdee, 0),
        "target_kcal": round(target, 0),
    }


def calc_macro_targets(
    target_kcal: float,
    protein_g_per_kg: float,
    fat_pct: float,
    weight_kg: float,
) -> Dict[str, float]:
    # белок: g/kg, жир: % калорий, угли: остаток
    protein_g = protein_g_per_kg * weight_kg
    protein_kcal = protein_g * 4

    fat_kcal = target_kcal * fat_pct
    fat_g = fat_kcal / 9

    carbs_kcal = max(0.0, target_kcal - protein_kcal - fat_kcal)
    carbs_g = carbs_kcal / 4

    return {
        "p": round(protein_g, 0),
        "f": round(fat_g, 0),
        "c": round(carbs_g, 0),
    }


def _default_meal_distribution(meals_per_day: int) -> list[float]:
    """
    Распределение калорий по дням.
    Сумма коэффициентов ~1.0. Если кол-во приёмов не известно — равномерно.
    """
    patterns = {
        2: [0.45, 0.55],                          # завтрак + ужин
        3: [0.25, 0.35, 0.40],                    # завтрак / обед / ужин
        4: [0.25, 0.30, 0.20, 0.25],              # завтрак / обед / перекус / ужин
        5: [0.20, 0.25, 0.20, 0.20, 0.15],        # завтрак / перекус / обед / перекус / ужин
    }
    ratios = patterns.get(meals_per_day)
    if not ratios:
        # fallback: равномерно
        return [1.0 / meals_per_day for _ in range(meals_per_day)]
    s = sum(ratios)
    if s <= 0:
        return [1.0 / meals_per_day for _ in range(meals_per_day)]
    return [r / s for r in ratios]


def split_daily_targets(
    target_kcal: float,
    macros: Dict[str, float],
    meals_per_day: int,
) -> Dict[str, Dict[str, float]]:
    """
    Делим суточные калории и БЖУ по приёмам пищи НЕ равномерно.
    Используем шаблоны распределения из _default_meal_distribution.
    """
    ratios = _default_meal_distribution(meals_per_day)
    out: Dict[str, Dict[str, float]] = {}

    total_p = float(macros["p"])
    total_f = float(macros["f"])
    total_c = float(macros["c"])

    for i, r in enumerate(ratios):
        out[str(i)] = {
            "kcal": round(target_kcal * r, 0),
            "p": round(total_p * r, 0),
            "f": round(total_f * r, 0),
            "c": round(total_c * r, 0),
        }
    return out


def scale_serving(base: Dict[str, float], multiplier: float) -> Dict[str, float]:
    return {
        "kcal": round(base["kcal"] * multiplier, 0),
        "p": round(base["p"] * multiplier, 1),
        "f": round(base["f"] * multiplier, 1),
        "c": round(base["c"] * multiplier, 1),
    }


def find_multiplier_to_match_kcal(
    base_kcal: float,
    target_kcal: float,
    min_mult: float = 0.5,
    max_mult: float = 2.5,
) -> float:
    if base_kcal <= 0:
        return 1.0
    m = target_kcal / base_kcal
    return max(min_mult, min(max_mult, m))
