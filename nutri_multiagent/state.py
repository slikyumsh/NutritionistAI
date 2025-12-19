from __future__ import annotations

from typing import TypedDict, Literal, Any, List, Dict


Intent = Literal[
    "update_profile",   # обновление/задача профиля + расчёт целей
    "calc_targets",     # только пересчёт целей по уже сохранённому профилю
    "plan_week",        # меню на неделю
    "adjust_menu",      # изменить текущее меню / условия
    "shopping_list",    # только список покупок
    "plan_full",        # полный цикл: профиль (если нужно) + цели + меню + список покупок
    "help",             # подсказка/объяснение
    "unknown",
]


class AppState(TypedDict, total=False):
    # вход
    query: str
    user_id: str
    intent: Intent

    # память / профиль
    profile: dict
    bmi: float
    calorie_targets: dict   # {"bmr":..., "tdee":..., "target_kcal":...}
    macro_targets: dict     # {"p":..., "f":..., "c":...}
    preferences: dict       # {"avoid_tags": [...], "meals_per_day": 3, ...}
    session_history: list

    # рабочие структуры
    week_menu: dict         # меню на неделю (с порциями и БЖУ)
    shopping_list: list     # агрегированный список покупок

    # служебные поля для маршрутизации
    _profile_ready: bool
    _meals_per_day: int

    # трейс для отчёта
    trace: List[Dict[str, Any]]

    # финальный ответ пользователю
    final_answer: str
