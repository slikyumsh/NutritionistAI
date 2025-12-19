from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from .state import AppState
from . import tools as t
from .recipes import load_recipes, filter_recipes
from . import memory
from . import prompts


def _trace(state: AppState, kind: str, name: str, **info: Any) -> None:
    """
    Записываем шаг в цепочке агентов/тулов.
    kind: "agent", "agent_start", "agent_end", "tool"
    name: имя агента или инструмента
    info: доп. поля (intent, args и т.п.)
    """
    trail = state.get("trace") or []
    trail.append({"kind": kind, "name": name, "info": info})
    state["trace"] = trail  

def _invoke_llm(llm: ChatOpenAI, system: str, user: str) -> str:
    msg = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    content = msg.content
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    return json.dumps(content, ensure_ascii=False)


def _safe_json_loads(s: str) -> Dict[str, Any]:
    """Достаём первый валидный JSON из ответа LLM"""
    if s is None:
        raise ValueError("LLM returned None")
    if not isinstance(s, str):
        s = json.dumps(s, ensure_ascii=False)

    s = s.strip()
    if not s:
        raise ValueError("Empty LLM response")

    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s, flags=re.IGNORECASE)
    s = s.strip()

    brace = s.find("{")
    bracket = s.find("[")
    candidates = [p for p in (brace, bracket) if p != -1]
    if not candidates:
        raise ValueError(f"No JSON found in LLM response: {s[:200]!r}")
    start_idx = min(candidates)
    s2 = s[start_idx:]

    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(s2)

    if isinstance(obj, list):
        return {"_list": obj}
    if not isinstance(obj, dict):
        return {"_value": obj}
    return obj


def _normalize_preferences_from_query(q: str, prefs: Dict[str, Any]) -> Dict[str, Any]:
    ql = (q or "").lower()
    avoid = set((prefs.get("avoid_tags") or []))

    if "без рыбы" in ql or "без рыб" in ql:
        avoid.add("fish")
    if "без молочки" in ql or "без молоч" in ql or "без молочн" in ql:
        avoid.add("dairy")

    m = re.search(r"(\d+)\s*(?:при[её]м\w*)\s*пищ", ql)
    if m:
        n = int(m.group(1))
        if 2 <= n <= 6:
            prefs["meals_per_day"] = n

    prefs["avoid_tags"] = sorted(list(avoid))
    return prefs


def _day_factors(num_days: int) -> List[float]:
    """
    чтобы дни отличались по калоражу, но среднее сохранялось.
    """
    base = [0.9, 1.05, 0.95, 1.1, 0.9, 1.05, 1.0]
    if num_days <= len(base):
        factors = base[:num_days]
    else:
        k = (num_days + len(base) - 1) // len(base)
        factors = (base * k)[:num_days]
    s = sum(factors)
    if s <= 0:
        return [1.0] * num_days
    avg = s / num_days
    return [f / avg for f in factors]


def router_node(llm: ChatOpenAI):
    def _node(state: AppState) -> AppState:
        q = state.get("query", "")
        out = _invoke_llm(llm, prompts.ROUTER_SYSTEM, q)
        data = _safe_json_loads(out)
        intent = data.get("intent", "unknown")
        state["intent"] = intent
        _trace(state, "agent", "router", intent=intent, query=q)
        return state
    return _node


def profile_node(llm: ChatOpenAI):
    """Tool-calling loop: calc_bmi -> calc_calorie_targets
    Если LLM не вызвал calc_macro_targets — считаем макросы сами
    """
    def _node(state: AppState) -> AppState:
        _trace(state, "agent_start", "profile")

        user_id = state.get("user_id", "default")
        persisted = memory.load_user(user_id)
        profile = persisted.get("profile", {})
        preferences = persisted.get("preferences", {})

        q = state.get("query", "")

        bmi = persisted.get("bmi")
        calorie_targets = persisted.get("calorie_targets")
        macro_targets = persisted.get("macro_targets")

        tool_context = {
            "profile": profile,
            "preferences": preferences,
            "bmi": bmi,
            "calorie_targets": calorie_targets,
            "macro_targets": macro_targets,
        }

        for _ in range(6):
            user_msg = (
                f"Текст пользователя: {q}\n"
                f"Текущий контекст: {json.dumps(tool_context, ensure_ascii=False)}"
            )
            out = _invoke_llm(llm, prompts.PROFILE_SYSTEM, user_msg)
            data = _safe_json_loads(out)

            if "final" in data:
                fin = data["final"]
                upd = fin.get("profile_update", {}) or {}
                if isinstance(upd, dict):
                    profile.update(upd.get("profile", upd) if "profile" in upd else upd)
                if "preferences" in upd and isinstance(upd["preferences"], dict):
                    preferences.update(upd["preferences"])

                # логика готовности профиля
                needed_keys = ["height_cm", "weight_kg", "age", "sex", "activity", "goal"]
                have_profile = all(k in profile for k in needed_keys)
                have_cal = calorie_targets is not None

                if have_profile and have_cal:
                    # если макросов ещё нет — считаем по дефолтам
                    if macro_targets is None:
                        try:
                            _trace(
                                state,
                                "tool",
                                "calc_macro_targets (autofill)",
                                args={
                                    "target_kcal": calorie_targets["target_kcal"],
                                    "protein_g_per_kg": 1.8,
                                    "fat_pct": 0.25,
                                    "weight_kg": profile["weight_kg"],
                                },
                            )
                            macro_targets = t.calc_macro_targets(
                                target_kcal=float(calorie_targets["target_kcal"]),
                                protein_g_per_kg=1.8,   # дефолт для похудения/поддержания
                                fat_pct=0.25,           # 25% калорий из жиров
                                weight_kg=float(profile["weight_kg"]),
                            )
                            tool_context["macro_targets"] = macro_targets
                        except Exception as e:
                            # если по какой-то причине не смогли — профиль всё равно есть,
                            # но без макросов. В plan_full мы всё равно сможем построить меню
                            # на уровне калорий.
                            _trace(state, "tool", "calc_macro_targets (autofill_failed)", error=str(e))
                    ready = True
                else:
                    ready = False

                # сохраняем всё в память
                persisted["profile"] = profile
                persisted["preferences"] = preferences
                if bmi is not None:
                    persisted["bmi"] = bmi
                if calorie_targets is not None:
                    persisted["calorie_targets"] = calorie_targets
                if macro_targets is not None:
                    persisted["macro_targets"] = macro_targets
                memory.save_user(user_id, persisted)

                # кладём в state
                state["profile"] = profile
                state["preferences"] = preferences
                if bmi is not None:
                    state["bmi"] = bmi
                if calorie_targets is not None:
                    state["calorie_targets"] = calorie_targets
                if macro_targets is not None:
                    state["macro_targets"] = macro_targets

                state["final_answer"] = fin.get("notes", "Профиль обновлён.")
                state["_profile_ready"] = ready
                _trace(state, "agent_end", "profile", ready=ready)
                return state

            tool = data.get("tool")
            args = data.get("args", {})

            if tool == "calc_bmi":
                _trace(state, "tool", "calc_bmi", args=args)
                bmi = t.calc_bmi(float(args["height_cm"]), float(args["weight_kg"]))
                tool_context["bmi"] = bmi
            elif tool == "calc_calorie_targets":
                _trace(state, "tool", "calc_calorie_targets", args=args)
                calorie_targets = t.calc_calorie_targets(
                    sex=args["sex"],
                    height_cm=float(args["height_cm"]),
                    weight_kg=float(args["weight_kg"]),
                    age=int(args["age"]),
                    activity=args["activity"],
                    goal=args["goal"],
                )
                tool_context["calorie_targets"] = calorie_targets
            elif tool == "calc_macro_targets":
                _trace(state, "tool", "calc_macro_targets", args=args)
                macro_targets = t.calc_macro_targets(
                    target_kcal=float(args["target_kcal"]),
                    protein_g_per_kg=float(args["protein_g_per_kg"]),
                    fat_pct=float(args["fat_pct"]),
                    weight_kg=float(args["weight_kg"]),
                )
                tool_context["macro_targets"] = macro_targets
            else:
                state["final_answer"] = (
                    "Не понял вызов. Попробуй иначе "
                    "сформулировать параметры профиля."
                )
                state["_profile_ready"] = False
                _trace(state, "agent_end", "profile", ready=False, error="unknown_tool")
                return state

        # если 6 циклов прошли и финала нет
        state["final_answer"] = (
            "Не удалось стабильно вычислить профиль. Укажи рост, вес, возраст, "
            "пол и активность одним сообщением."
        )
        state["_profile_ready"] = False
        _trace(state, "agent_end", "profile", ready=False, error="max_loops")
        return state

    return _node


def menu_planner_node(llm: ChatOpenAI):
    def _node(state: AppState) -> AppState:
        _trace(state, "agent_start", "menu")

        user_id = state.get("user_id", "default")
        persisted = memory.load_user(user_id)

        prefs = state.get("preferences") or persisted.get("preferences", {})
        prefs = _normalize_preferences_from_query(state.get("query", ""), prefs)

        avoid_tags = prefs.get("avoid_tags", [])
        meals_per_day = int(prefs.get("meals_per_day", 3))

        calorie_targets = state.get("calorie_targets") or persisted.get("calorie_targets")
        macro_targets = state.get("macro_targets") or persisted.get("macro_targets")

        if not calorie_targets or not macro_targets:
            state["final_answer"] = (
                "Сначала рассчитай цели (ИМТ/калории/БЖУ). "
                "Напиши: 'Рассчитай цели' или обнови профиль."
            )
            _trace(state, "agent_end", "menu", error="no_targets")
            return state

        all_recipes = load_recipes()
        allowed = filter_recipes(all_recipes, avoid_tags)

        compact = [
            {
                "id": r["id"],
                "name": r["name"],
                "tags": r.get("tags", []),
                "base": r["base_serving"],
            }
            for r in allowed
        ]

        user_payload = json.dumps(
            {
                "user_request": state.get("query", ""),
                "meals_per_day": meals_per_day,
                "targets": {
                    "kcal": calorie_targets["target_kcal"],
                    "macros": macro_targets,
                },
                "avoid_tags": avoid_tags,
                "recipes": compact,
            },
            ensure_ascii=False,
        )

        out = _invoke_llm(llm, prompts.MENU_SYSTEM, user_payload)
        data = _safe_json_loads(out)

        week_menu = data.get("week_menu")
        if not isinstance(week_menu, dict):
            state["final_answer"] = (
                "Не получилось составить меню. Попробуй уточнить ограничения "
                "(например, 'без рыбы', '3 приёма пищи')."
            )
            _trace(state, "agent_end", "menu", error="bad_week_menu")
            return state

        persisted["preferences"] = prefs
        memory.save_user(user_id, persisted)

        state["preferences"] = prefs
        state["week_menu"] = week_menu
        state["_meals_per_day"] = meals_per_day

        _trace(state, "agent_end", "menu", days=len(week_menu))
        return state

    return _node


def macro_portion_node():
    def _node(state: AppState) -> AppState:
        _trace(state, "agent_start", "macros")

        user_id = state.get("user_id", "default")
        persisted = memory.load_user(user_id)

        calorie_targets = state.get("calorie_targets") or persisted.get("calorie_targets")
        macro_targets = state.get("macro_targets") or persisted.get("macro_targets")
        prefs = state.get("preferences") or persisted.get("preferences", {})
        meals_per_day = int(state.get("_meals_per_day") or prefs.get("meals_per_day", 3))

        week_menu = state.get("week_menu")
        if not week_menu:
            _trace(state, "agent_end", "macros", error="no_week_menu")
            return state

        recipes = {r["id"]: r for r in load_recipes()}

        day_keys = sorted(
            week_menu.keys(),
            key=lambda x: int(re.findall(r"\d+", x)[0]) if re.findall(r"\d+", x) else x,
        )
        factors = _day_factors(len(day_keys))

        enriched: Dict[str, List[Dict[str, Any]]] = {}
        for day_idx, day in enumerate(day_keys):
            factor = factors[day_idx]
            day_target_kcal = float(calorie_targets["target_kcal"]) * factor
            day_macros = {
                "p": float(macro_targets["p"]) * factor,
                "f": float(macro_targets["f"]) * factor,
                "c": float(macro_targets["c"]) * factor,
            }
            split = t.split_daily_targets(day_target_kcal, day_macros, meals_per_day)

            meals = week_menu[day]
            day_out: List[Dict[str, Any]] = []
            for idx, item in enumerate(meals):
                rid = item.get("recipe_id")
                rec = recipes.get(rid)
                if not rec:
                    continue
                target_meal = split[str(min(idx, meals_per_day - 1))]
                base = rec["base_serving"]
                mult = t.find_multiplier_to_match_kcal(
                    float(base["kcal"]),
                    float(target_meal["kcal"]),
                )
                totals = t.scale_serving(base, mult)

                day_out.append(
                    {
                        "meal": item.get("meal"),
                        "recipe_id": rid,
                        "name": rec["name"],
                        "portion_multiplier": round(mult, 2),
                        "totals": totals,
                        "ingredients": [
                            {
                                **ing,
                                "qty": (
                                    round(float(ing["qty"]) * mult, 1)
                                    if isinstance(ing.get("qty"), (int, float))
                                    else ing.get("qty")
                                ),
                            }
                            for ing in rec.get("ingredients", [])
                        ],
                    }
                )
            enriched[day] = day_out

        state["week_menu"] = enriched

        persisted["week_menu"] = enriched
        memory.save_user(user_id, persisted)

        _trace(state, "agent_end", "macros", days=len(enriched))
        return state

    return _node


def shopping_node():
    def _node(state: AppState) -> AppState:
        _trace(state, "agent_start", "shopping")

        user_id = state.get("user_id", "default")
        persisted = memory.load_user(user_id)

        week_menu = state.get("week_menu") or persisted.get("week_menu")
        if not week_menu:
            state["final_answer"] = (
                "Нет сохранённого меню. Сначала сделай 'Меню на неделю ...', "
                "потом запроси 'Список покупок'."
            )
            _trace(state, "agent_end", "shopping", error="no_week_menu")
            return state

        agg: Dict[tuple, float] = {}
        for _day, meals in week_menu.items():
            for m in meals:
                for ing in m.get("ingredients", []):
                    key = (ing.get("name"), ing.get("unit"))
                    qty = ing.get("qty", 0)
                    if isinstance(qty, (int, float)):
                        agg[key] = agg.get(key, 0.0) + float(qty)

        shopping: List[Dict[str, Any]] = []
        for (name, unit), qty in sorted(agg.items(), key=lambda x: x[0][0] or ""):
            shopping.append({"name": name, "unit": unit, "qty": round(qty, 1)})

        state["shopping_list"] = shopping

        persisted["shopping_list"] = shopping
        memory.save_user(user_id, persisted)

        _trace(state, "agent_end", "shopping", items=len(shopping))
        return state

    return _node


def _fmt_profile_block(
    profile: Dict[str, Any],
    bmi: Any,
    cal: Any,
    macros: Any,
) -> str:
    lines: List[str] = []
    if profile:
        lines.append("### Профиль")
        if "height_cm" in profile:
            lines.append(f"- Рост: {profile['height_cm']} см")
        if "weight_kg" in profile:
            lines.append(f"- Вес: {profile['weight_kg']} кг")
        if "age" in profile:
            lines.append(f"- Возраст: {profile['age']}")
        if "sex" in profile:
            lines.append(f"- Пол: {profile['sex']}")
        if "activity" in profile:
            lines.append(f"- Активность: {profile['activity']}")
        if "goal" in profile:
            lines.append(f"- Цель: {profile['goal']}")
        lines.append("")
    if bmi is not None:
        lines.append(f"### ИМТ\n- ИМТ: **{bmi}**\n")
    if cal:
        lines.append("### Калории")
        lines.append(f"- BMR: {cal.get('bmr')} ккал")
        lines.append(f"- TDEE: {cal.get('tdee')} ккал")
        lines.append(f"- Цель: **{cal.get('target_kcal')} ккал/день**")
        lines.append("")
    if macros:
        lines.append("### Целевые БЖУ (грамм/день)")
        lines.append(f"- Белки: {macros.get('p')}")
        lines.append(f"- Жиры: {macros.get('f')}")
        lines.append(f"- Углеводы: {macros.get('c')}")
        lines.append("")
    return "\n".join(lines).strip()


def _fmt_week_menu(week_menu: Dict[str, Any]) -> str:
    out: List[str] = ["### Меню на неделю"]
    days = sorted(
        week_menu.keys(),
        key=lambda x: int(re.findall(r"\d+", x)[0]) if re.findall(r"\d+", x) else x,
    )
    for d in days:
        out.append(f"\n**{d.capitalize()}**")
        for m in week_menu[d]:
            name = m.get("name") or m.get("recipe_id")
            mult = m.get("portion_multiplier")
            totals = m.get("totals") or {}
            kcal = totals.get("kcal")
            p = totals.get("p")
            f = totals.get("f")
            c = totals.get("c")
            line = f"- {m.get('meal')}: {name}"
            if mult is not None:
                line += f" (порция x{mult})"
            if kcal is not None:
                line += f" — {kcal} ккал, Б/Ж/У {p}/{f}/{c}"
            out.append(line)
    return "\n".join(out).strip()


def _fmt_shopping_list(items: List[Dict[str, Any]]) -> str:
    out = ["### Список покупок"]
    for it in items:
        out.append(f"- {it['name']}: {it['qty']} {it.get('unit') or ''}".rstrip())
    return "\n".join(out).strip()


def _fmt_trace_block(trace: List[Dict[str, Any]]) -> str:
    if not trace:
        return ""
    lines = ["### Трассировка агентов (для отчёта)"]
    for i, step in enumerate(trace, 1):
        kind = step.get("kind")
        name = step.get("name")
        info = step.get("info") or {}
        if kind == "agent" and name == "router":
            lines.append(f"{i}. router → intent={info.get('intent')}")
        elif kind == "agent_start":
            lines.append(f"{i}. start agent: {name}")
        elif kind == "agent_end":
            extra = []
            if "ready" in info:
                extra.append(f"ready={info['ready']}")
            if "error" in info:
                extra.append(f"error={info['error']}")
            suffix = f" ({', '.join(extra)})" if extra else ""
            lines.append(f"{i}. end agent: {name}{suffix}")
        elif kind == "tool":
            args = info.get("args") or {}
            arg_keys = ", ".join(args.keys())
            lines.append(f"{i}. tool: {name}({arg_keys})")
        else:
            lines.append(f"{i}. {kind}: {name} {info}")
    return "\n".join(lines).strip()


def formatter_node():
    def _node(state: AppState) -> AppState:
        user_id = state.get("user_id", "default")
        persisted = memory.load_user(user_id)

        intent = state.get("intent", "unknown")

        profile = state.get("profile") or persisted.get("profile", {})
        bmi = state.get("bmi") if state.get("bmi") is not None else persisted.get("bmi")
        cal = state.get("calorie_targets") or persisted.get("calorie_targets")
        macros = state.get("macro_targets") or persisted.get("macro_targets")

        week_menu_state = state.get("week_menu")
        shopping_state = state.get("shopping_list")

        note = state.get("final_answer")
        trace = state.get("trace") or []

        parts: List[str] = []

        # профиль / пересчёт целей
        if intent in ("update_profile", "calc_targets"):
            if note:
                parts.append(note.strip())
            else:
                prof_block = _fmt_profile_block(profile, bmi, cal, macros)
                if prof_block:
                    parts.append(prof_block)
            trace_block = _fmt_trace_block(trace)
            if trace_block:
                parts.append(trace_block)
            state["final_answer"] = "\n\n".join(parts).strip()
            return state

        # меню
        if intent in ("plan_week", "adjust_menu"):
            prof_block = _fmt_profile_block(profile, bmi, cal, macros)
            if prof_block:
                parts.append(prof_block)
            if week_menu_state:
                parts.append(_fmt_week_menu(week_menu_state))
            else:
                parts.append(
                    "Меню не найдено для текущего запроса. "
                    "Сначала сделай 'Меню на неделю ...'."
                )
            trace_block = _fmt_trace_block(trace)
            if trace_block:
                parts.append(trace_block)
            state["final_answer"] = "\n\n".join(parts).strip()
            return state

        # список покупок
        if intent == "shopping_list":
            if shopping_state:
                parts.append(_fmt_shopping_list(shopping_state))
            else:
                if note:
                    parts.append(note.strip())
                else:
                    parts.append(
                        "Список покупок пока не сформирован. "
                        "Сначала сделай меню, затем запроси список покупок."
                    )
            trace_block = _fmt_trace_block(trace)
            if trace_block:
                parts.append(trace_block)
            state["final_answer"] = "\n\n".join(parts).strip()
            return state

        # полный план: профиль + меню + покупки в одном ответе
        if intent == "plan_full":
            prof_block = _fmt_profile_block(profile, bmi, cal, macros)
            if prof_block:
                parts.append(prof_block)
            if week_menu_state:
                parts.append(_fmt_week_menu(week_menu_state))
            else:
                parts.append("Меню не удалось сформировать.")
            if shopping_state:
                parts.append(_fmt_shopping_list(shopping_state))
            else:
                parts.append("Список покупок не удалось сформировать.")
            trace_block = _fmt_trace_block(trace)
            if trace_block:
                parts.append(trace_block)
            state["final_answer"] = "\n\n".join(parts).strip()
            return state

        # fallback/help/unknown
        if note:
            parts.append(note.strip())
        else:
            parts.append(
                "Напиши: 'Сохрани профиль: ...', 'Меню на неделю ...', "
                "'Сделай полный план питания на неделю' или 'Список покупок'."
            )
        trace_block = _fmt_trace_block(trace)
        if trace_block:
            parts.append(trace_block)
        state["final_answer"] = "\n\n".join(parts).strip()
        return state

    return _node
