from __future__ import annotations

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

from .state import AppState
from .agents import (
    router_node,
    profile_node,
    menu_planner_node,
    macro_portion_node,
    shopping_node,
    formatter_node,
)


def build_graph(llm: ChatOpenAI):
    g = StateGraph(AppState)

    g.add_node("router", router_node(llm))
    g.add_node("profile", profile_node(llm))
    g.add_node("menu", menu_planner_node(llm))
    g.add_node("macros", macro_portion_node())
    g.add_node("shopping", shopping_node())
    g.add_node("format", formatter_node())

    g.set_entry_point("router")

    def route_after_router(state: AppState) -> str:
        intent = state.get("intent", "unknown")

        if intent == "plan_full":
            return "profile"

        if intent in ("update_profile", "calc_targets"):
            return "profile"
        if intent in ("plan_week", "adjust_menu"):
            return "menu"
        if intent == "shopping_list":
            return "shopping"
        return "format"

    g.add_conditional_edges(
        "router",
        route_after_router,
        {
            "profile": "profile",
            "menu": "menu",
            "shopping": "shopping",
            "format": "format",
        },
    )

    def after_profile(state: AppState) -> str:
        intent = state.get("intent", "unknown")
        if not state.get("_profile_ready", False):
            return "format"

        if intent == "plan_full":
            return "menu"

        q = (state.get("query") or "").lower()
        if "меню" in q or "недел" in q:
            return "menu"
        return "format"

    g.add_conditional_edges(
        "profile",
        after_profile,
        {
            "menu": "menu",
            "format": "format",
        },
    )

    g.add_edge("menu", "macros")

    def after_macros(state: AppState) -> str:
        intent = state.get("intent", "unknown")
        q = (state.get("query") or "").lower()
        asked_shopping = ("список покуп" in q) or ("покупк" in q and "список" in q)

        if intent in ("shopping_list", "plan_full") or asked_shopping:
            return "shopping"
        return "format"

    g.add_conditional_edges(
        "macros",
        after_macros,
        {
            "shopping": "shopping",
            "format": "format",
        },
    )

    g.add_edge("shopping", "format")
    g.add_edge("format", END)

    return g.compile()
