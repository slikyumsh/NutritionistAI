from __future__ import annotations

import os
from dotenv import load_dotenv

from nutri_multiagent.llm import make_llm
from nutri_multiagent.config import USER_ID
from nutri_multiagent.graph import build_graph

def main():
    llm = make_llm()
    app = build_graph(llm)

    user_id = USER_ID

    print("Nutri Multi-Agent Meal Planner")
    print("Пиши запросы. Примеры:")
    print("- Сохрани профиль: рост 178, вес 86, возраст 22, мужчина, активность moderate, цель похудение")
    print("- Рассчитай цели")
    print("- Меню на неделю без рыбы и без молочки, 3 приёма пищи")
    print("- Список покупок")
    print("Выход: Ctrl+C\n")

    while True:
        try:
            q = input("> ").strip()
        except KeyboardInterrupt:
            print("\nПока!")
            break
        if not q:
            continue

        state = {"query": q, "user_id": user_id}
        out = app.invoke(state)
        print("\n" + (out.get("final_answer") or "(no output)") + "\n")

if __name__ == "__main__":
    main()
