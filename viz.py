import os

from langchain_openai import ChatOpenAI

from nutri_multiagent.graph import build_graph
from nutri_multiagent.config import BASE_URL, API_KEY, MODEL_NAME, LLM_TEMPERATURE


def make_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_NAME,
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=LLM_TEMPERATURE,
        max_retries=0,
        timeout=120,
    )


def print_nodes_and_edges(graph) -> None:
    print("=== Узлы графа ===")
    try:
        nodes = getattr(graph, "nodes", None)
        if isinstance(nodes, dict):
            for name in nodes.keys():
                print(f"- {name}")
        elif hasattr(graph, "nodes"):
            for name in list(graph.nodes):
                print(f"- {name}")
        else:
            print("Не удалось прочитать graph.nodes")
    except Exception as e:
        print(f"Ошибка при разборе узлов: {e}")

    print("\n=== Рёбра графа ===")
    try:
        edges = getattr(graph, "edges", None)
        if not edges:
            print("Рёбра отсутствуют или не читаются.")
            return

        for e in edges:
            source = getattr(e, "source", "?")
            target = getattr(e, "target", "?")
            conditional = getattr(e, "conditional", False)
            cond_str = " (conditional)" if conditional else ""
            print(f"- {source} -> {target}{cond_str}")
    except Exception as e:
        print(f"Ошибка при разборе рёбер: {e}")


def print_mermaid(graph) -> None:
    """
    Печатаем схему в формате mermaid (graph TD ...),
    которую можно вставить в отчёт или в онлайн-редактор.
    """
    print("\n=== Mermaid-диаграмма графа (скопируй в отчёт или mermaid.live) ===")
    print("graph TD")

    node_labels = {
        "__start__": "START",
        "__end__": "END",
    }

    try:
        edges = getattr(graph, "edges", None)
        if not edges:
            print("%% не удалось прочитать graph.edges")
            return

        for e in edges:
            source = getattr(e, "source", "?")
            target = getattr(e, "target", "?")
            conditional = getattr(e, "conditional", False)

            s_label = node_labels.get(source, source)
            t_label = node_labels.get(target, target)

            if conditional:
                print(f"    {s_label} -->|cond| {t_label}")
            else:
                print(f"    {s_label} --> {t_label}")
    except Exception as ex:
        print(f"%% ошибка при построении mermaid: {ex}")


def main() -> None:
    llm = make_llm()
    app = build_graph(llm)

    try:
        graph = app.get_graph()
    except AttributeError:
        graph = app

    print_nodes_and_edges(graph)
    print_mermaid(graph)

    out_dir = os.path.join(os.path.dirname(__file__), "artifacts")
    os.makedirs(out_dir, exist_ok=True)
    mermaid_path = os.path.join(out_dir, "nutri_graph.mmd")

    try:
        from io import StringIO
        buf = StringIO()
        buf.write("graph TD\n")
        edges = getattr(graph, "edges", None) or []
        node_labels = {"__start__": "START", "__end__": "END"}
        for e in edges:
            source = getattr(e, "source", "?")
            target = getattr(e, "target", "?")
            conditional = getattr(e, "conditional", False)
            s_label = node_labels.get(source, source)
            t_label = node_labels.get(target, target)
            if conditional:
                buf.write(f"    {s_label} -->|cond| {t_label}\n")
            else:
                buf.write(f"    {s_label} --> {t_label}\n")
        with open(mermaid_path, "w", encoding="utf-8") as f:
            f.write(buf.getvalue())
        print(f"\nMermaid-описание графа сохранено в: {mermaid_path}")
    except Exception as e:
        print(f"\nНе удалось сохранить mermaid-файл: {e}")


if __name__ == "__main__":
    main()
