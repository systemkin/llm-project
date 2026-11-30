"""Сообщества графа и их сводки. Требование FR-3."""

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

SEED = 7
MAX_SUMMARY_WORDS = 150


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    if graph.number_of_nodes() == 0:
        return []

    # Считаем (для алгоритма Лувена) граф ненаправленным. веса встречных рёбер складываются:
    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes)
    for u, v, data in graph.edges(data=True):
        w = float(data.get("weight", 1))
        if undirected.has_edge(u, v):
            undirected[u][v]["weight"] += w
        else:
            undirected.add_edge(u, v, weight=w)

    partition = nx.algorithms.community.louvain_communities(
        undirected, weight="weight", seed=SEED
    )

    # Сортировка сообществ (Нет гарантии порядка сообществ на разных прогонах даже при одном сиде)
    ordered = sorted(partition, key=lambda members: min(members))
    return [
        Community(community_id=index, nodes=sorted(members))
        for index, members in enumerate(ordered)
    ]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: сущности по именам и кодам, ключевые связи, узлы отказов, замены деталей.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует,
    но обязана называть сущности: по сводкам потом ищут ответы на обзорные вопросы.
    """
    if not community.nodes:
        return ""

    nodes = set(community.nodes)
    subgraph = graph.subgraph(nodes)

    def label(node_id: str) -> str:
        attrs = graph.nodes[node_id]
        return f"{attrs.get('name', node_id)} ({attrs.get('type', '?')})"

    # 1. Состав по типам — все имена сущностей, сводка обязана перечислить их все.
    by_type: dict[str, list[str]] = {}
    for node in nodes:
        entity_type = graph.nodes[node].get("type", "?")
        by_type.setdefault(entity_type, []).append(graph.nodes[node].get("name", node))

    # 2. Связи: сколько рёбер по каждому типу и все рёбра с весами, тяжёлые впереди.
    relations_count: dict[str, int] = {}
    weighted_edges: list[tuple[int, str, str, str]] = []
    for subject, obj, data in subgraph.edges(data=True):
        rel_type = data.get("type", "?")
        relations_count[rel_type] = relations_count.get(rel_type, 0) + 1
        weighted_edges.append((int(data.get("weight", 1)), subject, obj, rel_type))
    weighted_edges.sort(key=lambda item: (-item[0], item[1], item[2]))

    # 3. Суммарный вес отказов: по узлам и по моделям — для вопросов «что чаще всего отказывает».
    failed_by_unit: dict[str, int] = {}
    failed_by_model: dict[str, int] = {}
    for subject, obj, data in subgraph.edges(data=True):
        if data.get("type") == "FAILED":
            weight = int(data.get("weight", 1))
            unit = label(obj)
            failed_by_unit[unit] = failed_by_unit.get(unit, 0) + weight
            model = label(subject)
            failed_by_model[model] = failed_by_model.get(model, 0) + weight

    # 4. Замены деталей — для вопросов о снятых с производства деталях.
    replacements = sorted(
        f"{label(subject)} - REPLACED_BY -> {label(obj)}"
        for subject, obj, data in subgraph.edges(data=True)
        if data.get("type") == "REPLACED_BY"
    )

    lines = ["Состав сообщества (перечисли в сводке все эти сущности точными именами):"]
    for entity_type in sorted(by_type):
        names = sorted(by_type[entity_type])
        lines.append(f"{entity_type} ({len(names)}): {', '.join(names)}")
    by_relation = ", ".join(f"{r} — {n}" for r, n in sorted(relations_count.items()))
    lines.append(f"Всего узлов {len(nodes)}, связей {len(weighted_edges)} (по типам: {by_relation}).")
    lines.append("Связи (вес — суммарная подтверждённость по документам):")
    lines.extend(f"{label(s)} - {r} -> {label(o)} (вес {w})" for w, s, o, r in weighted_edges)
    if failed_by_unit:
        lines.append("Суммарный вес отказов по узлам:")
        ranked = sorted(failed_by_unit.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.extend(f"{unit}: {weight}" for unit, weight in ranked)
    if failed_by_model:
        lines.append("Суммарный вес отказов по моделям:")
        ranked_models = sorted(failed_by_model.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.extend(f"{model}: {weight}" for model, weight in ranked_models)
    if replacements:
        lines.append("Замены деталей (старая -> новая):")
        lines.extend(replacements)

    system = (
        "Ты пишешь сводку сообщества графа знаний сервисной службы. По этой сводке ищут ответы на "
        "обзорные вопросы, поэтому сводка обязана называть сами сущности, а не только их количество. "
        f"Длина — не больше {MAX_SUMMARY_WORDS} слов. "
        "Пиши по-русски сплошным текстом, без заголовков и списков. "
        "Используй только имена, коды, связи и числа из данных — ничего не додумывай и не пересчитывай. "
        "Построй сводку так: 1) перечисли все сущности сообщества точными именами и кодами; "
        "2) назови 2-4 самые тяжёлые связи конкретных сущностей, указав коды и веса; "
        "3) если есть суммарный вес отказов, назови узел с наибольшим весом и модель с наибольшим "
        "весом, указав сами веса; "
        "4) если есть замены деталей, перечисли старые детали точными кодами и их новые замены."
    )
    user = f"Сообщество №{community.community_id}. Данные:\n" + "\n".join(lines)

    response = llm.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=400,
    )
    return _limit_words(response.content.strip(), MAX_SUMMARY_WORDS)


def _limit_words(text: str, limit: int) -> str:
    """Гарантирует не больше `limit` слов, обрезая по границе слова."""
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]).rstrip(",;:.!?…") + "…"