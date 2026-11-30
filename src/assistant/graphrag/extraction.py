"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    EXTRACTION_SCHEMA,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

_SYSTEM = (
    "Ты извлекаешь сущности и связи из фрагмента документации сервисной службы.\n"
    "Верни только JSON без пояснений.\n\n"
    "Типы сущностей: ProductLine, Model, Component, Part, ErrorCode, Procedure, Supplier.\n"
    "Коды моделей, деталей, ошибок и регламентов записывай канонически: AR-210, P-1042B, E-17, SP-104.\n"
    "Названия линеек, узлов и поставщиков бери только из словаря ниже.\n\n"
    "Допустимые связи и их направление (в скобках — как связь может быть сформулирована в тексте):\n"
    "Model -BELONGS_TO-> ProductLine  (модель входит в линейку)\n"
    "Model -HAS_PART-> Part  (в состав модели входит деталь; модель и деталь названы кодами)\n"
    "Part -IS_A-> Component  (деталь является таким-то узлом)\n"
    "ErrorCode -INDICATES-> Component  (код ошибки указывает на отказ такого узла)\n"
    "ErrorCode -FIXED_BY-> Procedure  (ошибка устраняется по регламенту/процедуре SP-...; "
    "субъект — ВСЕГДА код ошибки E-…, объект — регламент SP-…, даже если в тексте регламент "
    "назван первым: «Процедура SP-108 устраняет ошибку E-18» → E-18 -FIXED_BY-> SP-108)\n"
    "Part -REPLACED_BY-> Part  (старая деталь заменена новой: «X снята с производства, вместо неё "
    "устанавливается Y», «X заменена на Y», «используйте Y вместо X». Субъект — СТАРАЯ деталь, объект — НОВАЯ)\n"
    "Part -SUPPLIED_BY-> Supplier  (поставщик детали)\n"
    "Model -FAILED-> Component  (у модели отказывает этот узел)\n\n"
    "Не меняй направление связей: типы субъекта и объекта — строго как в списке выше, "
    "даже если в предложении они стоят в обратном порядке.\n\n"
    "ОБЯЗАТЕЛЬНО извлекай HAS_PART. Если в тексте перечислены детали, установленные в модели "
    "(«В AR-210 установлены следующие узлы», раздел «Состав узлов», строки вида "
    "«компрессор — деталь P-1010, поставщик ...»), добавь для КАЖДОЙ такой детали отдельную связь "
    "Model -HAS_PART-> Part. Для каждой такой детали извлеки также Part -IS_A-> Component и "
    "Part -SUPPLIED_BY-> Supplier, если узел и поставщик указаны в тексте. HAS_PART не заменяет "
    "эти связи, а добавляется к ним. Без HAS_PART граф не свяжет модель с деталью.\n\n"
    "Если в тексте сказано, что деталь снята с производства и вместо неё используется другая, "
    "обязательно извлеки связь REPLACED_BY от старой детали к новой.\n\n"
    "Пример ответа для фрагмента «В AR-210 установлены: компрессор — деталь P-1010, поставщик "
    "«КомпрессорМаш»; пусковое реле — деталь P-1042, поставщик «ХолодКомплект». Деталь P-1042 "
    "заменена на P-1042B»:\n"
    '{"entities":[{"type":"Model","name":"AR-210"},'
    '{"type":"ProductLine","name":"Арктика"},'
    '{"type":"Component","name":"компрессор"},'
    '{"type":"Component","name":"пусковое реле"},'
    '{"type":"Part","name":"P-1010"},'
    '{"type":"Part","name":"P-1042"},'
    '{"type":"Part","name":"P-1042B"},'
    '{"type":"Supplier","name":"КомпрессорМаш"},'
    '{"type":"Supplier","name":"ХолодКомплект"}],'
    '"relations":['
    '{"subject_type":"Model","subject":"AR-210","type":"BELONGS_TO",'
    '"object_type":"ProductLine","object":"Арктика"},'
    '{"subject_type":"Model","subject":"AR-210","type":"HAS_PART",'
    '"object_type":"Part","object":"P-1010"},'
    '{"subject_type":"Part","subject":"P-1010","type":"IS_A",'
    '{"object_type":"Component","object":"компрессор"},'
    '{"subject_type":"Part","subject":"P-1010","type":"SUPPLIED_BY",'
    '"object_type":"Supplier","object":"КомпрессорМаш"},'
    '{"subject_type":"Model","subject":"AR-210","type":"HAS_PART",'
    '"object_type":"Part","object":"P-1042"},'
    '{"subject_type":"Part","subject":"P-1042","type":"IS_A",'
    '"object_type":"Component","object":"пусковое реле"},'
    '{"subject_type":"Part","subject":"P-1042","type":"SUPPLIED_BY",'
    '"object_type":"Supplier","object":"ХолодКомплект"},'
    '{"subject_type":"Part","subject":"P-1042","type":"REPLACED_BY",'
    '"object_type":"Part","object":"P-1042B"}]}\n\n'
)

_RETRY_HINT = (
    "Предыдущий ответ не удалось разобрать как JSON по схеме. "
    "Верни только JSON-объект с полями entities и relations, без пояснений и без markdown-обёртки."
)

# Направление REPLACED_BY задаём по цитатам чанка: про старую деталь сказано «…снята с
# производства» ПОСЛЕ её кода, а новая деталь стоит ПОСЛЕ слова «вместо» («вместо неё
# устанавливается деталь Y»). Это выправляет перевёрнутые пары, которые модель путает.
_OLD_PART_CUE = re.compile(r"\bсня[а-яё]*\s+с\s+производства", re.IGNORECASE)
_NEW_PART_CUE = re.compile(r"\bвместо", re.IGNORECASE)
_CUE_WINDOW = 90


def _role_in_text(code: str, text: str) -> tuple[bool, bool]:
    """Пары признаков по всем вхождениям кода: старая деталь (цитата после кода), новая (цитата до кода)."""
    old = new = False
    for match in re.finditer(rf"\b{re.escape(code)}\b", text):
        if _OLD_PART_CUE.search(text[match.end() : match.end() + _CUE_WINDOW]):
            old = True
        if _NEW_PART_CUE.search(text[max(0, match.start() - _CUE_WINDOW) : match.start()]):
            new = True
    return old, new


def _confirmed_replacement_order(subject: Entity, object_entity: Entity, text: str) -> tuple[Entity, Entity]:
    """Меняет концы связи местами, если «снята с производства» написано про объект, а не про субъект."""
    subject_old, subject_new = _role_in_text(subject.name, text)
    object_old, object_new = _role_in_text(object_entity.name, text)
    if object_old and subject_new and not (subject_old or object_new):
        return object_entity, subject
    return subject, object_entity


def _missing_replacement_part(old: Entity, text: str, candidates: list[str]) -> Entity | None:
    """Модель записала одну и ту же деталь в оба конца связи: возвращаем новую деталь по цитате «вместо»."""
    fresh = [code for code in candidates if code != old.name and _role_in_text(code, text)[1]]
    if len(fresh) == 1:
        return Entity("Part", fresh[0])
    return None


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через ``llm.chat(..., json_schema=EXTRACTION_SCHEMA)``.
    Всё, что не подтверждается текстом чанка и словарём, отбрасывается и
    считается в ``dropped``. При неразбираемом ответе делается одна повторная
    попытка с изменённым запросом, затем возвращается пустой результат.
    """
    vocab = vocabulary()
    messages: list[dict] = [
        {
            "role": "system",
            "content": _SYSTEM + "Словарь названий:\n" + json.dumps(vocab, ensure_ascii=False),
        },
        {"role": "user", "content": f"Текст чанка:\n{chunk.text}"},
    ]

    for _attempt in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=2048)
        data = _parse_response(response.content)
        if data is not None:
            return _build_result(chunk, data, vocab)

        messages = messages + [
            {"role": "assistant", "content": response.content or ""},
            {"role": "user", "content": _RETRY_HINT},
        ]

    return ExtractionResult(chunk.chunk_id, chunk.doc_id)


def _parse_response(content: str) -> dict | None:
    if not isinstance(content, str):
        return None
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("entities"), list):
        return None
    if not isinstance(data.get("relations"), list):
        return None
    return data


def _build_result(
    chunk: Chunk,
    data: dict,
    vocab: dict[str, list[str]],
) -> ExtractionResult:
    codes_in_chunk = set(find_codes(chunk.text))
    text_lower = chunk.text.lower()
    dropped = 0

    def confirm(entity_type: str, raw_name: str) -> Entity | None:
        """Канонизирует сущность и проверяет её по тексту чанка и словарю."""
        canonical = canonical_name(entity_type, raw_name, vocab)
        if canonical is None:
            return None
        if entity_type in CODE_TYPES:
            if canonical not in codes_in_chunk:
                return None
        elif canonical.lower() not in text_lower:
            return None
        return Entity(entity_type, canonical)

    entities: dict[str, Entity] = {}

    for raw in data.get("entities", []):
        if not isinstance(raw, dict):
            dropped += 1
            continue
        entity_type = raw.get("type")
        name = raw.get("name")
        if not isinstance(entity_type, str) or not isinstance(name, str):
            dropped += 1
            continue

        entity = confirm(entity_type, name)
        if entity is None:
            dropped += 1
            continue
        entities.setdefault(entity.node_id, entity)

    relations: list[Relation] = []
    seen_relations: set[tuple[str, str, str]] = set()

    for raw in data.get("relations", []):
        if not isinstance(raw, dict):
            dropped += 1
            continue

        subject_type = raw.get("subject_type")
        subject_name = raw.get("subject")
        relation_type = raw.get("type")
        object_type = raw.get("object_type")
        object_name = raw.get("object")

        if not all(
            isinstance(value, str)
            for value in (subject_type, subject_name, relation_type, object_type, object_name)
        ):
            dropped += 1
            continue

        subject_entity = confirm(subject_type, subject_name)
        object_entity = confirm(object_type, object_name)
        if subject_entity is None or object_entity is None:
            dropped += 1
            continue

        # Направление REPLACED_BY проверяем по тексту: субъект — старая (снятая) деталь.
        if relation_type == "REPLACED_BY":
            if subject_entity == object_entity:
                # Модель потеряла новую деталь (один код в оба конца): восстанавливаем по цитате «вместо».
                candidates = [code for code in codes_in_chunk if code_type(code) == "Part"]
                replacement = _missing_replacement_part(subject_entity, chunk.text, candidates)
                if replacement is None:
                    dropped += 1
                    continue
                object_entity = replacement
            subject_entity, object_entity = _confirmed_replacement_order(
                subject_entity, object_entity, chunk.text
            )

        relation = Relation(subject_entity, relation_type, object_entity)
        if not relation.matches_schema():
            dropped += 1
            continue

        key = (relation.subject.node_id, relation.type, relation.object.node_id)
        if key in seen_relations:
            continue
        seen_relations.add(key)
        relations.append(relation)

        entities.setdefault(subject_entity.node_id, subject_entity)
        entities.setdefault(object_entity.node_id, object_entity)

    return ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=list(entities.values()),
        relations=relations,
        dropped=dropped,
    )