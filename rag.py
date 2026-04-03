"""
rag.py – Core RAG pipeline.

Steps:
  1. analyse_query   → extract structured filters + clean semantic query
  2. retrieve        → vector similarity (or keyword fallback) with metadata filter
  3. generate_answer → LLM synthesises final answer from retrieved context
"""

import json
import logging
import os
import re
from typing import Any

import anthropic

from db import similarity_search, keyword_search
from embeddings import embed_text, build_company_text

logger = logging.getLogger(__name__)

_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
TOP_K = int(os.getenv("TOP_K", "15"))

# ---------------------------------------------------------------------------
# Step 1: Query analysis
# ---------------------------------------------------------------------------

_ANALYSIS_SYSTEM = """You are a query-analysis assistant for a database of German manufacturing companies.

IMPORTANT: Location data in the database is stored as CITY names, not region/state names.
When a user mentions a German state or region, expand it to its major cities for the semantic_query,
and do NOT put the region name in the location filter (it won't match).

German state → major cities mapping:
  Hessen/Hesse        → Frankfurt, Wiesbaden, Kassel, Darmstadt, Hanau, Offenbach
  Bayern/Bavaria      → Munich, Nuremberg, Augsburg, Regensburg, Würzburg
  Baden-Württemberg   → Stuttgart, Karlsruhe, Freiburg, Heidelberg, Mannheim, Ulm
  NRW                 → Düsseldorf, Cologne, Dortmund, Essen, Duisburg
  Niedersachsen       → Hanover, Braunschweig, Osnabrück, Wolfsburg
  Sachsen             → Dresden, Leipzig, Chemnitz
  Brandenburg/Berlin  → Berlin, Potsdam
  Hamburg             → Hamburg
  Bremen              → Bremen

IMPORTANT: The database contains German company descriptions. Expand product/technical terms
into related German words, industry categories, and synonyms in your semantic_query and keywords.

Product term expansions (always include these in keywords):
  control valves      → valve, armaturen, SAMSON, flow control, process control, fluid, instrumentation
  pumps               → pump, Pumpe, fluid, flow
  sensors             → sensor, Sensor, measurement, instrumentation, automation
  bearings            → bearing, Lager, mechanical
  conveyor            → conveyor, Förder, logistics, material handling
  compressors         → compressor, Kompressor, pneumatic
  filters             → filter, filtration, Filtration
  gears/gearbox       → gear, Getriebe, transmission
  hydraulics          → hydraulic, Hydraulik, fluid power
  electronics/PCB     → electronics, Elektronik, electrical

Given a natural-language question, extract:
  - "filters": a dict with any of these keys (only include if clearly stated):
        industry  (string, partial name e.g. "medical")
        location  (string, use a CITY name only, e.g. "Frankfurt" not "Hessen")
        size      (string, partial e.g. "1,001-5,000")
        type      (string, e.g. "Privately Held")
        annual_revenue (string, e.g. "200M-500M")
  - "semantic_query": a rich phrase including product synonyms, German terms, and city names.
  - "keywords": list of 4-8 keywords including German synonyms and city names.
  - "is_aggregation": true if the question asks for counts/lists.

If the user mentions a German state/region, do NOT set a location filter.
Instead put the major cities in the semantic_query and keywords.

Return ONLY valid JSON, no extra text."""

_ANALYSIS_USER = "Question: {question}"


def analyse_query(question: str) -> dict[str, Any]:
    """
    Call Claude to extract structured retrieval parameters from a free-text question.
    Returns a dict with keys: filters, semantic_query, keywords, is_aggregation.
    """
    message = _client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=256,
        system=_ANALYSIS_SYSTEM,
        messages=[{"role": "user", "content": _ANALYSIS_USER.format(question=question)}],
    )
    raw = message.content[0].text.strip()
    raw = re.sub(r"^```[a-z]*\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Query analysis returned non-JSON: %s", raw)
        parsed = {}

    return {
        "filters": parsed.get("filters", {}),
        "semantic_query": parsed.get("semantic_query", question),
        "keywords": parsed.get("keywords", question.split()[:5]),
        "is_aggregation": parsed.get("is_aggregation", False),
    }


# ---------------------------------------------------------------------------
# Step 2: Retrieve
# ---------------------------------------------------------------------------

def retrieve(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Retrieve relevant companies using vector search (or keyword fallback).
    If vector search returns nothing, automatically falls back to keyword search.
    """
    embedding = embed_text(analysis["semantic_query"])
    filters = analysis.get("filters") or {}

    if embedding is not None:
        results = similarity_search(
            query_embedding=embedding,
            top_k=TOP_K,
            filters=filters,
        )
        logger.info("Vector search returned %d results", len(results))

        # If vector search found nothing with filters, retry without location filter
        if not results and filters.get("location"):
            looser_filters = {k: v for k, v in filters.items() if k != "location"}
            results = similarity_search(
                query_embedding=embedding,
                top_k=TOP_K,
                filters=looser_filters,
            )
            logger.info("Retried without location filter: %d results", len(results))

        # If still nothing, fall back to keyword search
        if not results:
            results = keyword_search(
                keywords=analysis["keywords"],
                top_k=TOP_K,
                filters=None,
            )
            logger.info("Keyword fallback returned %d results", len(results))
    else:
        results = keyword_search(
            keywords=analysis["keywords"],
            top_k=TOP_K,
            filters=filters,
        )
        logger.info("Keyword search returned %d results", len(results))

    return results


# ---------------------------------------------------------------------------
# Step 3: Generate answer
# ---------------------------------------------------------------------------

_ANSWER_SYSTEM = """You are a helpful business intelligence assistant.
You have been given a selection of German manufacturing company records
retrieved from a database. Use ONLY the provided records to answer the user's
question. Be concise and factual. If the records don't contain enough
information to answer fully, say so clearly.

Format lists as bullet points. When mentioning a company, include its
industry and location in parentheses if relevant."""

_ANSWER_USER = """Question: {question}

Retrieved companies ({count} records):
{context}

Please answer the question based on these records."""


def _format_context(companies: list[dict]) -> str:
    lines = []
    for i, c in enumerate(companies, 1):
        lines.append(
            f"{i}. **{c['name']}** | {c['industry']} | {c['location']}, {c['country']} "
            f"| {c['size']} | {c['type']} | Revenue: {c['annual_revenue']}\n"
            f"   {(c.get('description') or '')[:300].strip()}"
        )
    return "\n\n".join(lines)


def generate_answer(question: str, companies: list[dict]) -> str:
    """
    Synthesise a final answer from the retrieved company records.
    """
    if not companies:
        return (
            "I couldn't find any matching companies in the database for your question. "
            "Try rephrasing or broadening the query."
        )

    context = _format_context(companies)
    message = _client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        system=_ANSWER_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": _ANSWER_USER.format(
                    question=question,
                    count=len(companies),
                    context=context,
                ),
            }
        ],
    )
    return message.content[0].text.strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ask(question: str) -> tuple[str, list[dict]]:
    """
    Full RAG pipeline: question → (answer, retrieved_companies).
    """
    analysis = analyse_query(question)
    logger.debug("Query analysis: %s", analysis)

    companies = retrieve(analysis)
    answer = generate_answer(question, companies)
    return answer, companies
