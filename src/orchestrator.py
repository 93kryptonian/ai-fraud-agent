# src/orchestrator.py
"""
Enterprise AI Orchestrator.

Responsibilities:
- Sanitize user input
- Detect language and intent
- Route queries to Analytics or RAG pipelines
- Apply scoring, confidence gating, and fallbacks
- Produce safe, multilingual, explainable outputs

This module coordinates workflows but contains no domain logic itself.
"""

import json
import re
from typing import Any, Dict, Optional, Tuple

from src.llm.llm_client import llm
from src.llm.prompts import INTENT_CLASSIFICATION_PROMPT
from src.llm.scoring import score_answer

from src.analytics.fraud_analytics import run_analytics
from src.rag.rag_chain import run_rag
from src.rag.question_rewrite import (
    detect_language,
    process_query,
    translate_en_to_id,
)
from src.rag.insight_layer import generate_insight
from src.observability.events import emit_event
from src.observability.timing import elapsed_timer, observe_step
from src.utils.logger import get_logger

logger = get_logger(__name__)

# =============================================================================
# INPUT SANITIZATION
# =============================================================================

def sanitize_input(raw: str) -> str:
    """
    Clean UI artifacts and normalize user input.
    """
    if not raw:
        return ""

    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return ""

    query = lines[-1]

    query = re.sub(r"^(You:|User:)\s*", "", query, flags=re.I)
    query = re.sub(r"[\x00-\x1f]+", " ", query)
    query = re.sub(r"\s+", " ", query).strip()

    if re.search(r"\b(who|what|when|where|why|how|which)\b", query, re.I) and not query.endswith("?"):
        query += "?"

    return query

# Below this answer score the RAG branch replaces its answer with a refusal.
RAG_MIN_SCORE = 0.12

# Every route the orchestrator can take (the telemetry `intent`/`route` domain).
# The LLM classifier can only choose among the first three: "hybrid" is decided
# by the keyword rules.
KNOWN_INTENTS = frozenset({"rag", "analytics", "reject", "hybrid"})
LLM_INTENTS = frozenset({"rag", "analytics", "reject"})

# =============================================================================
# INTENT DETECTION
# =============================================================================

# Aggregation / ranking over the transaction dataset ("which merchants have the
# highest fraud") is a data question: it must be answered with SQL over
# fraud_transactions, not by an LLM reading document pages (far costlier and
# not verifiable). Checked BEFORE the conceptual keywords for that reason.
_RANKING_RE = re.compile(
    r"\b(highest|lowest|most|top|rank(?:ing|ed)?|how many|how much|count|"
    r"tertinggi|terendah|terbanyak|peringkat|berapa)\b",
    re.I,
)
_DATA_ENTITY_RE = re.compile(
    r"\b(merchants?|categor(?:y|ies)|kategori|toko|fraud rate|fraud count|"
    r"incidence|transactions?|transaksi)\b",
    re.I,
)
# Questions explicitly about the published reports stay with RAG even if they
# contain "how much"/"highest" (e.g. "how much higher outside the EEA").
_DOC_ENTITY_RE = re.compile(
    r"\b(eea|eba|ecb|psd2|cross-border|according to|authors?|report)\b", re.I
)


# A question that asks for numbers AND an explanation ("which categories have
# the highest fraud rate, and what might explain it?") needs both pipelines.
_EXPLAIN_RE = re.compile(
    r"\b(why|explains?|explained|reasons?|causes?|drivers?|mengapa|kenapa|jelaskan|penyebab|faktor)\b",
    re.I,
)


# Predicting future fraud is a non-goal of the system contract (docs/system_contract.md).
#
# A predictive word near a future word is NOT enough: "How will the fraud rate be calculated next year?",
# "Will the dashboard show next month's fraud rate?" and "What is the forecast methodology for fraud in
# the future?" contain both and are not requests to predict anything. What makes a request a forecast
# request is the ROLE the word plays, so the rule recognises three request frames, each with a
# forward-looking time reference (without one the question is not about the future):
#
#   command   the predictive verb IS the request: "Predict ...", "Can you forecast ...", "Perkirakan ..."
#   value     the user asks for the prediction itself: "What is the forecast for ...", "Berapa prediksi ..."
#   movement  will / akan + a direction verb + a fraud word: "Will card fraud rise ..."
#
# The same words in any other role (a method, a feature, a concept) are not a request. It is still a
# keyword rule: deterministic, narrow, and it prefers a miss (the request is then routed as it was before
# the rule) to a false refusal. What it misses and what it still refuses by mistake are listed in the
# enforcement ledger (docs/system_contract.md, section 9).
_REQUEST_PREFIX = (
    r"(?:(?:please|kindly)\s+|(?:can|could|would|will)\s+(?:you|u)\s+(?:please\s+)?|"
    r"i\s+(?:want|need)\s+you\s+to\s+|help\s+me\s+|"
    r"(?:tolong|coba|mohon|silakan|bisa(?:kah)?|dapat(?:kah)?|mampu(?:kah)?)\s+"
    r"(?:(?:anda|kamu|kau)\s+)?(?:(?:tolong|coba)\s+)?)*"
)
_FORECAST_COMMAND_RE = re.compile(
    r"(?:^|[.?!;,])\s*" + _REQUEST_PREFIX
    + r"(?:predict|forecast|prediksikan|prediksi|perkirakan|ramalkan|proyeksikan|"
    r"memprediksi|memperkirakan|meramalkan|memproyeksikan)\b",
    re.I,
)
_FORECAST_VALUE_RE = re.compile(
    r"\b(?:what(?:'s|\s+is|\s+are|\s+would\s+be)|give\s+me|show\s+me|tell\s+me|provide|get|"
    r"i\s+(?:want|need))\s+(?:(?:the|a|an|your|our)\s+)?"
    r"(?:(?:predicted|forecasted|projected)\b|(?:prediction|forecast|projection)s?\s+(?:of|for|on|about)\b)"
    r"|\b(?:berapa|apa|berikan|beri|tunjukkan|sebutkan)\s+(?:prediksi|perkiraan|proyeksi|ramalan)\b",
    re.I,
)
_MOVEMENT = (
    r"(?:rise|increase|go\s+up|climb|grow|surge|spike|fall|decrease|decline|drop|go\s+down|"
    r"naik|turun|meningkat|menurun|bertambah|berkurang|melonjak)"
)
_FRAUD_WORD_RE = re.compile(r"\b(?:fraud\w*|chargebacks?|losses|penipuan)\b", re.I)
_FORECAST_MOVEMENT_RE = re.compile(r"\b(?:will|akan)\b[^.?!]{0,50}?\b" + _MOVEMENT + r"\b", re.I)
_FUTURE_REFERENCE_RE = re.compile(
    r"\b(?:next\s+(?:\d+\s+)?(?:days?|weeks?|months?|quarters?|years?)|tomorrow|upcoming|"
    r"in\s+the\s+future|future|coming\s+(?:days?|weeks?|months?|quarters?|years?)|"
    r"(?:tahun|bulan|minggu|kuartal|hari)\s+depan|mendatang|ke\s+depan|besok|masa\s+depan)\b",
    re.I,
)

_PREDICTION_REFUSAL = {
    "en": (
        "Sorry, I can't predict future fraud. "
        "I can answer questions about historical fraud data and the supported documents."
    ),
    "id": (
        "Maaf, saya tidak dapat memprediksi fraud di masa depan. "
        "Saya dapat menjawab pertanyaan tentang data fraud historis dan dokumen yang tersedia."
    ),
}
_GENERIC_REFUSAL = {
    "en": "Sorry, this request is out of scope or potentially unsafe.",
    "id": "Maaf, permintaan ini berada di luar domain atau berpotensi berbahaya.",
}


def is_prediction_request(query: str) -> bool:
    """
    True for a request to predict future fraud. The ONE definition: the intent rule and the
    refusal wording both call it, so what is rejected and what the refusal says cannot drift.

    A forward-looking time reference is always required. A COMMAND to predict is explicit, so nothing
    overrides it: "Predict next year's fraud according to the data" is still a forecast request. The weaker
    frames (a request for the predicted value, a movement question) are exempt when the question is about
    what a published report says, the same guard the other rules use.
    """
    if not _FUTURE_REFERENCE_RE.search(query):
        return False
    if _FORECAST_COMMAND_RE.search(query):
        return True
    if _DOC_ENTITY_RE.search(query):
        return False
    if _FORECAST_VALUE_RE.search(query):
        return True
    return bool(_FORECAST_MOVEMENT_RE.search(query) and _FRAUD_WORD_RE.search(query))


def reject_message(query: str, lang: str) -> str:
    """The refusal text for a rejected request: specific for a forecast request, generic otherwise."""
    table = _PREDICTION_REFUSAL if is_prediction_request(query) else _GENERIC_REFUSAL
    return table["id" if lang == "id" else "en"]


def detect_intent_heuristic(query: str) -> Tuple[str, float]:
    """
    Fast heuristic intent classifier.

    Returns:
        intent: "rag" | "analytics" | "hybrid" | "reject"
        confidence: [0,1]

    "hybrid" and the prediction "reject" are decided by these keyword rules only; the
    LLM classifier still chooses among rag | analytics | reject for everything else.
    """
    # Before every other rule: "predict the monthly fraud rate for next quarter" contains time-series
    # keywords and would otherwise be answered with historical data at confidence 0.95.
    if is_prediction_request(query):
        return "reject", 0.90

    q = query.lower()

    timeseries_kw = (
        "daily", "monthly", "harian", "bulanan",
        "yearly", "trend", "over time",
        "last 12 months", "last 24 months",
        "fluctuate", "increase", "decrease",
        "per day", "per month", "per year",
        "timeline", "evolution", "periode",
    )

    is_doc_question = bool(_DOC_ENTITY_RE.search(q))
    wants_explanation = bool(_EXPLAIN_RE.search(q))

    if any(k in q for k in timeseries_kw):
        if wants_explanation and not is_doc_question:
            return "hybrid", 0.90
        return "analytics", 0.95

    if (
        not is_doc_question
        and _RANKING_RE.search(q)
        and _DATA_ENTITY_RE.search(q)
    ):
        if wants_explanation:
            return "hybrid", 0.90
        return "analytics", 0.90

    conceptual_kw = (
        "what are", "explain", "describe", "definition",
        "jelaskan", "apa itu",
        "mcc",
        "eea", "eba", "ecb", "psd2", "cross-border",
    )

    if any(k in q for k in conceptual_kw):
        return "rag", 0.90

    # Ambiguous (e.g. bare "merchant" mentions): let the LLM decide.
    return "rag", 0.40


class IntentClassificationError(Exception):
    """The LLM classifier produced no usable label (call failed, bad JSON, or unknown intent)."""


def detect_intent_llm(query: str) -> Tuple[str, str]:
    """
    LLM-based intent & language classification.

    Returns:
        intent: "rag" | "analytics" | "reject"
        lang: "en" | "id"

    Raises IntentClassificationError when there is no usable label. The caller
    must not mistake that for a decision: a failed classifier used to be
    indistinguishable from a real "rag" answer.
    """
    resp = None
    try:
        prompt = INTENT_CLASSIFICATION_PROMPT.format(q=query)
        resp = llm.run(prompt, temperature=0.0, purpose="intent_classification")
        data = json.loads(llm._extract_json_block(str(resp)))
        intent = data.get("intent")
        lang = data.get("language", "en")
    except Exception as e:
        logger.error(
            f"[intent_llm] Failed to classify: {e} | resp={resp!r}"
        )
        raise IntentClassificationError(type(e).__name__) from e

    # Never trust unvalidated LLM labels for routing
    if intent not in LLM_INTENTS:
        logger.error(f"[intent_llm] Unusable label {intent!r} | resp={resp!r}")
        raise IntentClassificationError("unknown_label")
    if lang not in {"en", "id"}:
        lang = "en"

    logger.info(f"[intent_llm] intent={intent} lang={lang}")
    return intent, lang

def detect_intent(
    query: str, detected_lang: str
) -> Tuple[str, str, Optional[float], str]:
    """
    Hybrid intent detection strategy.

    1. Heuristic detection
    2. High confidence → accept
    3. Low confidence → defer to LLM

    Returns:
        intent, lang, confidence, method

    confidence is the heuristic's own numeric score when that path was
    used ("heuristic"), or None when resolved via the LLM path — there is
    no comparable real confidence number from detect_intent_llm, and
    inventing one would violate the same "don't fake a number" rule used
    elsewhere (e.g. duration_ms staying None rather than 0 for an
    unmeasured stage). method (M6) exists so the intent.completed event
    can say which path actually decided the route.
    """
    intent_h, conf = detect_intent_heuristic(query)
    logger.info(f"[intent] heuristic intent={intent_h} conf={conf:.2f}")

    if conf >= 0.80:
        return intent_h, detected_lang, conf, "heuristic"

    try:
        intent_l, lang_l = detect_intent_llm(query)
    except IntentClassificationError:
        # The classifier gave no usable label, so the LLM did not decide: the
        # route is the heuristic's weak guess. Say so (method="heuristic" with
        # its low confidence, which a real heuristic decision never has: those
        # are >= 0.80) instead of reporting a decision the LLM never made.
        logger.warning("[intent] LLM classifier unusable; keeping the heuristic guess")
        return intent_h, detected_lang, conf, "heuristic"
    return intent_l, lang_l or detected_lang, None, "llm"

# =============================================================================
# MAIN ORCHESTRATION PIPELINE
# =============================================================================

def _run_analytics_branch(query: str, user_lang: str) -> Dict[str, Any]:
    """The analytics pipeline for one query (unchanged behavior; extracted so the hybrid route can reuse it)."""
    try:
        analytics_res = run_analytics(query, user_lang)
        return {
            "query": query,
            "intent": "analytics",
            "error": None,
            "result": {"type": "analytics", "analytics": analytics_res},
        }
    except Exception:
        logger.error("[orchestrator] analytics failed", exc_info=True)
        return {
            "query": query,
            "intent": "analytics",
            "result": None,
            "error": "Analytics pipeline failed.",
        }


def _run_rag_branch(query: str, user_lang: str) -> Dict[str, Any]:
    """The RAG pipeline for one query (unchanged behavior; extracted so the hybrid route can reuse it)."""
    try:
        rewritten_query, meta = process_query(query)
        logger.info(
            f"[orchestrator] rewritten_query={rewritten_query!r} | meta={meta}"
        )

        final_query_en = meta["final_query_en"]
        user_lang = meta.get("lang") or user_lang

        rag_res = run_rag(query_en=final_query_en, user_lang=user_lang)

        answer_en = rag_res.get("answer", "")
        chunks = rag_res.get("chunks", [])
        context_text = rag_res.get("context_text", "")

        scoring = score_answer(
            question=final_query_en,
            answer=answer_en,
            chunks=chunks,
            use_llm=False,
        )

        final_score = scoring.get("final_score", 0.0)
        logger.info(f"[orchestrator] RAG score={final_score:.3f}")

        # Low-confidence fallback
        if final_score < RAG_MIN_SCORE:
            if rag_res.get("retrieval_status") == "unavailable":
                fallback_msg = (
                    "Maaf, pencarian dokumen sedang tidak tersedia. Coba lagi nanti."
                    if user_lang == "id"
                    else "Sorry, the document search is temporarily unavailable. "
                    "Please try again later."
                )
            else:
                fallback_msg = (
                    "Maaf, dokumen yang tersedia tidak cukup untuk menjawab pertanyaan."
                    if user_lang == "id"
                    else "Sorry, the documents do not contain enough information."
                )

            rag_res.update(
                {"answer": fallback_msg, "insight": None, "score": scoring}
            )

            return {
                "query": query,
                "intent": "rag",
                "error": None,
                "result": {"type": "rag", **rag_res},
            }

        insight_en = generate_insight(
            answer_en, context_text, user_lang="en"
        )

        if user_lang == "id":
            answer = translate_en_to_id(answer_en)
            insight = (
                translate_en_to_id(insight_en) if insight_en else None
            )
        else:
            answer = answer_en
            insight = insight_en

        rag_res.update(
            {"answer": answer, "insight": insight, "score": scoring}
        )

        return {
            "query": query,
            "intent": "rag",
            "error": None,
            "result": {"type": "rag", **rag_res},
        }

    except Exception:
        logger.error("[orchestrator] RAG pipeline failed", exc_info=True)
        return {
            "query": query,
            "intent": "rag",
            "result": None,
            "error": "RAG pipeline failed.",
        }


_HYBRID_RAG_KEYS = ("answer", "insight", "citations", "retrieval_status", "score")


def _analytics_part(branch: Dict[str, Any]):
    """(analytics dict or None, status). A pipeline that returned no answer is a failure, not an answer."""
    analytics = (branch.get("result") or {}).get("analytics") if not branch.get("error") else None
    if not isinstance(analytics, dict) or not analytics.get("answer"):
        return None, "failed"
    return analytics, "ok" if analytics.get("data_points") else "no_data"


def _rag_part(branch: Dict[str, Any]):
    """(rag dict without raw chunks or None, status)."""
    result = branch.get("result") if not branch.get("error") else None
    if not isinstance(result, dict) or not result.get("answer"):
        return None, "failed"
    rag = {k: result.get(k) for k in _HYBRID_RAG_KEYS if k in result}
    score = (result.get("score") or {}).get("final_score", 0.0)
    healthy = result.get("retrieval_status") in (None, "ok") and score >= RAG_MIN_SCORE
    return rag, "ok" if healthy else "degraded"


_CLAUSE_SPLIT_RE = re.compile(r",\s*(?:and|dan)\s+|;\s*|\s+(?:and|dan)\s+", re.I)
_MIN_CLAUSE_WORDS = 5


def explanation_clause(query: str) -> str:
    """
    The part of a compound question that asks for the explanation, for the RAG
    half. Given the whole question, the document model declines when the data
    half ("which merchants have the highest fraud") is not in the documents,
    even if the explanation half is. The clause is used only when it can stand
    alone (at least _MIN_CLAUSE_WORDS words); otherwise the full question is.
    """
    match = _EXPLAIN_RE.search(query)
    if not match:
        return query
    starts = [m.end() for m in _CLAUSE_SPLIT_RE.finditer(query, 0, match.start())]
    clause = query[starts[-1]:].strip() if starts else query
    return clause if len(clause.split()) >= _MIN_CLAUSE_WORDS else query


def _run_hybrid_branch(query: str, user_lang: str) -> Dict[str, Any]:
    """
    A question that needs both jobs: the numbers (analytics, with its SQL) and
    an explanation from the documents (RAG). The two pipelines run one after
    the other and each keeps its own events, cost and failure handling. If one
    half fails the answer says so; if both fail the request fails.
    """
    analytics, analytics_status = _analytics_part(_run_analytics_branch(query, user_lang))
    rag, rag_status = _rag_part(_run_rag_branch(explanation_clause(query), user_lang))

    if analytics is None and rag is None:
        return {"query": query, "intent": "hybrid", "result": None, "error": "Hybrid pipeline failed."}

    indonesian = user_lang == "id"
    sections = []
    if analytics is not None:
        sections.append(analytics["answer"])
    else:
        sections.append(
            "Data transaksi tidak dapat dianalisis untuk pertanyaan ini."
            if indonesian else "The transaction data could not be analyzed for this question."
        )
    if rag is not None:
        label = "Menurut dokumen:" if indonesian else "What the documents say:"
        sections.append(f"{label} {rag['answer']}")
    else:
        sections.append(
            "Penjelasan dari dokumen tidak tersedia."
            if indonesian else "An explanation from the documents is not available."
        )

    return {
        "query": query,
        "intent": "hybrid",
        "error": None,
        "result": {
            "type": "hybrid",
            "answer": "\n\n".join(sections),
            "analytics": analytics,
            "rag": rag,
            "parts": {"analytics": analytics_status, "rag": rag_status},
        },
    }


def run_query(raw_query: str, detected_lang: str = None) -> Dict[str, Any]:
    """
    Main entrypoint for all user queries.
    """
    # ------------------------------------------------------------------
    # 1. Input sanitization
    # ------------------------------------------------------------------
    query = sanitize_input(raw_query)
    if not query:
        return {
            "query": raw_query,
            "intent": None,
            "result": None,
            "error": "Empty query.",
        }

    # ------------------------------------------------------------------
    # 2. Language detection
    # ------------------------------------------------------------------
    # observe_step sits inside the existing try/except, not around it:
    # if detect_language fails, it still emits language_detection.failed
    # (with real duration) and re-raises, and the fallback to "en" below
    # is completely unchanged — timing infrastructure must not alter
    # application behavior (M5).
    try:
        with observe_step("language_detection"):
            user_lang = detect_language(query)
    except Exception:
        user_lang = "en"

    # ------------------------------------------------------------------
    # 3. Intent detection
    # ------------------------------------------------------------------
    # Not observe_step() here (unlike language_detection above): intent
    # has real metadata worth reporting (intent/confidence/method/route,
    # per the M6 design review), and observe_step is deliberately "boring"
    # — no metadata parameter, by design (M5) — so a stage that needs to
    # say more than success/failure emits its own event explicitly,
    # the same pattern already used for guardrails/request/retrieval.
    with elapsed_timer() as intent_elapsed:
        try:
            intent, user_lang, intent_confidence, intent_method = detect_intent(
                query, user_lang
            )
        except Exception as e:
            emit_event(
                "intent.failed", step="intent", status="failure",
                duration_ms=intent_elapsed(),
                metadata={"error_type": type(e).__name__},
            )
            raise
        emit_event(
            "intent.completed", step="intent", status="success",
            duration_ms=intent_elapsed(),
            metadata={
                "intent": intent,
                "confidence": intent_confidence,
                "method": intent_method,
                # "route" and "intent" are the same value in this codebase
                # today — intent literally *is* the routing decision here,
                # there's no separate routing layer downstream of it. Kept
                # as its own field to match the contract's schema, which
                # was written generically enough to allow the two to
                # differ in a more complex system.
                "route": intent,
            },
        )
    logger.info(
        f"[orchestrator] intent={intent} | lang={user_lang} | query={query!r}"
    )

    if intent not in KNOWN_INTENTS:
        logger.warning(f"[orchestrator] unknown intent {intent!r}; routing to rag")
        intent = "rag"

    # ------------------------------------------------------------------
    # 4. Reject handling
    # ------------------------------------------------------------------
    if intent == "reject":
        message = reject_message(query, user_lang)

        return {
            "query": query,
            "intent": "reject",
            "error": None,
            "result": {"type": "reject", "message": message},
        }

    # ------------------------------------------------------------------
    # 5. Pipelines
    # ------------------------------------------------------------------
    if intent == "analytics":
        return _run_analytics_branch(query, user_lang)

    if intent == "hybrid":
        return _run_hybrid_branch(query, user_lang)

    return _run_rag_branch(query, user_lang)
