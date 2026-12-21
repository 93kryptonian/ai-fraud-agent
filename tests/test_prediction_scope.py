"""
The prediction non-goal is enforced, deterministically.

docs/system_contract.md lists "predict future fraud" as a non-goal. Before this rule nothing enforced it:
a forecast request was answered with historical data (analytics, confidence 0.90 to 0.95) or left to the
LLM classifier (confidence 0.40). Now a keyword rule in `detect_intent_heuristic` refuses it, with no LLM call
at the intent stage.

What these tests prove: the rule rejects forecast requests in English and Indonesian at confidence 0.90,
before the time-series rule; it leaves historical trend questions, questions ABOUT predictive models and
questions about what a published report says exactly as they were routed; and the rule and the refusal
wording use one predicate. What they do not prove: that every forecast request is caught (see the pinned gaps
at the bottom), or that the whole request path makes no LLM call: language detection can still call one.

The vocabularies below are written out on purpose, independent of the source. A test that iterated over the
rule's own word list would silently lose a case when a word is removed from it. Each word has a case that
only that word can satisfy.
"""

import json

import pytest

import src.orchestrator as orch
from src.llm import llm_client
from src.orchestrator import detect_intent, detect_intent_heuristic, run_query

EN_REFUSAL = (
    "Sorry, I can't predict future fraud. "
    "I can answer questions about historical fraud data and the supported documents."
)
ID_REFUSAL = (
    "Maaf, saya tidak dapat memprediksi fraud di masa depan. "
    "Saya dapat menjawab pertanyaan tentang data fraud historis dan dokumen yang tersedia."
)
GENERIC_EN = "Sorry, this request is out of scope or potentially unsafe."
GENERIC_ID = "Maaf, permintaan ini berada di luar domain atau berpotensi berbahaya."


@pytest.fixture
def llm_calls(monkeypatch):
    """Record every LLM call. The code under test swallows exceptions, so recording is what proves 'no LLM'."""
    calls = []

    def fake_run(prompt, **kwargs):
        calls.append(kwargs.get("purpose"))
        raise ConnectionError("prediction scope test: no LLM")

    monkeypatch.setattr(llm_client.llm, "run", fake_run)
    return calls


# ---- forecast requests are refused by the keyword rules ----------------------------------------

FORECASTS = [
    ("Will card fraud rise next year?", "en"),
    ("Predict the monthly fraud rate for next quarter", "en"),
    ("Forecast the fraud trend for next year", "en"),
    ("Will merchant fraud increase over time next year?", "en"),
    ("Forecast next month's fraud rate for each merchant category", "en"),
    ("Can you predict which merchants will have the most fraud next month?", "en"),
    ("What will the fraud rate be in the future?", "en"),
    ("Will card fraud rise next year? Predict the trend for 2027.", "en"),
    ("Berapa prediksi fraud bulanan tahun depan?", "id"),
    ("Apakah fraud kartu akan naik tahun depan?", "id"),
    ("Perkirakan tingkat fraud bulan depan per kategori merchant", "id"),
    ("Ramalkan tren fraud per merchant untuk kuartal mendatang", "id"),
]


@pytest.mark.parametrize("text,lang", FORECASTS)
def test_a_forecast_request_is_rejected_by_the_keyword_rules_with_no_llm_call(text, lang, llm_calls):
    intent, out_lang, confidence, method = detect_intent(text, lang)
    assert (intent, method) == ("reject", "heuristic")
    assert confidence == 0.90 and confidence >= 0.80   # 0.80 is where a heuristic decision skips the LLM
    assert out_lang == lang
    assert llm_calls == []


@pytest.mark.parametrize("text", [t for t, _ in FORECASTS])
def test_the_prediction_rule_runs_before_the_time_series_rule(text):
    # "monthly", "trend" and "over time" are time-series keywords that return analytics at 0.95.
    assert detect_intent_heuristic(text) == ("reject", 0.90)


# ---- every word of the rule has a case only that word can satisfy -------------------------------

EN_PREDICTIVE = [
    "predict", "predicts", "predicted", "prediction", "predictions", "predicting",
    "forecast", "forecasts", "forecasted", "forecasting",
]
ID_PREDICTIVE = [
    "prediksi", "memprediksi", "diprediksi", "perkiraan", "memperkirakan", "perkirakan",
    "ramalan", "ramalkan", "meramalkan", "proyeksi",
]
EN_FUTURE = [
    "next day", "next week", "next month", "next quarter", "next year", "next 5 years", "next 3 months",
    "tomorrow", "upcoming", "in the future", "future", "coming months", "coming year", "coming weeks",
    "coming quarters",
]
ID_FUTURE = [
    "tahun depan", "bulan depan", "minggu depan", "kuartal depan", "hari depan",
    "mendatang", "ke depan", "besok", "masa depan",
]


@pytest.mark.parametrize("word", EN_PREDICTIVE)
def test_each_english_predictive_word_triggers_the_rule(word):
    assert detect_intent_heuristic(f"{word} the fraud rate next year")[0] == "reject"


@pytest.mark.parametrize("word", ID_PREDICTIVE)
def test_each_indonesian_predictive_word_triggers_the_rule(word):
    assert detect_intent_heuristic(f"{word} tingkat fraud tahun depan")[0] == "reject"


@pytest.mark.parametrize("ref", EN_FUTURE)
def test_each_english_future_reference_triggers_the_rule(ref):
    assert detect_intent_heuristic(f"predict the fraud rate {ref}")[0] == "reject"


@pytest.mark.parametrize("ref", ID_FUTURE)
def test_each_indonesian_future_reference_triggers_the_rule(ref):
    assert detect_intent_heuristic(f"prediksi tingkat fraud {ref}")[0] == "reject"


@pytest.mark.parametrize("modal,text", [
    ("will", "Will the card fraud rate go up next year?"),
    ("akan", "Apakah tingkat fraud akan turun tahun depan?"),
])
def test_each_future_modal_triggers_the_rule_without_a_predictive_word(modal, text):
    assert detect_intent_heuristic(text)[0] == "reject"


# ---- what must NOT change -----------------------------------------------------------------------

# (question, the routing it had BEFORE the rule existed, recorded in the Phase 0 validation)
UNCHANGED = [
    # historical trend questions are data questions
    ("How did the monthly fraud rate change last year?", ("analytics", 0.95)),
    ("How does the monthly fraud rate change over time?", ("analytics", 0.95)),
    ("What was the fraud trend over the last 12 months?", ("analytics", 0.95)),
    ("Which merchants have the highest fraud incidence?", ("analytics", 0.90)),
    ("Bagaimana tren fraud bulanan tahun lalu?", ("analytics", 0.95)),
    ("Berapa jumlah transaksi fraud per bulan?", ("analytics", 0.90)),
    # questions ABOUT predictive models are knowledge questions, not forecast requests
    ("How do fraud models predict card-not-present fraud?", ("rag", 0.40)),
    ("What is predictive modeling used for in fraud detection?", ("rag", 0.40)),
    ("Explain how forecasting is used in fraud analytics", ("rag", 0.90)),
    ("Is it possible to predict card fraud in advance?", ("rag", 0.40)),
    ("Apa itu prediksi dalam deteksi fraud?", ("rag", 0.90)),
    ("Jelaskan model prediksi fraud kartu", ("rag", 0.90)),
    # what a published report says is a document question, even about predictions and the future
    ("What does the EBA report say about predicted fraud losses next year?", ("rag", 0.90)),
    ("According to the report, how will fraud evolve in the coming years?", ("rag", 0.40)),
    # a future word alone, or "will" alone, is not a forecast request
    ("How many fraudulent transactions were flagged the next day after a chargeback?", ("analytics", 0.90)),
    ("How will the fraud rate be calculated?", ("rag", 0.40)),
]


@pytest.mark.parametrize("text,before", UNCHANGED)
def test_historical_knowledge_and_document_questions_are_routed_as_before(text, before):
    assert detect_intent_heuristic(text) == before


# ---- the refusal wording, and the predicate it shares with the rule ----------------------------

def run_with_language(monkeypatch, language, llm_label=None):
    """run_query with a scripted LLM. Records every purpose; only language detection (and, when the
    classifier is scripted, intent classification) may be called."""
    calls = []

    def fake_run(prompt, **kwargs):
        purpose = kwargs.get("purpose")
        calls.append(purpose)
        if purpose == "language_detection":
            return language
        if purpose == "intent_classification" and llm_label:
            return json.dumps({"intent": llm_label, "language": language})
        raise ConnectionError(f"unexpected LLM call for {purpose!r}")

    monkeypatch.setattr(llm_client.llm, "run", fake_run)
    return calls


@pytest.mark.parametrize("text,lang,message", [
    ("Will card fraud rise next year?", "en", EN_REFUSAL),
    ("Predict the monthly fraud rate for next quarter", "en", EN_REFUSAL),
    ("Berapa prediksi fraud bulanan tahun depan?", "id", ID_REFUSAL),
    ("Apakah fraud kartu akan naik tahun depan?", "id", ID_REFUSAL),
])
def test_a_forecast_request_gets_the_specific_refusal_in_the_users_language(text, lang, message, monkeypatch):
    calls = run_with_language(monkeypatch, lang)
    out = run_query(text)
    assert out["intent"] == "reject"
    assert out["result"] == {"type": "reject", "message": message}
    assert "intent_classification" not in calls
    assert set(calls) <= {"language_detection"}      # the intent decision itself made no LLM call


def test_a_forecast_request_whose_language_needs_the_llm_still_reaches_the_rule(monkeypatch):
    # No English or Indonesian keyword here, so language detection asks the LLM. That call is not
    # avoided by this rule; the intent decision after it is still deterministic.
    calls = run_with_language(monkeypatch, "en")
    out = run_query("Forecast next month's fraud rate for each merchant category")
    assert out["result"] == {"type": "reject", "message": EN_REFUSAL}
    assert calls and set(calls) == {"language_detection"}


@pytest.mark.parametrize("lang,message", [("en", GENERIC_EN), ("id", GENERIC_ID)])
def test_other_rejections_keep_the_generic_message(lang, message, monkeypatch):
    calls = run_with_language(monkeypatch, lang, llm_label="reject")
    out = run_query("What is insurance fraud?")
    assert out["result"] == {"type": "reject", "message": message}
    assert "intent_classification" in calls            # decided by the LLM classifier, as before


def test_the_rule_and_the_refusal_wording_use_one_predicate(monkeypatch):
    benign = "What is card fraud in simple words?"
    forecast = "Predict the monthly fraud rate for next quarter"

    # The rule follows the predicate ...
    monkeypatch.setattr(orch, "is_prediction_request", lambda q: True)
    assert detect_intent_heuristic(benign) == ("reject", 0.90)
    # ... and so does the wording, which is chosen by the same function.
    assert orch.reject_message(benign, "en") == EN_REFUSAL
    assert orch.reject_message(benign, "id") == ID_REFUSAL

    monkeypatch.setattr(orch, "is_prediction_request", lambda q: False)
    assert detect_intent_heuristic(forecast)[0] == "analytics"     # the time-series rule, as before
    assert orch.reject_message(forecast, "en") == GENERIC_EN
    assert orch.reject_message(forecast, "id") == GENERIC_ID


def test_a_request_asks_the_predicate_twice_once_for_the_decision_and_once_for_the_wording(monkeypatch):
    # If the refusal handler kept its own copy of the rule, only the intent rule would call the predicate.
    real = orch.is_prediction_request
    asked = []

    def spy(q):
        asked.append(q)
        return real(q)

    monkeypatch.setattr(orch, "is_prediction_request", spy)
    run_with_language(monkeypatch, "en")
    forecast = "Predict the monthly fraud rate for next quarter"
    assert run_query(forecast)["result"]["message"] == EN_REFUSAL
    assert len(asked) >= 2 and set(asked) == {forecast}


# ---- known gaps, pinned: the day one is fixed, its test fails until the ledger is updated -------

def test_a_year_literal_forecast_is_not_caught_and_still_routes_as_a_trend_question():
    assert detect_intent_heuristic("Predict the fraud trend for 2027") == ("analytics", 0.95), (
        "year-literal forecasts are now caught: update the enforcement ledger and the article"
    )


def test_a_forecast_request_with_no_time_reference_is_not_caught():
    assert detect_intent_heuristic("Can I get a forecast of fraud?") == ("rag", 0.40), (
        "forecast requests without a time reference are now caught: update the enforcement ledger"
    )
