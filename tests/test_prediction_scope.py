"""
The prediction non-goal is enforced, deterministically.

docs/system_contract.md lists "predict future fraud" as a non-goal. Before this rule nothing enforced it:
a forecast request was answered with historical data (analytics, confidence 0.90 to 0.95) or left to the
LLM classifier (confidence 0.40). Now a keyword rule in `detect_intent_heuristic` refuses it, with no LLM call
at the intent stage.

What these tests prove: the rule rejects forecast requests in English and Indonesian at confidence 0.90,
before the time-series rule; it leaves historical trend questions, questions ABOUT predictive models,
questions about system functionality and questions about what a published report says exactly as they were
routed; and the rule and the refusal wording use one predicate. What they do not prove: that every forecast
request is caught (see the pinned gaps at the bottom), or that the whole request path makes no LLM call:
language detection can still call one.

The rule looks at the ROLE a predictive word plays, not at whether it is present. A request to predict is one
of three frames: a COMMAND ("Predict ...", "Can you forecast ..."), a request for the predicted VALUE ("What is
the forecast for ...", "Berapa prediksi ..."), or a MOVEMENT question ("Will card fraud rise ..."). The same
words in another role (a method, a feature, a concept) are not a request. A forward-looking time reference is
required in every frame.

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

EN_FUTURE = [
    "next day", "next week", "next month", "next quarter", "next year", "next 5 years", "next 3 months",
    "tomorrow", "upcoming", "in the future", "future", "coming months", "coming year", "coming weeks",
    "coming quarters",
]
ID_FUTURE = [
    "tahun depan", "bulan depan", "minggu depan", "kuartal depan", "hari depan",
    "mendatang", "ke depan", "besok", "masa depan",
]


@pytest.mark.parametrize("ref", EN_FUTURE)
def test_each_english_future_reference_triggers_the_rule(ref):
    assert detect_intent_heuristic(f"predict the fraud rate {ref}")[0] == "reject"


@pytest.mark.parametrize("ref", ID_FUTURE)
def test_each_indonesian_future_reference_triggers_the_rule(ref):
    assert detect_intent_heuristic(f"prediksi tingkat fraud {ref}")[0] == "reject"


# Frame 1, COMMAND: the predictive verb is the request. Bare, after a request prefix, or after a comma.
EN_COMMAND_VERBS = ["predict", "forecast"]
ID_COMMAND_VERBS = [
    "prediksikan", "prediksi", "perkirakan", "ramalkan", "proyeksikan",
    "memprediksi", "memperkirakan", "meramalkan", "memproyeksikan",
]
EN_PREFIXES = [
    "please", "kindly", "can you", "could you", "would you", "will you", "can you please",
    "i want you to", "i need you to", "help me",
]
ID_PREFIXES = ["tolong", "coba", "mohon", "silakan", "bisakah kamu", "dapatkah anda", "bisa", "mampu"]


@pytest.mark.parametrize("verb", EN_COMMAND_VERBS)
def test_each_english_command_verb_triggers_the_rule(verb):
    assert detect_intent_heuristic(f"{verb} the fraud rate next year")[0] == "reject"


@pytest.mark.parametrize("verb", ID_COMMAND_VERBS)
def test_each_indonesian_command_verb_triggers_the_rule(verb):
    assert detect_intent_heuristic(f"{verb} tingkat fraud tahun depan")[0] == "reject"


@pytest.mark.parametrize("prefix", EN_PREFIXES)
def test_each_english_request_prefix_still_makes_the_verb_a_command(prefix):
    assert detect_intent_heuristic(f"{prefix} predict the fraud rate next year")[0] == "reject"


@pytest.mark.parametrize("prefix", ID_PREFIXES)
def test_each_indonesian_request_prefix_still_makes_the_verb_a_command(prefix):
    assert detect_intent_heuristic(f"{prefix} perkirakan tingkat fraud tahun depan")[0] == "reject"


@pytest.mark.parametrize("text", [
    "Given the history, predict the fraud rate next year",
    "Is the trend stable? Forecast it for next year",
    "Which merchants matter most; predict their fraud next quarter",
])
def test_a_command_after_a_sentence_or_clause_boundary_counts(text):
    assert detect_intent_heuristic(text)[0] == "reject"


# Frame 2, VALUE: the user asks for the prediction itself.
EN_VALUE_LEADS = [
    "what is", "what's", "what are", "what would be", "give me", "show me", "tell me", "provide",
    "get", "i want", "i need",
]
EN_VALUE_ADJECTIVES = ["predicted", "forecasted", "projected"]
EN_VALUE_NOUNS = ["prediction", "forecast", "projection", "predictions", "forecasts", "projections"]
EN_VALUE_LINKS = ["of", "for", "on", "about"]
ID_VALUE_LEADS = ["berapa", "apa", "berikan", "beri", "tunjukkan", "sebutkan"]
ID_VALUE_NOUNS = ["prediksi", "perkiraan", "proyeksi", "ramalan"]


@pytest.mark.parametrize("lead", EN_VALUE_LEADS)
def test_each_english_value_request_lead_in_triggers_the_rule(lead):
    assert detect_intent_heuristic(f"{lead} the predicted fraud rate next year")[0] == "reject"


@pytest.mark.parametrize("adjective", EN_VALUE_ADJECTIVES)
def test_each_english_predicted_value_adjective_triggers_the_rule(adjective):
    assert detect_intent_heuristic(f"what is the {adjective} fraud rate next year")[0] == "reject"


@pytest.mark.parametrize("noun", EN_VALUE_NOUNS)
def test_each_english_value_noun_triggers_the_rule(noun):
    assert detect_intent_heuristic(f"what is the {noun} for fraud next year")[0] == "reject"


@pytest.mark.parametrize("link", EN_VALUE_LINKS)
def test_each_english_value_noun_link_triggers_the_rule(link):
    assert detect_intent_heuristic(f"what is the forecast {link} fraud next year")[0] == "reject"


@pytest.mark.parametrize("lead", ID_VALUE_LEADS)
def test_each_indonesian_value_request_lead_in_triggers_the_rule(lead):
    assert detect_intent_heuristic(f"{lead} prediksi fraud tahun depan")[0] == "reject"


@pytest.mark.parametrize("noun", ID_VALUE_NOUNS)
def test_each_indonesian_value_noun_triggers_the_rule(noun):
    assert detect_intent_heuristic(f"berapa {noun} fraud tahun depan")[0] == "reject"


# Frame 3, MOVEMENT: will / akan + a direction verb + a fraud word.
EN_MOVEMENT = ["rise", "increase", "go up", "climb", "grow", "surge", "spike", "fall", "decrease", "decline",
               "drop", "go down"]
ID_MOVEMENT = ["naik", "turun", "meningkat", "menurun", "bertambah", "berkurang", "melonjak"]
EN_FRAUD_WORDS = ["fraud", "fraudulent transactions", "chargebacks", "losses"]


@pytest.mark.parametrize("verb", EN_MOVEMENT)
def test_each_english_direction_verb_triggers_the_movement_frame(verb):
    assert detect_intent_heuristic(f"Will card fraud {verb} next year?")[0] == "reject"


@pytest.mark.parametrize("verb", ID_MOVEMENT)
def test_each_indonesian_direction_verb_triggers_the_movement_frame(verb):
    assert detect_intent_heuristic(f"Apakah tingkat fraud akan {verb} tahun depan?")[0] == "reject"


@pytest.mark.parametrize("word", EN_FRAUD_WORDS)
def test_each_fraud_word_triggers_the_movement_frame(word):
    assert detect_intent_heuristic(f"Will {word} rise next year?")[0] == "reject"


@pytest.mark.parametrize("text", [
    "Do you think card fraud will increase next year?",      # fraud word BEFORE the modal
    "Apakah penipuan kartu akan naik tahun depan?",
])
def test_the_movement_frame_accepts_the_fraud_word_on_either_side_of_the_modal(text):
    assert detect_intent_heuristic(text)[0] == "reject"


# ---- the same words in another role are NOT a request -----------------------------------------
# These are the false positives of the first version of the rule: a predictive word or a bare "will"
# next to a future word, with nothing asking the system to predict.

NOT_A_REQUEST = [
    # B. methodology: how something is calculated, not a prediction
    "How will the fraud rate be calculated next year?",
    "How will the monthly fraud report be generated next quarter?",
    "What is the forecast methodology for fraud in the future?",
    "What is the forecast methodology?",
    "Explain the prediction approach used for fraud in the coming years",
    # C. functionality: what the system will show or do
    "Will the dashboard show next month's fraud rate?",
    "Will the API return the fraud rate for next quarter?",
    "Will you support forecasting in the future?",
    "Will the dashboard grow next month?",                   # a direction verb alone, with no fraud word
    "Apakah dashboard akan menampilkan tingkat fraud bulan depan?",
    # D. concepts: how prediction works
    "How do predictive fraud models work?",
    "How do models predict fraud in the future?",
    "Why is it hard to forecast fraud in the coming years?",
    "What is forecasting used for in fraud analytics, in the future?",
    "Bagaimana model memprediksi fraud di masa depan?",
    # a command verb in the middle of a question is a subject's verb, not a command to the system
    "Which team will predict fraud next quarter?",
    # a prediction is mentioned but a present transaction is classified, not the future
    "Predict whether this transaction is fraud",
]


@pytest.mark.parametrize("text", NOT_A_REQUEST)
def test_a_question_about_methods_features_or_concepts_is_not_a_forecast_request(text):
    assert orch.is_prediction_request(text) is False
    assert detect_intent_heuristic(text)[0] != "reject"


@pytest.mark.parametrize("text", NOT_A_REQUEST)
def test_a_question_about_methods_features_or_concepts_gets_no_forecast_refusal(text):
    for lang in ("en", "id"):
        assert orch.reject_message(text, lang) in (GENERIC_EN, GENERIC_ID)


# ---- a document cue must not override an explicit request to predict ----------------------------

@pytest.mark.parametrize("text", [
    "Predict the fraud trend according to the data for next year.",
    "Predict fraud next year according to the data",
    "Forecast next year's fraud losses using the EBA report",
    "According to the report, predict the fraud rate next year",
    "Can you predict next year's fraud according to the authors' data?",
    "Berdasarkan laporan, perkirakan fraud tahun depan",
])
def test_a_command_to_predict_is_not_overridden_by_a_document_cue(text):
    assert orch.is_prediction_request(text) is True
    assert detect_intent_heuristic(text) == ("reject", 0.90)


@pytest.mark.parametrize("text", [
    "What is predicted in the report for next year?",
    "What is the forecast in the EBA report for next year?",
    "According to the report, will fraud rise in the coming years?",
    "What does the EBA report say about the forecast for next year?",
    "What does the report predict about future losses?",
])
def test_a_document_question_that_is_not_a_command_keeps_the_document_exemption(text):
    assert orch.is_prediction_request(text) is False
    assert detect_intent_heuristic(text)[0] != "reject"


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
    # recorded from the version of the rule that was reviewed and corrected: these must not move
    ("How did fraud change last year?", ("rag", 0.40)),                 # no keyword: the LLM classifier decides
    ("What does the report predict about future losses?", ("rag", 0.40)),
    ("How do predictive fraud models work?", ("rag", 0.40)),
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


# ---- known limits, pinned: the day one is fixed, its test fails until the ledger is updated ---------
# Missed forecasts: the rule prefers a miss (the request is then routed as it was before the rule) to a
# false refusal (a legitimate question is blocked).

def test_a_year_literal_forecast_is_not_caught_and_still_routes_as_a_trend_question():
    assert detect_intent_heuristic("Predict the fraud trend for 2027") == ("analytics", 0.95), (
        "year-literal forecasts are now caught: update the enforcement ledger and the article"
    )


def test_a_forecast_request_with_no_time_reference_is_not_caught():
    assert detect_intent_heuristic("Can I get a forecast of fraud?") == ("rag", 0.40), (
        "forecast requests without a time reference are now caught: update the enforcement ledger"
    )


def test_a_what_will_it_be_question_is_not_caught():
    assert detect_intent_heuristic("What will the fraud rate be in the future?") == ("rag", 0.40), (
        "'what will ... be' is now caught: update the enforcement ledger"
    )


def test_a_movement_question_under_a_document_cue_is_not_caught():
    # The document exemption still applies to the weaker frames (value and movement), so this is a miss.
    assert detect_intent_heuristic("Will card fraud rise next year, according to the data?")[0] != "reject", (
        "this is now caught: update the enforcement ledger"
    )


# False refusals the rule still makes. A noun phrase can read as a command, and a feature question can read
# as a fraud movement question. Both are rare and both are named in the enforcement ledger.

def test_a_sentence_that_starts_with_a_predictive_noun_reads_as_a_command():
    assert orch.is_prediction_request("Forecast methodology for next year?") is True, (
        "the noun-versus-command limit is gone: update the enforcement ledger"
    )


def test_a_feature_question_with_a_direction_verb_and_a_fraud_word_reads_as_a_forecast():
    assert orch.is_prediction_request("Will the fraud dashboard grow next month?") is True, (
        "the feature-versus-movement limit is gone: update the enforcement ledger"
    )
