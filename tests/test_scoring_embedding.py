"""
The embedding-similarity part of the answer score must actually run.

Found while auditing the article that describes it: the scorer called
`embedding_model.embed(...)`, a method that does not exist. The call sat inside
`except Exception: return 0.0`, so the component, 35% of the weight and the one
the article calls "grounding", returned 0.0 for every answer without ever failing.
"""

import logging

import pytest

import src.llm.scoring as scoring


@pytest.fixture
def project_logs():
    """Project loggers do not propagate, so caplog cannot see them: capture directly."""
    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Capture()
    logger = logging.getLogger("src.llm.scoring")
    logger.addHandler(handler)
    old_level = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)


@pytest.fixture
def embed(monkeypatch):
    """Replace the batched embedding call with a lookup table; record every request."""
    requests = []
    table = {}

    def fake_embed_texts(texts):
        requests.append(list(texts))
        return [table.get(t, [0.0, 0.0, 1.0]) for t in texts]

    monkeypatch.setattr(scoring, "embed_texts", fake_embed_texts, raising=False)
    return requests, table


CHUNKS = [{"content": "chunk one"}, {"content": "chunk two"}]


def test_similarity_is_computed_from_the_embeddings(embed):
    _, table = embed
    table.update({"q": [1, 0, 0], "a": [1, 0, 0], "chunk one": [1, 0, 0], "chunk two": [1, 0, 0]})
    assert scoring.embedding_similarity("q", "a", CHUNKS) == 1.0


def test_an_answer_unrelated_to_its_chunks_scores_lower(embed):
    _, table = embed
    table.update({"q": [1, 0, 0], "a": [1, 0, 0], "chunk one": [0, 1, 0], "chunk two": [0, 1, 0]})
    # mean of question-answer (1.0) and two orthogonal chunks (0.0, 0.0)
    assert scoring.embedding_similarity("q", "a", CHUNKS) == pytest.approx(1 / 3, abs=1e-3)


def test_the_question_the_answer_and_every_chunk_go_in_one_request(embed):
    requests, _ = embed
    scoring.embedding_similarity("q", "a", CHUNKS)
    assert len(requests) == 1, "the first design would have made one request per text"
    assert requests[0] == ["q", "a", "chunk one", "chunk two"]


def test_chunks_are_truncated_before_they_are_embedded(embed):
    requests, _ = embed
    scoring.embedding_similarity("q", "a", [{"content": "x" * 2000}])
    assert len(requests[0][2]) == 500


def test_a_failing_embedding_call_degrades_to_zero_but_is_not_silent(monkeypatch, project_logs):
    def boom(texts):
        raise ConnectionError("embeddings down")

    monkeypatch.setattr(scoring, "embed_texts", boom, raising=False)
    assert scoring.embedding_similarity("q", "a", CHUNKS) == 0.0
    assert any("embedding" in r.getMessage().lower() and r.levelno >= logging.WARNING for r in project_logs)


def test_dummy_zero_vectors_from_a_disabled_embedder_score_zero(monkeypatch):
    monkeypatch.setattr(scoring, "embed_texts", lambda texts: [[0.0, 0.0, 0.0] for _ in texts], raising=False)
    assert scoring.embedding_similarity("q", "a", CHUNKS) == 0.0


def test_the_component_really_contributes_to_the_final_score(embed, monkeypatch):
    _, table = embed
    table.update({"q": [1, 0, 0], "a": [1, 0, 0], "chunk one": [1, 0, 0], "chunk two": [1, 0, 0]})
    question = "what is card fraud"
    answer = "card fraud is the misuse of card details " * 4
    chunks = [{"content": "card fraud details " * 200}, {"content": "misuse of cards " * 200}]
    table.update({question: [1, 0, 0], answer: [1, 0, 0], chunks[0]["content"][:500]: [1, 0, 0], chunks[1]["content"][:500]: [1, 0, 0]})

    with_embeddings = scoring.score_answer(question, answer, chunks)["final_score"]

    def boom(texts):
        raise ConnectionError("down")

    monkeypatch.setattr(scoring, "embed_texts", boom, raising=False)
    without = scoring.score_answer(question, answer, chunks)["final_score"]

    assert with_embeddings - without == pytest.approx(scoring.W_EMBED * 1.0, abs=0.01)


def test_the_scorer_only_uses_embedding_functions_that_exist():
    from src.embeddings import embedder

    assert callable(getattr(embedder, "embed_texts", None))
    assert not hasattr(embedder.embedding_model, "embed"), "if this method is added, scoring may use it again"
