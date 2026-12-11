"""The oracle names the answer's language instead of leaving it implicit.

With English instructions and "answer in the language of the question",
qwen2.5:3b answered "De que tratan mis notas?" in English.
"""
import pytest

from grimore.cognition.language import note_language, question_language
from grimore.cognition.oracle import _answer_request


@pytest.mark.parametrize("question, language", [
    ("De que tratan mis notas?", "Spanish"),
    ("¿Qué dice sobre las ranas?", "Spanish"),
    ("qué es el limes", "Spanish"),
    ("What are my notes about?", "English"),
    ("How does the limes work?", "English"),
])
def test_short_questions_name_their_language(question, language):
    assert question_language(question) == language


@pytest.mark.parametrize("question", ["Sócrates", "Roma", "limes", ""])
def test_unclear_questions_name_none(question):
    assert question_language(question) is None


def test_the_answer_request_names_the_language():
    assert _answer_request("De que tratan mis notas?").endswith(" Answer in Spanish.")
    assert _answer_request("What are my notes about?").endswith(" Answer in English.")


def test_an_unclear_question_keeps_the_generic_rule():
    assert "Answer in" not in _answer_request("Sócrates")


def test_notes_still_need_more_evidence_than_questions():
    # Three Spanish function words name a question, not a note.
    assert question_language("de que mis") == "Spanish"
    assert note_language("de que mis") is None
