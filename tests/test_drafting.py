"""Test the drafting of test questions."""

import logging

import pytest

from kgeval.drafting import draft_questions
from kgeval.errors import InputError
from kgeval.metrics.base import Inputs
from kgeval.metrics.reference.competency import Competency
from tests.doubles import AnsweringModel
from tests.factories import example_graph, example_schema, example_view, graph, node

FOUNDER_BIRTHPLACE = "In which country was the founder of the People's Action Party born?"


def stated(source: list[str], relationship: str, target: list[str]) -> dict[str, object]:
    return {"source_names": source, "relationship": relationship, "target_names": target}


def drafted(
    text: str, *facts: dict[str, object], entities: tuple[list[str], ...] = ()
) -> dict[str, object]:
    return {"text": text, "supporting_facts": list(facts), "supporting_entities": list(entities)}


def verdict(*questions: dict[str, object], symmetric: tuple[str, ...] = ()) -> dict[str, object]:
    return {"questions": list(questions), "symmetric_relationship_types": list(symmetric)}


EXAMPLE_VERDICTS = {
    "born in Singapore": verdict(
        drafted(
            FOUNDER_BIRTHPLACE,
            stated(["Lee Kuan Yew", "Harry Lee"], "founded", ["People's Action Party", "PAP"]),
            stated(["Lee Kuan Yew"], "born in", ["Singapore"]),
        ),
        drafted("Who founded Lee & Lee?", stated(["Lee Kuan Yew"], "FOUNDED", ["Lee & Lee"])),
        # Drop a question whose entity the chunk never names.
        drafted("Who leads Singapore?", stated(["Lawrence Wong"], "LEADS", ["Singapore"])),
    ),
    "Kwa Geok Choo married": verdict(
        # Name the entity as the chunk does, though the model lists another name first.
        drafted(
            "Whom did Kwa Geok Choo marry?",
            stated(["Kwa Geok Choo"], "MARRIED", ["Harry Lee", "Lee Kuan Yew"]),
        ),
        drafted("Whom did Kwa Geok Choo marry?", entities=(["Kwa Geok Choo"],)),
        symmetric=("married",),
    ),
}


def test_drafts_questions_from_chunks_in_the_graphs_names_and_vocabulary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = AnsweringModel(EXAMPLE_VERDICTS)

    with caplog.at_level(logging.WARNING, logger="kgeval"):
        questions = draft_questions(example_graph(), model)

    assert len(model.prompts) == 5
    [prompt] = [prompt for prompt in model.prompts if "born in Singapore" in prompt]
    # List the graph's relationship types, each spelled as most facts spell it, but no facts.
    assert "- FOUNDED\n- BORN_IN\n- ATTENDED\n- KNOWS\n" in prompt
    assert "Founded" not in prompt
    assert "-[:" not in prompt
    assert {question.text: question.supporting_facts for question in questions.questions} == {
        FOUNDER_BIRTHPLACE: (
            ("Lee Kuan Yew", "FOUNDED", "People's Action Party"),
            ("Lee Kuan Yew", "BORN_IN", "Singapore"),
        ),
        "Who founded Lee & Lee?": (("Lee Kuan Yew", "FOUNDED", "Lee & Lee"),),
        "Whom did Kwa Geok Choo marry?": (("Kwa Geok Choo", "MARRIED", "Lee Kuan Yew"),),
    }
    assert questions.aliases == {"Lee Kuan Yew": ("Harry Lee",), "People's Action Party": ("PAP",)}
    assert questions.symmetric_relationship_types == ("MARRIED",)
    assert caplog.messages == [
        "Dropped 1 drafted question with an entity the chunk does not name or a blank "
        "relationship type"
    ]
    # Find the one fact that the graph lacks.
    result = Competency().evaluate(example_view(), Inputs(questions=questions))
    assert (result.evaluated, result.failed) == (3, 1)
    assert "Who founded Lee & Lee?" in result.findings[0].message


def test_a_schema_that_allows_no_other_types_limits_the_supporting_facts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = AnsweringModel(EXAMPLE_VERDICTS)
    schema = example_schema(
        relationship_types=["BORN_IN", "MARRIED"],
        patterns=[["Person", "BORN_IN", "Location"], ["Person", "MARRIED", "Person"]],
    )

    with caplog.at_level(logging.WARNING, logger="kgeval"):
        questions = draft_questions(example_graph(), model, schema=schema)

    assert model.prompts[0].endswith("needs a fact of another type:\n- BORN_IN\n- MARRIED")
    assert [question.text for question in questions.questions] == ["Whom did Kwa Geok Choo marry?"]
    assert caplog.messages == [
        "Dropped 3 drafted questions with an entity the chunk does not name or a relationship "
        "type the schema lacks"
    ]


def test_drafting_fails_without_a_question_to_draft() -> None:
    model = AnsweringModel({})

    with pytest.raises(InputError, match="no chunk with text"):
        draft_questions(graph(node("ada", "Person", name="Ada Lovelace")), model)
    with pytest.raises(InputError, match="no usable question was drafted from the 5 sampled"):
        draft_questions(example_graph(), model)
