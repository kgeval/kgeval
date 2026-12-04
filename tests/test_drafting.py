"""Test the drafting of test questions."""

import logging

import pytest

from kgeval.drafting import draft_questions
from kgeval.errors import InputError, VerdictError
from kgeval.metrics.base import Inputs
from kgeval.metrics.reference.competency import Competency
from tests.doubles import AnsweringModel
from tests.factories import example_graph, example_schema, example_view, graph, node

BORN = "Lee Kuan Yew was born in Singapore."
MARRIED = "Kwa Geok Choo married Lee Kuan Yew."


def stated(
    source: list[str], relationship: str, target: list[str], quote: str
) -> dict[str, object]:
    return {
        "source_names": source,
        "relationship": relationship,
        "target_names": target,
        "quote": quote,
    }


def facts(*stated_facts: dict[str, object], symmetric: tuple[str, ...] = ()) -> dict[str, object]:
    return {"facts": list(stated_facts), "symmetric_relationship_types": list(symmetric)}


EXAMPLE_FACTS = {
    "born in Singapore": facts(
        stated(["Lee Kuan Yew", "Harry Lee"], "born in", ["Singapore"], BORN),
        stated(
            ["Lee Kuan Yew"],
            "founded",
            ["People's Action Party", "PAP"],
            "He co-founded the People's Action Party",
        ),
        stated(["Lee Kuan Yew"], "FOUNDED", ["Lee & Lee"], "the law firm Lee & Lee."),
        # Ignore a fact whose entity the chunk never names.
        stated(["Lawrence Wong"], "LEADS", ["Singapore"], BORN),
    ),
    "Kwa Geok Choo married": facts(
        stated(["Kwa Geok Choo"], "MARRIED", ["Lee Kuan Yew"], MARRIED),
        # Count a fact that holds in both directions once.
        stated(["Lee Kuan Yew"], "MARRIED", ["Kwa Geok Choo"], MARRIED),
        # Leave out a fact that links an entity to itself.
        stated(["Kwa Geok Choo"], "KNOWS", ["Kwa Geok Choo"], MARRIED),
        symmetric=("married",),
    ),
    "studied law": facts(
        # Merge the names that the chunk uses for one entity into it.
        stated(
            ["Lee", "Lee Kuan Yew"],
            "STUDIED_AT",
            ["Fitzwilliam College"],
            "Lee studied law at Fitzwilliam College",
        ),
        stated(
            ["Lee Kuan Yew"],
            "ATTENDED",
            ["Raffles Institution"],
            "As a boy, Lee Kuan Yew attended Raffles Institution.",
        ),
    ),
    "Raffles founded": facts(
        # Keep a name of another entity out of the aliases.
        stated(
            ["Raffles", "Sir Stamford Raffles", "Raffles Institution"],
            "FOUNDED",
            ["modern Singapore", "Singapore"],
            "Raffles founded modern Singapore in 1819.",
        ),
        # Ignore a fact whose passage the chunk lacks.
        stated(["Raffles"], "FOUNDED", ["Singapore"], "Raffles founded Singapore in 1819."),
    ),
}


def test_drafts_questions_about_facts_and_pairs_of_facts_that_chunks_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = AnsweringModel(EXAMPLE_FACTS)

    with caplog.at_level(logging.WARNING, logger="kgeval"):
        questions = draft_questions(example_graph(), model, size=5, multi_hop=0.4)

    [prompt] = [
        prompt for prompt in model.prompts if "listing the facts" in prompt and BORN in prompt
    ]
    # List the graph's relationship types, each spelled as most facts spell it, but no facts.
    assert "- FOUNDED\n- BORN_IN\n- ATTENDED\n- KNOWS\n" in prompt
    assert "Founded" not in prompt
    assert "-[:" not in prompt
    # Pair facts from two chunks, then ask about the facts that no pair asks about.
    supports = [question.supporting_facts for question in questions.questions]
    assert [len(support) for support in supports] == [2, 2, 1, 1, 1]
    assert sorted(fact for support in supports for fact in support) == [
        ("Kwa Geok Choo", "MARRIED", "Lee Kuan Yew"),
        ("Lee Kuan Yew", "ATTENDED", "Raffles Institution"),
        ("Lee Kuan Yew", "BORN_IN", "Singapore"),
        ("Lee Kuan Yew", "FOUNDED", "Lee & Lee"),
        ("Lee Kuan Yew", "FOUNDED", "People's Action Party"),
        ("Lee Kuan Yew", "STUDIED_AT", "Fitzwilliam College"),
        ("Raffles", "FOUNDED", "Singapore"),
    ]
    assert {quote for question in questions.questions for quote in question.quotes} == {
        BORN,
        MARRIED,
        "He co-founded the People's Action Party",
        "the law firm Lee & Lee.",
        "Lee studied law at Fitzwilliam College",
        "As a boy, Lee Kuan Yew attended Raffles Institution.",
        "Raffles founded modern Singapore in 1819.",
    }
    assert {name: set(others) for name, others in questions.aliases.items()} == {
        "Lee Kuan Yew": {"Harry Lee", "Lee"},
        "People's Action Party": {"PAP"},
        "Singapore": {"modern Singapore"},
        "Raffles": {"Sir Stamford Raffles"},
    }
    assert questions.symmetric_relationship_types == ("MARRIED",)
    assert caplog.messages == [
        "Ignored 2 stated facts with a name or passage that their chunk lacks, or with a "
        "blank relationship type"
    ]
    # Find the facts that the graph lacks.
    lacking = {
        ("Lee Kuan Yew", "FOUNDED", "Lee & Lee"),
        ("Lee Kuan Yew", "ATTENDED", "Raffles Institution"),
    }
    result = Competency().evaluate(example_view(), Inputs(questions=questions))
    assert (result.evaluated, result.failed) == (
        5,
        sum(bool(lacking & set(support)) for support in supports),
    )


def test_drafting_drops_a_question_that_names_the_entity_linking_its_facts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    naming = {"text": "Who married Lee Kuan Yew, who was born in Singapore?"}
    model = AnsweringModel({'Refer to "': naming, **EXAMPLE_FACTS})

    with caplog.at_level(logging.WARNING, logger="kgeval"):
        questions = draft_questions(example_graph(), model, size=5, multi_hop=0.4)

    assert [len(question.supporting_facts) for question in questions.questions] == [1, 1, 1]
    assert "Dropped 2 drafted questions naming the entity that links their facts" in caplog.messages


def test_a_schema_that_allows_no_other_types_limits_the_facts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = AnsweringModel(EXAMPLE_FACTS)
    schema = example_schema(
        relationship_types=["BORN_IN", "MARRIED"],
        patterns=[["Person", "BORN_IN", "Location"], ["Person", "MARRIED", "Person"]],
    )

    with caplog.at_level(logging.WARNING, logger="kgeval"):
        questions = draft_questions(example_graph(), model, schema=schema, size=2)

    assert model.prompts[0].endswith("give the type as the relationship:\n- BORN_IN\n- MARRIED")
    assert {fact for question in questions.questions for fact in question.supporting_facts} == {
        ("Lee Kuan Yew", "BORN_IN", "Singapore"),
        ("Kwa Geok Choo", "MARRIED", "Lee Kuan Yew"),
    }
    assert caplog.messages[0] == (
        "Ignored 8 stated facts with a name or passage that their chunk lacks, or with a "
        "relationship type the schema lacks"
    )


def test_drafting_keeps_the_facts_of_earlier_chunks_when_a_later_batch_gets_no_verdict() -> None:
    error = VerdictError("unparsable")
    model = AnsweringModel({"Fitzwilliam College, Cambridge": error, **EXAMPLE_FACTS})

    # Read the chunk on Lee Kuan Yew's birth, then the one on his studies, as seed 0 orders them.
    questions = draft_questions(example_graph(), model, size=1, multi_hop=1)

    # Ask about one fact, since no fact of another chunk links to those of the first.
    [question] = questions.questions
    assert len(question.supporting_facts) == 1


def test_drafting_fails_without_a_question_to_draft() -> None:
    model = AnsweringModel({})

    with pytest.raises(InputError, match="no chunk with text"):
        draft_questions(graph(node("ada", "Person", name="Ada Lovelace")), model)
    with pytest.raises(InputError, match="no usable question was drafted from the 5 chunks"):
        draft_questions(example_graph(), model)
    with pytest.raises(InputError, match="multi_hop between 0 and 1"):
        draft_questions(example_graph(), model, multi_hop=2)
