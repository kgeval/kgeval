"""Test the extraction completeness metric."""

import logging

import pytest

from kgeval.graph.layout import Layout
from kgeval.graph.model import Graph, Node, Relationship
from kgeval.graph.view import GraphView
from kgeval.metrics.base import NO_LEXICAL_NODES, Inputs
from kgeval.metrics.model.extraction import ExtractionCompleteness
from tests.doubles import ScriptedModel
from tests.factories import example_graph, example_schema, example_view, node, relationship, view


def stated(source: list[str], relationship: str, target: list[str]) -> dict[str, object]:
    return {"source_names": source, "relationship": relationship, "target_names": target}


def test_model_reads_each_chunk_with_text_without_the_graph() -> None:
    model, rebuilt_model = ScriptedModel(), ScriptedModel()
    graph = example_graph()
    lexical = {item.id for item in example_view().lexical_nodes}
    rebuilt = Graph(
        nodes=tuple(item for item in graph.nodes if item.id in lexical),
        relationships=tuple(
            link for link in graph.relationships if {link.source_id, link.target_id} <= lexical
        ),
    )

    result = ExtractionCompleteness().evaluate(example_view(), Inputs(model=model))
    ExtractionCompleteness().evaluate(GraphView(rebuilt), Inputs(model=rebuilt_model))

    assert len(model.prompts) == 5
    # Ask the same whatever was extracted, so every build gets the same chunks and facts.
    assert sorted(model.prompts) == sorted(rebuilt_model.prompts)
    [chunk1] = [prompt for prompt in model.prompts if "born in Singapore" in prompt]
    assert "<chunk>\nLee Kuan Yew was born in Singapore." in chunk1
    assert '"Lee Kuan Yew" (Person)' not in chunk1
    assert "relationship types" not in chunk1
    assert result.skip_reason == "no facts stated in chunks to evaluate"


def test_pairs_of_entities_with_missing_facts_fail_with_what_is_missing() -> None:
    model = ScriptedModel(
        "born in Singapore",
        rejection={
            "facts": [
                stated(["Lee Kuan Yew"], "was born in", ["Singapore"]),
                stated(["Lee Kuan Yew"], "co-founded", ["People's Action Party"]),
                stated(["Lee Kuan Yew"], "led", ["People's Action Party"]),
                stated(["Lee Kuan Yew"], "co-founded", ["Lee & Lee"]),
                stated(["People's Action Party"], "is based in", ["Singapore"]),
                # Count a fact the model lists twice once.
                stated(["People's Action Party"], "is based in", ["Singapore"]),
            ]
        },
    )

    result = ExtractionCompleteness().evaluate(example_view(), Inputs(model=model))

    # Fail one of the two facts between Lee Kuan Yew and the party, whose fact is FOUNDED.
    assert (result.evaluated, result.failed) == (5, 3)
    messages = [finding.message.split("(Chunk) ")[1] for finding in result.findings]
    assert messages == [
        """states that "Lee Kuan Yew" co-founded "People's Action Party" and that """
        """"Lee Kuan Yew" led "People's Action Party", but the graph has only 1 fact """
        "between them grounded in it",
        'states that "Lee Kuan Yew" co-founded "Lee & Lee", but no entity extracted from it '
        'is named "Lee & Lee"',
        """states that "People's Action Party" is based in "Singapore", but the graph has no """
        "fact between them grounded in it",
    ]
    assert [finding.node_ids for finding in result.findings] == [
        ("chunk1", "lee", "pap"),
        ("chunk1", "lee"),
        ("chunk1", "pap", "singapore"),
    ]
    assert result.findings[1].subject.endswith(" (Chunk): lee kuan yew and lee lee")
    assert result.confidence_interval is None
    unextracted = ExtractionCompleteness().evaluate(
        view(node("c", "Chunk", text="Ada met Zoe."), node("a", "Person", name="Ada")),
        Inputs(model=ScriptedModel("Ada", rejection={"facts": [stated(["Ada"], "met", ["Zoe"])]})),
    )
    # Count the facts of a chunk that nothing was extracted from as missing.
    assert (unextracted.evaluated, unextracted.failed) == (1, 1)
    assert unextracted.findings[0].message.endswith('is named "Ada" or "Zoe"')


def test_facts_match_entities_by_any_name_but_need_names_in_the_chunk(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel(
        "Ada met",
        rejection={
            "facts": [
                stated(["Ada", "Ada Lovelace"], "met", ["Babbage", "Charles Babbage"]),
                stated(["Ada Lovelace"], "married", ["William King"]),
            ]
        },
    )
    graph = view(
        node("c", "Chunk", text="Ada met Babbage in 1833."),
        node("ada", "__Entity__", name="Ada Lovelace"),
        node("babbage", "__Entity__", name="Charles Babbage"),
        relationship("h1", "c", "HAS_ENTITY", "ada"),
        relationship("h2", "c", "HAS_ENTITY", "babbage"),
        relationship("met", "babbage", "MET", "ada"),
    )

    with caplog.at_level(logging.WARNING, logger="kgeval"):
        result = ExtractionCompleteness().evaluate(graph, Inputs(model=model))

    assert (result.evaluated, result.failed) == (1, 0)
    assert caplog.messages == ["Ignored 1 stated fact with an entity the chunk does not name"]


def test_a_closed_schema_limits_facts_to_its_relationship_types() -> None:
    def evaluate(schema_changes: dict[str, object]) -> tuple[ScriptedModel, int, str]:
        model = ScriptedModel(
            "born in Singapore",
            rejection={
                "facts": [
                    stated(["Lee Kuan Yew"], "BORN_IN", ["Singapore"]),
                    stated(["Lee Kuan Yew"], "co-founded", ["Lee & Lee"]),
                ]
            },
        )
        inputs = Inputs(model=model, schema=example_schema(**schema_changes))
        result = ExtractionCompleteness().evaluate(example_view(), inputs)
        return model, result.evaluated, result.signature

    closed, closed_evaluated, closed_signature = evaluate({})
    _, open_evaluated, open_signature = evaluate({"additional_relationship_types": True})

    assert (
        "relationship types, and give the type as the relationship:\n- BORN_IN\n- FOUNDED\n"
        in (closed.prompts[0])
    )
    assert (closed_evaluated, open_evaluated) == (1, 2)
    assert "|schema=" in closed_signature
    assert open_signature == "extraction_completeness|model=scripted|sample_size=100|seed=0"


def test_metric_skips_graphs_without_chunk_text() -> None:
    def skip_reason(*elements: Node | Relationship, layout: Layout | None = None) -> str | None:
        return (
            ExtractionCompleteness()
            .evaluate(view(*elements, layout=layout), Inputs(model=ScriptedModel()))
            .skip_reason
        )

    assert skip_reason(node("a", "Person")) == NO_LEXICAL_NODES
    assert (
        skip_reason(
            node("c", "Chunk"),
            node("a", "Person", name="Ada"),
            relationship("h", "c", "HAS_ENTITY", "a"),
            layout=Layout(lexical_labels=frozenset({"Chunk"})),
        )
        == "no chunk has text"
    )
