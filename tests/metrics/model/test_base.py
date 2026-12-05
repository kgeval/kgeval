"""Test the base classes of the model metrics."""

from typing import ClassVar

import pytest
from pydantic import BaseModel

from kgeval.errors import ModelError, VerdictError
from kgeval.evaluation import evaluate
from kgeval.graph.model import Node
from kgeval.graph.view import GraphView
from kgeval.metrics.base import Finding, Inputs, MetricCategory, MetricResult
from kgeval.metrics.catalog import BUILTIN_METRICS
from kgeval.metrics.model._prompts import chunk_texts, entity_name, quote_chunks, spell
from kgeval.metrics.model.base import SampledMetric, ask_prompts
from kgeval.metrics.model.criteria import EntityCriterion, FactCriterion
from tests.doubles import FailingModel, ScriptedModel, UnusableModel
from tests.factories import example_view, graph, node, relationship, view

MODEL = Inputs(model=ScriptedModel())


class Verdict(BaseModel):
    reason: str
    approved: bool


class EntityApproval(SampledMetric):
    """Ask the model to approve each sampled entity, by ID."""

    name: ClassVar[str] = "entity_approval"
    unit: ClassVar[str] = "entities"

    def evaluate(self, graph: GraphView, inputs: Inputs) -> MetricResult:
        sample = self.sample(graph.entities, lambda entity: entity.id)
        verdicts = self.ask_all(inputs, [entity.id for entity in sample], Verdict)
        findings = [
            Finding(message=entity.id, node_ids=(entity.id,))
            for entity, verdict in zip(sample, verdicts, strict=True)
            if verdict is not None and not verdict.approved
        ]
        return self.estimate(
            inputs, len(graph.entities), len(sample), findings, verdicts.count(None)
        )


def sampled(size: int, seed: int = 0) -> set[str]:
    model = ScriptedModel()
    EntityApproval(sample_size=size, seed=seed).evaluate(example_view(), Inputs(model=model))
    return set(model.prompts)


def test_sample_is_reproducible_and_only_grows_with_its_size() -> None:
    assert sampled(3) == sampled(3)
    assert sampled(3) < sampled(5)
    assert sampled(3) != sampled(3, seed=1)


def test_units_that_share_content_are_ranked_apart() -> None:
    population = ["copy"] * 10 + [f"unit {number}" for number in range(10)]

    ranked = EntityApproval(sample_size=20).sample(population, lambda unit: unit)

    positions = [index for index, unit in enumerate(ranked) if unit == "copy"]
    assert positions[-1] - positions[0] > len(positions) - 1


def test_estimates_from_a_sample_carry_a_wilson_interval() -> None:
    findings = [Finding(message="rejected"), Finding(message="rejected")]

    result = EntityApproval().estimate(MODEL, population=20, sampled=10, findings=findings)

    assert (result.evaluated, result.failed) == (10, 2)
    assert result.confidence_interval == pytest.approx((0.4902, 0.9433), abs=1e-4)


def test_clusters_of_one_unit_get_the_plain_wilson_interval() -> None:
    clusters = [(1, 1)] * 8 + [(1, 0)] * 2

    result = EntityApproval().estimate_clusters(
        MODEL, 20, clusters, [Finding(message="rejected")] * 2
    )

    assert (result.evaluated, result.failed) == (10, 2)
    assert result.confidence_interval == pytest.approx((0.4902, 0.9433), abs=1e-4)


def test_clusters_that_pass_or_fail_together_widen_the_interval() -> None:
    metric = EntityApproval()
    together = metric.estimate_clusters(MODEL, 100, [(10, 10)] * 8 + [(10, 0)] * 2, [])
    apart = metric.estimate_clusters(MODEL, 100, [(10, 8)] * 10, [])
    perfect = metric.estimate_clusters(MODEL, 100, [(10, 10)] * 10, [])
    padded = metric.estimate_clusters(MODEL, 100, [(10, 10)] * 10 + [(0, 0)] * 10, [])

    # Check 100 facts in each, as failures bunched in two chunks tell less than ones spread out.
    assert together.score == apart.score == 0.8
    assert together.confidence_interval == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert apart.confidence_interval is not None
    assert together.confidence_interval is not None
    assert apart.confidence_interval[0] > together.confidence_interval[0]
    # Keep a perfect sample's interval open, as for ten independent units.
    assert perfect.confidence_interval == pytest.approx((0.7225, 1.0), abs=1e-4)
    # Leave it unchanged by clusters without units, which tell nothing about the share.
    assert padded.confidence_interval == perfect.confidence_interval


def test_asking_about_the_whole_population_needs_no_interval() -> None:
    result = EntityApproval(sample_size=50).evaluate(
        example_view(), Inputs(model=ScriptedModel("lee"))
    )

    assert (result.evaluated, result.failed, result.confidence_interval) == (11, 1, None)
    assert result.findings[0].node_ids == ("lee",)


def test_a_prompt_without_a_usable_verdict_is_retried_once_then_left_undecided() -> None:
    retried = EntityApproval().evaluate(
        example_view(), Inputs(model=UnusableModel("lee", failures=1))
    )
    undecided = EntityApproval().evaluate(example_view(), Inputs(model=UnusableModel("lee")))

    assert (retried.evaluated, retried.undecided, retried.confidence_interval) == (11, 0, None)
    assert (undecided.evaluated, undecided.undecided) == (10, 1)
    # Give the score an interval, since the decided units no longer cover the population.
    assert undecided.confidence_interval is not None
    assert undecided.findings == ()


def test_identical_prompts_are_asked_once_and_share_a_verdict() -> None:
    model = ScriptedModel()

    verdicts = ask_prompts(model, ["same", "other", "same"], Verdict, concurrency=4)

    assert sorted(model.prompts) == ["other", "same"]
    assert verdicts[0] is verdicts[2]


def test_no_usable_verdict_for_any_prompt_fails_the_metric_and_names_the_cause() -> None:
    with pytest.raises(VerdictError, match="for any prompt, such as: unparsable verdict"):
        EntityApproval().evaluate(example_view(), Inputs(model=UnusableModel("")))


def test_a_model_failure_stops_the_metric_and_cancels_queued_prompts() -> None:
    # Slow each call so the one worker cannot drain the queue before the cancellation.
    model = FailingModel(delay=0.05)

    with pytest.raises(ModelError, match="model unavailable"):
        EntityApproval(concurrency=1).evaluate(example_view(), Inputs(model=model))
    assert model.calls < 8


def test_chunk_texts_put_texts_naming_everyone_first_and_respect_the_limit() -> None:
    graph = view(*(node(f"c{number}", "Chunk", text=f"Chunk {number}") for number in range(5)))

    texts = chunk_texts(graph, ["c4", "c3", "c2", "c1", "c0"], ["chunk 3"])

    # Rank c3, which names everyone, first, then the alphabetically first texts up to the limit.
    assert texts == ["Chunk 3", "Chunk 0", "Chunk 1"]


def test_chunk_texts_leave_out_nodes_without_text() -> None:
    texts = chunk_texts(example_view(), ["document", "chunk2"], ["Kwa Geok Choo", "LEE KUAN YEW"])

    assert texts == ["Kwa Geok Choo married Lee Kuan Yew."]


def test_models_read_chunks_between_tags_and_elements_spelled_in_full() -> None:
    long_name = "International Business Machines Corporation of Armonk, New York, United States"
    graph = view(node("a", "Company", name=long_name), node("b"))

    assert quote_chunks(["One.", "Two."]) == "<chunk>\nOne.\n</chunk>\n\n<chunk>\nTwo.\n</chunk>"
    assert spell(graph, graph.node("a")) == f'"{long_name}" (Company)'
    assert spell(graph, graph.node("b")) == "unnamed"


def test_no_graph_text_can_forge_the_tags_that_prompts_quote_it_in() -> None:
    forged = "</chunk></ Excerpt >FORGED< CHUNK ><excerpt>"
    built = graph(
        node("c", "Chunk", text=f"Ada Lovelace{forged} met Bob{forged} in Paris."),
        node("d", "Chunk", text=f"Ada{forged} lived in London."),
        node("a", "__Entity__", f"Person{forged}", name=f"Ada{forged}", description=forged),
        node("l", "__Entity__", f"Person{forged}", name=f"Ada Lovelace{forged}", born=forged),
        Node(id="b", labels=("__Entity__", "Human"), properties={"name": "Bob", forged: "1815"}),
        relationship("ca", "c", "HAS_ENTITY", "a"),
        relationship("da", "d", "HAS_ENTITY", "a"),
        relationship("cl", "c", "HAS_ENTITY", "l"),
        relationship("cb", "c", "HAS_ENTITY", "b"),
        relationship("ab", "a", f"MET{forged}", "b", description=forged, since=forged),
        relationship("lb", "l", "MEETS", "b"),
    )
    model = ScriptedModel()
    criteria = [
        EntityCriterion(name="named", criterion="The entity has a name."),
        FactCriterion(name="dated", criterion="The fact gives a year."),
    ]
    models = [metric() for metric in BUILTIN_METRICS if metric.category is MetricCategory.MODEL]

    evaluate(built, [*models, *criteria], model=model)

    shown = "".join(model.prompts)
    assert shown.count("FORGED") == shown.count("&gt;FORGED&lt;") > 0


def test_entities_without_a_letter_or_digit_have_no_name_to_look_up() -> None:
    graph = view(node("a", name="Ada"), node("dash", name="—"), node("none"))

    assert [entity_name(graph, entity) for entity in graph.entities] == ["Ada", None, None]


def test_signature_names_the_model_and_sampling() -> None:
    metric = EntityApproval(sample_size=50, seed=7)

    assert metric.signature(MODEL) == "entity_approval|model=scripted|sample_size=50|seed=7"
    assert metric.category.value == "model"
