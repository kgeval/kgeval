"""Implement the fact uniqueness metric."""

from __future__ import annotations

from collections import defaultdict
from typing import ClassVar

from kgeval.graph.model import Relationship
from kgeval.graph.view import GraphView
from kgeval.metrics.base import Finding, Inputs, Metric, MetricCategory, MetricResult

__all__ = ["FactUniqueness"]


class FactUniqueness(Metric):
    """Measure the share of facts that are distinct, counting repeated facts once.

    Facts repeat each other when they share source node, relationship type, and target
    node, as ``GraphView.relationship_type`` reads the type, whatever their properties.
    A fact also repeats its reverse when its relationship type mirrors another type, or
    itself: every fact of either type has its reverse under the other, as when each
    ``PARENT_OF`` fact is also stored as ``CHILD_OF``. ``failed`` counts redundant
    copies, so n repeats of a fact add n - 1.
    """

    name: ClassVar[str] = "fact_uniqueness"
    category: ClassVar[MetricCategory] = MetricCategory.INTRINSIC
    unit: ClassVar[str] = "facts"

    def evaluate(self, graph: GraphView, inputs: Inputs) -> MetricResult:
        """Group the facts that repeat each other and report every group of two or more.

        Args:
            graph: The graph to evaluate.
            inputs: The inputs the metric is evaluated with.

        Returns:
            The metric's result.
        """
        mirrors = _mirrors(graph)
        groups: defaultdict[tuple[str, str, str], list[Relationship]] = defaultdict(list)
        for fact in graph.facts:
            groups[_key(graph, fact, mirrors)].append(fact)
        duplicates = [(key, group) for key, group in groups.items() if len(group) > 1]
        findings = []
        for key, group in duplicates:
            # Describe the group by a fact stored as its key, so the subject is stable.
            first = next(fact for fact in group if _triple(graph, fact) == key)
            message = f"{len(group)} facts repeat {graph.describe(first)}"
            if reversed_count := sum(fact.source_id != first.source_id for fact in group):
                message += f", {reversed_count} in reverse"
            findings.append(Finding.about(group, message, subject=graph.subject(first)))
        failed = sum(len(group) - 1 for _, group in duplicates)
        return self.result(inputs, len(graph.facts), failed, findings)


def _triple(graph: GraphView, fact: Relationship) -> tuple[str, str, str]:
    return fact.source_id, graph.relationship_type(fact), fact.target_id


def _key(graph: GraphView, fact: Relationship, mirrors: dict[str, str]) -> tuple[str, str, str]:
    source, kind, target = _triple(graph, fact)
    other = mirrors.get(kind)
    if other is None or source == target:
        return source, kind, target
    # Key each mirrored pair by one orientation: the lesser type, then the lesser source.
    if (kind, source) <= (other, target):
        return source, kind, target
    return target, other, source


def _mirrors(graph: GraphView) -> dict[str, str]:
    links: defaultdict[str, set[tuple[str, str]]] = defaultdict(set)
    for fact in graph.facts:
        # Leave self-loops out, since each is its own reverse.
        if fact.source_id != fact.target_id:
            links[graph.relationship_type(fact)].add((fact.source_id, fact.target_id))
    kinds: defaultdict[frozenset[tuple[str, str]], list[str]] = defaultdict(list)
    for kind, pairs in links.items():
        kinds[frozenset(pairs)].append(kind)
    matches = {
        kind: found
        for kind, pairs in links.items()
        if len(found := kinds.get(frozenset((target, source) for source, target in pairs), [])) == 1
    }
    # Pair types only both ways, so that two types with the same facts never chain.
    return {kind: found[0] for kind, found in matches.items() if matches.get(found[0]) == [kind]}
