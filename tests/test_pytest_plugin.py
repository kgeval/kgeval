"""Test the pytest plugin that saves the results of assert_passes as a report."""

import pytest

from kgeval.errors import InputError
from kgeval.evaluation import evaluate
from kgeval.metrics import EntityNaming, FactAccuracy
from kgeval.pytest_plugin import _merge
from kgeval.report import Report
from tests.doubles import ScriptedModel
from tests.factories import example_graph

pytest_plugins = ["pytester"]


def test_the_report_lists_each_metric_once_in_name_order_at_its_strictest_threshold(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(
        """
        import kgeval
        from tests.factories import example_graph

        def test_uniqueness_leniently():
            kgeval.assert_passes(example_graph(), [kgeval.EntityUniqueness(threshold=0.5)])

        def test_naming():
            kgeval.assert_passes(example_graph(), [kgeval.EntityNaming(threshold=0.8)])

        def test_uniqueness():
            kgeval.assert_passes(example_graph(), [kgeval.EntityUniqueness(threshold=0.95)])
        """
    )

    result = pytester.runpytest("--kgeval-report", "scores.json")

    result.assert_outcomes(passed=2, failed=1)
    result.stdout.fnmatch_lines(["*KGEval report written to *scores.json*"])
    report = Report.model_validate_json((pytester.path / "scores.json").read_text("utf-8"))
    assert [result.metric for result in report.results] == ["entity_naming", "entity_uniqueness"]
    assert report["entity_uniqueness"].threshold == 0.95
    assert not report.passed


def test_pytest_fails_without_a_report_when_tests_evaluate_different_graphs(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(
        """
        import kgeval
        from tests.factories import example_graph, graph, node

        def test_example():
            kgeval.assert_passes(example_graph(), [kgeval.EntityNaming(threshold=0.5)])

        def test_another_graph():
            ada = graph(node("ada", "Person", name="Ada"))
            kgeval.assert_passes(ada, [kgeval.EntityNaming(threshold=0.5)])
        """
    )

    result = pytester.runpytest("--kgeval-report", "scores.json")

    result.assert_outcomes(passed=2)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(["*cannot write the KGEval report*the tests evaluated several*"])
    assert not (pytester.path / "scores.json").exists()


def test_a_report_has_one_result_per_metric() -> None:
    report = evaluate(example_graph(), [EntityNaming()])
    changed = report.results[0].model_copy(update={"signature": "entity_naming|changed"})

    with pytest.raises(InputError, match="checked entity_naming with different parameters"):
        _merge([report, report.model_copy(update={"results": (changed,)})])


def test_the_report_adds_up_the_model_cost_of_the_tests_with_model_metrics() -> None:
    priced = evaluate(example_graph(), [FactAccuracy()], model=ScriptedModel()).model_copy(
        update={"model_cost": 0.25}
    )
    unpriced = priced.model_copy(update={"model_cost": None})
    plain = evaluate(example_graph(), [EntityNaming()])

    assert _merge([priced, plain, priced]).model_cost == 0.5
    assert _merge([priced, unpriced]).model_cost is None


def test_the_report_keeps_a_failing_result_over_a_passing_one_with_a_higher_threshold() -> None:
    # Score the metric differently in each test, as a model's varying verdicts can.
    report = evaluate(example_graph(), [EntityNaming()])
    [result] = report.results
    failing = result.model_copy(
        update={"evaluated": 10, "failed": 6, "score": 0.4, "threshold": 0.5}
    )
    passing = result.model_copy(
        update={"evaluated": 20, "failed": 1, "score": 0.95, "threshold": 0.9}
    )

    merged = _merge([report.model_copy(update={"results": (item,)}) for item in (failing, passing)])

    assert merged["entity_naming"] == failing
    assert not merged.passed
