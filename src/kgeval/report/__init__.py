"""Provide the reports of evaluations and their comparisons."""

from kgeval.report.comparison import Comparison, MetricChange, Trend, compare
from kgeval.report.markdown import DEFAULT_MAX_FINDINGS
from kgeval.report.model import REPORT_FORMAT, GraphSummary, Report, load_report

__all__ = [
    "DEFAULT_MAX_FINDINGS",
    "REPORT_FORMAT",
    "Comparison",
    "GraphSummary",
    "MetricChange",
    "Report",
    "Trend",
    "compare",
    "load_report",
]
