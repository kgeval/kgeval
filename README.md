# KGEval

[![PyPI](https://img.shields.io/pypi/v/kgeval)](https://pypi.org/project/kgeval/)
[![Python](https://img.shields.io/pypi/pyversions/kgeval)](https://pypi.org/project/kgeval/)
[![CI](https://github.com/kgeval/kgeval/actions/workflows/ci.yml/badge.svg)](https://github.com/kgeval/kgeval/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/kgeval/kgeval)](https://github.com/kgeval/kgeval/blob/main/LICENSE)

KGEval is an evaluation framework for knowledge graphs.

KGEval works like a test suite for your knowledge graph. Each metric scores the graph
and reports every failure with the nodes and relationships involved. Use the scores to
compare changes to how you build the graph, and run KGEval in CI to catch quality
regressions.

## Features

- Score a graph on 29 built-in metrics
- Define custom metrics in one sentence
- Trace every finding to the nodes and relationships involved
- Compare evaluation runs over time
- Unit test graph quality with pytest

## Requirements

- Python 3.11+
- Neo4j 5.10+ or Aura, or a [graph snapshot](https://kgeval.github.io/kgeval/guide/configuration/#snapshots)

## Installation

```console
pip install kgeval
```

## Usage

### CLI

```console
kgeval run --model openai/gpt-5-mini
```

### Python

```python
import kgeval
from neo4j import GraphDatabase

with GraphDatabase.driver("<uri>", auth=("<username>", "<password>")) as driver:
    graph = kgeval.load_neo4j(driver)

report = kgeval.evaluate(graph, model="openai/gpt-5-mini")
print(report.to_markdown())
```

### pytest

```python
import kgeval
from neo4j import GraphDatabase


def test_facts_are_accurate():
    with GraphDatabase.driver("<uri>", auth=("<username>", "<password>")) as driver:
        graph = kgeval.load_neo4j(driver)

    kgeval.assert_passes(graph, [kgeval.FactAccuracy(threshold=0.9)], model="openai/gpt-5-mini")
```

## Key metrics

| Metric                    | Detects                |
| ------------------------- | ---------------------- |
| `fact_accuracy`           | Unsupported facts      |
| `extraction_completeness` | Missed facts           |
| `entity_resolution`       | Duplicate entities     |
| `fact_conformance`        | Off-schema facts       |
| `competency`              | Unanswerable questions |
| `retrieval_recall`        | Retriever misses       |

See the [metrics guide](https://kgeval.github.io/kgeval/guide/metrics/) for the full list.

## Documentation

For the full guide, see the [documentation](https://kgeval.github.io/kgeval/). For a
complete walkthrough, see the [example notebook](https://github.com/kgeval/kgeval/blob/main/examples/singapore/evaluate.ipynb).
