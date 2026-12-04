# KGEval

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
- Neo4j 5.10+ or Aura, or a [graph snapshot](guide/configuration.md#snapshots)

## Installation

```console
pip install kgeval
```

## Next steps

The [quickstart](quickstart.md) evaluates a graph and reads the report, and the
[metrics guide](guide/metrics.md) describes what each metric checks and what it needs.
For a complete walkthrough on a graph with one planted defect for every metric, see the
[example notebook](https://github.com/kgeval/kgeval/blob/main/examples/singapore/evaluate.ipynb).
