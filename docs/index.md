# KGEval

KGEval is an evaluation framework for knowledge graphs.

## Features

- Score your knowledge graph on 29 built-in metrics
- Trace every defect to the nodes and relationships involved
- See whether a [pipeline change](guide/comparing.md) made the graph better or worse
- Catch quality regressions in [CI](guide/testing.md)
- Tell whether a wrong answer comes from the [graph or the retriever](guide/metrics.md#graph-gaps-and-retrieval-misses)
- Add your own [metrics](guide/custom-metrics.md) in one sentence

## Requirements

- Python 3.11+
- Neo4j 5.10+ or Aura, or a [graph snapshot](guide/graphs.md#snapshots)

## Installation

```console
pip install kgeval
```

## Next steps

The [quickstart](quickstart.md) evaluates a graph and reads the report, and the
[metrics guide](guide/metrics.md) describes what each metric checks and what it needs.
For a complete walkthrough on a graph with one planted defect for every metric, see the
[example notebook](https://github.com/kgeval/kgeval/blob/main/examples/singapore/evaluate.ipynb).
