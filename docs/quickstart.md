# Quickstart

This page evaluates a knowledge graph in Neo4j, walks through the report, and shows how
to give KGEval more inputs.

## Evaluate a graph

KGEval reads the whole graph into memory through a read-only session and evaluates
that snapshot.

=== "CLI"

    ```console
    kgeval run
    ```

    KGEval prompts for the connection, or reads it from `NEO4J_URI`, `NEO4J_USERNAME`,
    and `NEO4J_PASSWORD`.

=== "Python"

    ```python
    import kgeval
    from neo4j import GraphDatabase

    with GraphDatabase.driver("<uri>", auth=("<username>", "<password>")) as driver:
        graph = kgeval.load_neo4j(driver)

    report = kgeval.evaluate(graph)
    print(report.to_markdown())
    ```

    In a notebook, a report renders itself as Markdown.

With no other inputs, KGEval runs the ten intrinsic metrics, which need only the graph.

## Read the report

The examples below come from the
[example notebook](https://github.com/kgeval/kgeval/blob/main/examples/singapore/evaluate.ipynb),
with element IDs shortened.

### Summary

The report opens with the size of the graph and how KGEval read it:

```text
- Graph: 19 nodes (11 entities, 7 lexical nodes, 1 community node, 0 other nodes) and 40 relationships (11 facts, 14 provenance relationships)
- Layout: lexical_labels=Chunk, Document; community_labels=__Community__; base_labels=__Entity__; name_keys=name, title, id; text_keys=text, content; description_keys=fact, description, summary
- Reproduce with KGEval 0.2.0 on graph `sha256:e6b5…aa48`
```

If the counts look wrong, check the layout first. KGEval detects it from the graph's
labels, and [Graphs](guide/graphs.md#graph-layout) explains how to
change it.

### Scores

Each metric gets one row:

| Metric              | Score |                      Failed | Threshold | Result |
| ------------------- | ----: | --------------------------: | --------: | ------ |
| entity_uniqueness   | 90.0% | 1 / 10 entities with a name |         — |        |
| entity_naming       | 81.8% |             2 / 11 entities |         — |        |
| extraction_coverage | 80.0% |                1 / 5 chunks |         — |        |

- **Score** is the share of units that pass, so 100% is perfect.
- **Failed** counts the units that failed out of those evaluated, in the metric's own
  unit.
- **Threshold** and **Result** are filled in for metrics with a threshold, set with
  [`--threshold`](reference/cli.md#kgeval-run).

A metric with nothing to evaluate is skipped and shows the reason instead of a score.
For example, the provenance metrics skip a graph without chunks.

### Findings

Each finding describes one defect and lists the elements involved:

```text
### entity_uniqueness: 1 of 10 entities with a name failed

- 2 entities share the normalized name 'lee kuan yew': "Lee Kuan Yew" (Person), "lee kuan yew" (Person)
  - nodes: `4:652c…:4`, `4:652c…:9`
```

To inspect those nodes in Neo4j Browser:

```cypher
MATCH (n) WHERE elementId(n) IN ['4:652c…:4', '4:652c…:9'] RETURN n
```

The Markdown report lists up to 10 findings per metric, and `--max-findings` changes
that limit. The JSON report and the Python `Report` hold all of them.

## Give more inputs

KGEval runs every metric whose inputs you give. Besides the graph, metrics use a graph
schema, a ground truth, test questions, retrievals, and a model:

```console
kgeval run --schema schema.yaml --ground-truth ground_truth.yaml --questions questions.yaml
```

[Inputs](guide/inputs.md) describes each input and the metrics that use it, and
[Models](guide/models.md) covers choosing a model. Instead of writing test questions,
[draft them](guide/inputs.md#draft-test-questions) from the graph's chunks with
`kgeval draft-questions`. To choose which metrics run, name them with `--metric` or list
them in a [suite](guide/metrics.md#suites).

## Try the example

The [example notebook](https://github.com/kgeval/kgeval/blob/main/examples/singapore/evaluate.ipynb)
evaluates a small graph with one defect planted for every metric, and walks through
each category of metrics. To evaluate the same graph
without a database, download its
[snapshot](https://raw.githubusercontent.com/kgeval/kgeval/main/examples/singapore/graph.json)
and run:

```console
kgeval run --graph graph.json
```
