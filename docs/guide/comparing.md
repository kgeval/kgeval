# Comparing builds

To see whether a change to how a graph is built helped, compare a report of each build.
For example, the change can be to the chunk size, the extraction prompt, or the schema.
Build both graphs from the same documents, so that the comparison measures the pipeline
rather than the corpus.

## Compare two builds

Describe each run with `--metadata`, write its report as JSON, and compare the two:

=== "CLI"

    ```console
    kgeval run --metadata chunk_size=512 --format json -o base.json
    # Rebuild the graph with the change under test.
    kgeval run --metadata chunk_size=1024 --format json -o head.json
    kgeval compare base.json head.json
    ```

=== "Python"

    ```python
    base = kgeval.evaluate(base_graph, metadata={"chunk_size": "512"})
    head = kgeval.evaluate(head_graph, metadata={"chunk_size": "1024"})
    comparison = kgeval.compare(base, head)
    ```

Run both with the same inputs and options, so that each metric is scored the same way
in both reports. A metric whose parameters differ, such as one scored against another
ground truth, is marked "parameters changed, so not compared", since its scores measure
different things. The comparison also warns when the reports come from different KGEval
versions or read their graphs with different layouts.

To compare the scores of pytest runs, see
[Testing with pytest](testing.md#compare-test-runs).

## Read the comparison

The comparison opens with its outcome, REGRESSED or NO REGRESSION, and the graph of each
run. A summary of how the scores moved and the metadata that differs between the two runs
follows:

```text
**REGRESSED**

- Base: KGEval 0.2.0 on graph `sha256:e6b5…aa48`, with 11 entities and 11 facts
- Head: KGEval 0.2.0 on graph `sha256:3f1d…07c2`, with 12 entities and 13 facts

## Summary

Scores: 9 improved, 2 worsened, 16 unchanged, 1 inconclusive

| Metadata | Base | Head |
| --- | --- | --- |
| chunk_size | 512 | 1024 |
```

Then each metric gets one row:

| Metric        |         Base |         Head |                               Change | New | Resolved | Note                                    |
| ------------- | -----------: | -----------: | -----------------------------------: | --: | -------: | --------------------------------------- |
| fact_accuracy | 88.0% of 100 | 85.0% of 100 | -3.0 pp (95% CI -12.7 pp to +6.7 pp) |   — |        — | inconclusive; findings are not compared |

- **Base** and **Head** show each score with the number of units it counts.
- **Change** is in percentage points. For a sampled score, it includes a 95% interval.
- **New** and **Resolved** count the findings that only the head or only the base has.
  Findings are matched by subject, which names the unit at fault by content, such as an
  entity's name and node types. A finding whose details change, such as a group of
  duplicates that grows, keeps its subject.

The outcome is REGRESSED when the head scores a metric worse than the base, by more than
sampling noise and `--max-drop`, or no longer scores a metric that the base scored. For a
metric whose findings are compared, a lower score is a regression only when the head
also has a new finding or more failed units. A score that drops only because the
population shrank, as when duplicates that passed are removed, is therefore no
regression. Neither are new findings without a lower score, since a rebuild fixes some
defects as it adds others.

Rebuilding a graph with an LLM moves its scores a little even when nothing changed, so
give such comparisons an allowed drop, such as `--max-drop 0.01`. See
[`kgeval compare`](../reference/cli.md#kgeval-compare).

## Choose which metrics to trust

Not all metrics compare the same way across builds:

- **Metrics over fixed inputs compare like for like.** Test questions and ground truth
  facts are the same in both builds, and so are chunks, as long as both builds split
  the documents the same way. Start with `competency`, `retrieval_recall`,
  `fact_recall`, `entity_recall`, `extraction_coverage`, and `extraction_completeness`.
- **Metrics over extracted entities and facts need context.** Each build extracts its
  own, so a score such as `fact_accuracy` or `fact_precision` counts a different
  population in each. A build can raise precision by extracting less, so read precision
  together with recall, and check the unit counts.
- **New and resolved findings mostly reflect churn when the extraction changes**,
  because a different build names and connects things differently. They are precise
  for a rebuild with the same pipeline, and for metrics over fixed inputs.
- **Of the model metrics, only `extraction_completeness` has its findings compared**,
  since the others check a sample of what each build extracted. Run both builds with the
  same [verdict cache](models.md#caching), so that the model lists the same facts for
  each chunk.

## Account for sampling noise

Sampled metrics score a sample, so two builds can differ by chance alone. For each
sampled score, the comparison shows a 95% interval for the change, and marks the change
**inconclusive** when that interval includes zero; an inconclusive change is no
regression. Deterministic scores have no sampling noise, so any change in them is real.

To detect smaller differences, check larger samples with
[`--sample-size`](models.md#sampling). Keep `--seed` the same in both runs. KGEval picks
samples by content, so both builds then check the units they have in common.
