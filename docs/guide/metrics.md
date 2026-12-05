# Metrics

KGEval has 29 metrics in five categories. It runs every metric whose inputs you give,
or the metrics you choose with `--metric` or a [suite](#suites). Run `kgeval metrics` to
list them all with the inputs each needs. Each metric name below links to its full
definition in the [Python API reference](../reference/api.md), and its units are the
[graph roles](graphs.md#graph-layout) that KGEval gives nodes and relationships. To
check a quality that no built-in metric covers, write a
[custom metric](custom-metrics.md).

## Scores

A metric checks each unit of its population, such as each entity or each fact, and
scores the share that pass:

```text
score = (evaluated - failed) / evaluated
```

The retrieval metrics instead score the mean of each question's share, so that every
question counts equally. A score of 1.0 is perfect. A metric with nothing to evaluate is
skipped, with the reason, instead of scored.

A threshold is a metric's minimum passing score, from 0 to 1, set with `--threshold`, in
a [suite](#suites), or as the metric's `threshold` in Python. A metric with a threshold
passes if its score is at or above it, and fails if it scores lower or is skipped. A
metric that raises an error fails, with or without a threshold. When a metric fails,
`kgeval run` exits with status 1.

Reports show a score as a percentage with one decimal, or with more when one decimal
would round it onto 0%, 100%, or its threshold, such as 99.995% for a score just below 1.

## Suites

A suite lists the metrics to run and their settings, in a YAML or JSON file. With a
suite, KGEval runs exactly the metrics the suite lists, in that order. A suite can also
define [criteria](custom-metrics.md#check-a-criterion), metrics of your own in one
sentence.

```yaml title="suite.yaml"
entity_uniqueness:
  threshold: 0.95
fact_provenance:
fact_accuracy:
  threshold: 0.9
  sample_size: 200
```

=== "CLI"

    ```console
    kgeval run --model <model> --suite suite.yaml
    ```

=== "Python"

    ```python
    metrics = kgeval.load_suite("suite.yaml")
    report = kgeval.evaluate(graph, metrics, model="<model>")
    ```

A suite holds no inputs, such as a graph schema or a model. They come from the command
line, or from the arguments of [`evaluate`][kgeval.evaluate], so one suite serves every
graph and model. A suite that lists a metric whose input is not given, such as
`fact_accuracy` without a model, is rejected before any metric runs. To run only some
metrics of a suite, name them with `--metric`.

### Settings

A metric takes its parameters as settings. A metric without settings needs only its
name, as in `fact_provenance:`.

| Setting       | Applies to            | Description                                                    |
| ------------- | --------------------- | -------------------------------------------------------------- |
| `threshold`   | Every metric          | The minimum passing score, from 0 to 1.                        |
| `sample_size` | Sampled model metrics | The most units the metric checks.                              |
| `seed`        | Sampled model metrics | The seed that selects which units are sampled.                 |
| `concurrency` | Model metrics         | How many requests to the model run at once.                    |
| `k`           | Retrieval metrics     | How many top-ranked element IDs of each retrieval to evaluate. |

The sampled model metrics are the [model metrics](#model-metrics) other than
`vocabulary_resolution`. A setting in the suite takes precedence over `--sample-size`,
`--seed`, and `--top-k`, and `--threshold` takes precedence over the suite.

## Intrinsic metrics

These need only the graph.

| Metric                                                        | Unit                 | Passes when                                                                                                                                              |
| ------------------------------------------------------------- | -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`entity_uniqueness`][kgeval.EntityUniqueness]                | entities with a name | it is not a redundant copy of an entity with the same normalized name                                                                                    |
| [`entity_connectivity`][kgeval.EntityConnectivity]            | entities             | it is in at least one fact with another entity                                                                                                           |
| [`entity_naming`][kgeval.EntityNaming]                        | entities             | it has a name that is neither a pronoun, such as "He", nor a bare value, such as "1923"                                                                  |
| [`entity_provenance`][kgeval.EntityProvenance]                | entities             | it is grounded in at least one chunk                                                                                                                     |
| [`fact_uniqueness`][kgeval.FactUniqueness]                    | facts                | it is not a redundant copy of a fact with the same source, relationship type, and target, or the reverse under a mirroring type, whatever its properties |
| [`fact_provenance`][kgeval.FactProvenance]                    | facts                | its source and target are grounded in a common chunk                                                                                                     |
| [`vocabulary_uniqueness`][kgeval.VocabularyUniqueness]        | vocabulary terms     | it is not a spelling variant of a more common term, as `bornIn` is of `BORN_IN`                                                                          |
| [`property_type_consistency`][kgeval.PropertyTypeConsistency] | property values      | it has the most common type among values of the same property on the same node types or relationship type                                                |
| [`embedding_consistency`][kgeval.EmbeddingConsistency]        | expected embeddings  | the element holds each embedding that at least half of its group holds, with the dimension most of them have                                             |
| [`extraction_coverage`][kgeval.ExtractionCoverage]            | chunks               | at least one entity is grounded in it                                                                                                                    |

Of a group of n entities or facts that duplicate each other, one passes and the other
n - 1 fail as redundant copies.

## Schema metrics

These need a [graph schema](inputs.md#graph-schema), passed with `--schema`.

| Metric                                                 | Unit                        | Passes when                                                                         |
| ------------------------------------------------------ | --------------------------- | ----------------------------------------------------------------------------------- |
| [`entity_conformance`][kgeval.EntityConformance]       | entities                    | its node types, properties, and constraints conform to the schema                   |
| [`fact_conformance`][kgeval.FactConformance]           | facts                       | its type, pattern, properties, constraints, and `max_targets` conform to the schema |
| [`schema_completeness`][kgeval.SchemaCompleteness]     | declared types and patterns | the graph uses it                                                                   |
| [`property_completeness`][kgeval.PropertyCompleteness] | declared properties         | the entity or fact holds it                                                         |

## Reference metrics

These need a [ground truth](inputs.md#ground-truth), passed with `--ground-truth`, or
[test questions](inputs.md#test-questions), passed with `--questions`.

| Metric                                       | Unit                  | Passes when                                                    |
| -------------------------------------------- | --------------------- | -------------------------------------------------------------- |
| [`fact_precision`][kgeval.FactPrecision]     | distinct facts        | the ground truth has it                                        |
| [`fact_recall`][kgeval.FactRecall]           | ground truth facts    | the graph has it                                               |
| [`entity_precision`][kgeval.EntityPrecision] | distinct entities     | the ground truth has it                                        |
| [`entity_recall`][kgeval.EntityRecall]       | ground truth entities | the graph has it                                               |
| [`competency`][kgeval.Competency]            | test questions        | the graph has every supporting fact and entity of the question |

[`fact_f1`][kgeval.FactF1] and [`entity_f1`][kgeval.EntityF1] are the harmonic means of
the matching precision and recall. The ground truth entities are the sources and targets
of the ground truth facts.

## Model metrics

These need a [model](models.md), passed with `--model`. All but `vocabulary_resolution`
check a reproducible sample, so their scores come with a 95% confidence interval when
the checked units are fewer than the population.

| Metric                                                     | Unit                                                              | Passes when                                                                                                                                      |
| ---------------------------------------------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`entity_resolution`][kgeval.EntityResolution]             | entities with a name                                              | no other entity is the same thing, such as "IBM" and "International Business Machines"                                                           |
| [`entity_disambiguation`][kgeval.EntityDisambiguation]     | entities with a name in two or more chunks with text              | it stands for one thing in all its chunks, not several things that share a name                                                                  |
| [`node_type_accuracy`][kgeval.NodeTypeAccuracy]            | entities with a name, a node type, and a chunk with text          | its chunks support its node types                                                                                                                |
| [`fact_accuracy`][kgeval.FactAccuracy]                     | facts between entities with a name, grounded in a chunk with text | the chunks its entities share support it, in its direction                                                                                       |
| [`vocabulary_resolution`][kgeval.VocabularyResolution]     | distinct vocabulary terms                                         | the graph uses no more common term for the same thing, as it may use `EMPLOYED_BY` for what `WORKS_AT` says; spelling variants count as one term |
| [`extraction_completeness`][kgeval.ExtractionCompleteness] | facts stated in chunks                                            | the graph has a fact between its two entities grounded in the chunk, one for each fact the chunk states between them                             |

`extraction_completeness` has the model read each sampled chunk without the graph, so
every build of the graph from the same chunks is checked on the same facts. With a
[graph schema](inputs.md#graph-schema) that allows only the relationship types it
declares, it checks only facts of those types. A fact of any type between the two
entities counts, since `fact_accuracy` checks whether it is right.

## Retrieval metrics

These need [test questions](inputs.md#test-questions) and
[retrievals](inputs.md#retrievals), passed with `--questions` and `--retrievals`. In
Python, [`retrieve`][kgeval.retrieve] builds the retrievals by calling your retriever
with each question.

| Metric                                             | Unit                                       | Passes when                    |
| -------------------------------------------------- | ------------------------------------------ | ------------------------------ |
| [`retrieval_recall`][kgeval.RetrievalRecall]       | supporting facts and entities in the graph | the retriever returned it      |
| [`retrieval_precision`][kgeval.RetrievalPrecision] | retrieved entities, facts, and chunks      | the question's answer needs it |

A supporting fact counts as retrieved when its relationship was retrieved, or a chunk
that grounds it, but not when only its two entities were. Retrievers that return chunks
are therefore evaluated as well as those that return graph elements. With `--top-k`,
only the top-ranked element IDs of each retrieval count, as in recall and precision
at k.

## Graph gaps and retrieval misses

When an answer is wrong, the fault lies either with the graph, which lacks a fact, or
with the retriever, which missed one. Test questions list the facts each answer
needs, so KGEval can tell which:

| `competency` | `retrieval_recall`              | Fix                                                  |
| ------------ | ------------------------------- | ---------------------------------------------------- |
| fails        | does not count the missing fact | The graph, since extraction missed the fact.         |
| passes       | fails                           | The retriever, since it missed a fact the graph has. |

`retrieval_recall` evaluates only the supporting facts that the graph has, so the
retriever is never blamed for a gap in the graph.

## References

The metric names follow the established terms of their fields.

| Concept                               | Source                                                                                                                                         |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Uniqueness and consistency            | DAMA UK, *The Six Primary Dimensions for Data Quality Assessment*, 2013                                                                        |
| Conformance                           | W3C, *Shapes Constraint Language (SHACL)*, 2017; Mihindukulasooriya et al., *Text2KGBench*, ISWC 2023                                          |
| Schema and property completeness      | Zaveri et al., *Quality Assessment for Linked Data: A Survey*, Semantic Web Journal, 2016                                                      |
| Terms compared by their usage         | Galárraga et al., *Canonicalizing Open Knowledge Bases*, CIKM 2014                                                                             |
| Accuracy from an annotated sample     | Gao et al., *Efficient Knowledge Graph Accuracy Evaluation*, VLDB 2019                                                                         |
| Change between sampled scores         | Newcombe, *Interval Estimation for the Difference Between Independent Proportions: Comparison of Eleven Methods*, Statistics in Medicine, 1998 |
| Provenance                            | W3C, *PROV-O: The PROV Ontology*, 2013                                                                                                         |
| Test questions (competency questions) | Grüninger and Fox, *Methodology for the Design and Evaluation of Ontologies*, 1995                                                             |
| Supporting facts                      | Yang et al., *HotpotQA*, EMNLP 2018                                                                                                            |
