# Python API

Everything on this page is importable from the top-level `kgeval` package, except the
schema types, which are in `kgeval.schema`, and `Reference`, which is in
`kgeval.reference`. KGEval logs through the standard `logging` module, under the
`kgeval` logger.

```python
import kgeval
from neo4j import GraphDatabase

with GraphDatabase.driver("<uri>", auth=("<username>", "<password>")) as driver:
    graph = kgeval.load_neo4j(driver)

report = kgeval.evaluate(
    graph,
    schema=kgeval.load_schema("schema.yaml"),
    ground_truth=kgeval.load_ground_truth("ground_truth.yaml"),
    model="<model>",
)

report["entity_uniqueness"].findings  # each with .message, .subject, and its element IDs
report.passed  # False when a metric misses its threshold or raises an error
```

## Evaluation

::: kgeval.evaluate

::: kgeval.assert_passes

::: kgeval.load_suite

## Reports

::: kgeval.Report

::: kgeval.load_report

::: kgeval.MetricResult

::: kgeval.Finding

::: kgeval.GraphSummary

::: kgeval.compare

::: kgeval.Comparison

::: kgeval.MetricChange

::: kgeval.Trend

## Graphs

::: kgeval.load_neo4j

::: kgeval.load_graph

::: kgeval.save_graph

::: kgeval.Graph

::: kgeval.Node

::: kgeval.Relationship

::: kgeval.GraphView

::: kgeval.Layout

::: kgeval.load_layout

::: kgeval.Role

::: kgeval.PropertyValue

::: kgeval.Point

::: kgeval.Duration

::: kgeval.value_type

## Graph schemas

::: kgeval.load_schema

::: kgeval.infer_schema

::: kgeval.GraphSchema

::: kgeval.schema.NodeType

::: kgeval.schema.RelationshipType

::: kgeval.schema.PropertyType

::: kgeval.schema.Pattern

::: kgeval.schema.Constraint

## Ground truths and questions

::: kgeval.load_ground_truth

::: kgeval.GroundTruth

::: kgeval.load_questions

::: kgeval.draft_questions

::: kgeval.QuestionSet

::: kgeval.Question

::: kgeval.reference.Reference

## Retrievals

::: kgeval.retrieve

::: kgeval.load_retrievals

::: kgeval.Retriever

::: kgeval.Retrievals

## Models

::: kgeval.Model

## Metrics

::: kgeval.Metric

::: kgeval.Inputs

::: kgeval.InputName

::: kgeval.MetricCategory

::: kgeval.ModelMetric

::: kgeval.SampledMetric

::: kgeval.SchemaMetric

::: kgeval.GroundTruthMetric

::: kgeval.RetrievalMetric

::: kgeval.BUILTIN_METRICS

### Intrinsic metrics

::: kgeval.EntityUniqueness
    options: {heading_level: 4, members: false}

::: kgeval.EntityConnectivity
    options: {heading_level: 4, members: false}

::: kgeval.EntityNaming
    options: {heading_level: 4, members: false}

::: kgeval.EntityProvenance
    options: {heading_level: 4, members: false}

::: kgeval.FactUniqueness
    options: {heading_level: 4, members: false}

::: kgeval.FactProvenance
    options: {heading_level: 4, members: false}

::: kgeval.VocabularyUniqueness
    options: {heading_level: 4, members: false}

::: kgeval.PropertyTypeConsistency
    options: {heading_level: 4, members: false}

::: kgeval.EmbeddingConsistency
    options: {heading_level: 4, members: false}

::: kgeval.ExtractionCoverage
    options: {heading_level: 4, members: false}

### Schema metrics

::: kgeval.EntityConformance
    options: {heading_level: 4, members: false}

::: kgeval.FactConformance
    options: {heading_level: 4, members: false}

::: kgeval.SchemaCompleteness
    options: {heading_level: 4, members: false}

::: kgeval.PropertyCompleteness
    options: {heading_level: 4, members: false}

### Reference metrics

::: kgeval.FactPrecision
    options: {heading_level: 4, members: false}

::: kgeval.FactRecall
    options: {heading_level: 4, members: false}

::: kgeval.FactF1
    options: {heading_level: 4, members: false}

::: kgeval.EntityPrecision
    options: {heading_level: 4, members: false}

::: kgeval.EntityRecall
    options: {heading_level: 4, members: false}

::: kgeval.EntityF1
    options: {heading_level: 4, members: false}

::: kgeval.Competency
    options: {heading_level: 4, members: false}

### Model metrics

::: kgeval.EntityResolution
    options: {heading_level: 4, members: false}

::: kgeval.EntityDisambiguation
    options: {heading_level: 4, members: false}

::: kgeval.NodeTypeAccuracy
    options: {heading_level: 4, members: false}

::: kgeval.FactAccuracy
    options: {heading_level: 4, members: false}

::: kgeval.VocabularyResolution
    options: {heading_level: 4, members: false}

::: kgeval.ExtractionCompleteness
    options: {heading_level: 4, members: false}

### Criteria

::: kgeval.CriterionMetric
    options: {heading_level: 4, members: false}

::: kgeval.EntityCriterion
    options: {heading_level: 4, members: false}

::: kgeval.FactCriterion
    options: {heading_level: 4, members: false}

### Retrieval metrics

::: kgeval.RetrievalRecall
    options: {heading_level: 4, members: false}

::: kgeval.RetrievalPrecision
    options: {heading_level: 4, members: false}

## Errors

::: kgeval.KGEvalError

::: kgeval.SourceError

::: kgeval.InputError

::: kgeval.ModelError

::: kgeval.VerdictError
