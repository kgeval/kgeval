# KGEval

[![PyPI](https://img.shields.io/pypi/v/kgeval)](https://pypi.org/project/kgeval/)
[![Python](https://img.shields.io/pypi/pyversions/kgeval)](https://pypi.org/project/kgeval/)
[![License](https://img.shields.io/github/license/kgeval/kgeval)](https://github.com/kgeval/kgeval/blob/main/LICENSE)
[![CI](https://github.com/kgeval/kgeval/actions/workflows/ci.yml/badge.svg)](https://github.com/kgeval/kgeval/actions/workflows/ci.yml)
[![Docs](https://github.com/kgeval/kgeval/actions/workflows/docs.yml/badge.svg)](https://kgeval.github.io/kgeval/)

KGEval is an evaluation framework for knowledge graphs.

## Features

- Score your knowledge graph on 29 built-in metrics
- Trace every defect to the nodes and relationships involved
- See whether a [pipeline change](https://kgeval.github.io/kgeval/guide/comparing/) made the graph better or worse
- Catch quality regressions in [CI](https://kgeval.github.io/kgeval/guide/testing/)
- Tell whether a wrong answer comes from the [graph or the retriever](https://kgeval.github.io/kgeval/guide/metrics/#graph-gaps-and-retrieval-misses)
- Add your own [metrics](https://kgeval.github.io/kgeval/guide/custom-metrics/) in one sentence

## Requirements

- Python 3.11+
- Neo4j 5.10+ or Aura, or a [graph snapshot](https://kgeval.github.io/kgeval/guide/graphs/#snapshots)

## Installation

```console
pip install kgeval
```

## Usage

```console
export NEO4J_URI=<uri>
export NEO4J_USERNAME=<username>
export NEO4J_PASSWORD=<password>
```

### CLI

```console
kgeval run --model <model>
```

### Python

```python
import kgeval

graph = kgeval.load_neo4j()
report = kgeval.evaluate(graph, model="<model>")
print(report.to_markdown())
```

### pytest

```python
import kgeval


def test_facts_are_accurate():
    graph = kgeval.load_neo4j()
    kgeval.assert_passes(graph, [kgeval.FactAccuracy(threshold=0.9)], model="<model>")
```

## Integrations

KGEval works with graphs built from:

- Graphiti
- LangChain
- LlamaIndex
- neo4j-graphrag
- Neo4j LLM Graph Builder
- [Any other builder](https://kgeval.github.io/kgeval/guide/graphs/#custom-layout)

KGEval works with models, via [LiteLLM](https://docs.litellm.ai/), from:

- Provider APIs, such as OpenAI, Anthropic, and Google Gemini
- Cloud platforms, such as Amazon Bedrock, Azure OpenAI, and Google Vertex AI
- Gateways, such as OpenRouter and LiteLLM Proxy
- Local servers, such as Ollama and vLLM
- Any OpenAI-compatible endpoint

## Metrics

<details>
<summary><b>Entities</b>: 11 metrics</summary>

- [`entity_uniqueness`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityUniqueness) — entities whose name differs from another's only in case, accents, punctuation, or spacing
- [`entity_resolution`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityResolution) — entities that duplicate another entity under a different name
- [`entity_disambiguation`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityDisambiguation) — entities that merge different things that share a name
- [`entity_naming`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityNaming) — entities with no name, or named by a pronoun or a bare value
- [`node_type_accuracy`](https://kgeval.github.io/kgeval/reference/api/#kgeval.NodeTypeAccuracy) — entities whose node type their chunks do not support
- [`entity_connectivity`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityConnectivity) — entities with no fact linking them to another entity
- [`entity_provenance`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityProvenance) — entities not grounded in any chunk
- [`entity_conformance`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityConformance) — entities that break the graph schema
- [`entity_precision`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityPrecision) — entities missing from the ground truth
- [`entity_recall`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityRecall) — ground truth entities missing from the graph
- [`entity_f1`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EntityF1) — entities in the graph or the ground truth, but not both

</details>

<details>
<summary><b>Facts</b>: 7 metrics</summary>

- [`fact_uniqueness`](https://kgeval.github.io/kgeval/reference/api/#kgeval.FactUniqueness) — facts that repeat another fact
- [`fact_accuracy`](https://kgeval.github.io/kgeval/reference/api/#kgeval.FactAccuracy) — facts that their chunks do not support
- [`fact_provenance`](https://kgeval.github.io/kgeval/reference/api/#kgeval.FactProvenance) — facts whose entities share no chunk
- [`fact_conformance`](https://kgeval.github.io/kgeval/reference/api/#kgeval.FactConformance) — facts that break the graph schema
- [`fact_precision`](https://kgeval.github.io/kgeval/reference/api/#kgeval.FactPrecision) — facts missing from the ground truth
- [`fact_recall`](https://kgeval.github.io/kgeval/reference/api/#kgeval.FactRecall) — ground truth facts missing from the graph
- [`fact_f1`](https://kgeval.github.io/kgeval/reference/api/#kgeval.FactF1) — facts in the graph or the ground truth, but not both

</details>

<details>
<summary><b>Vocabulary</b>: 3 metrics</summary>

- [`vocabulary_uniqueness`](https://kgeval.github.io/kgeval/reference/api/#kgeval.VocabularyUniqueness) — node types, relationship types, and property keys spelled differently from a more common one
- [`vocabulary_resolution`](https://kgeval.github.io/kgeval/reference/api/#kgeval.VocabularyResolution) — node types, relationship types, and property keys that mean the same as a more common one
- [`schema_completeness`](https://kgeval.github.io/kgeval/reference/api/#kgeval.SchemaCompleteness) — schema types and patterns that the graph never uses

</details>

<details>
<summary><b>Properties and embeddings</b>: 3 metrics</summary>

- [`property_type_consistency`](https://kgeval.github.io/kgeval/reference/api/#kgeval.PropertyTypeConsistency) — property values whose type differs from most values of their property
- [`property_completeness`](https://kgeval.github.io/kgeval/reference/api/#kgeval.PropertyCompleteness) — schema properties that an entity or fact lacks
- [`embedding_consistency`](https://kgeval.github.io/kgeval/reference/api/#kgeval.EmbeddingConsistency) — embeddings that are missing or have the wrong dimension

</details>

<details>
<summary><b>Extraction</b>: 2 metrics</summary>

- [`extraction_coverage`](https://kgeval.github.io/kgeval/reference/api/#kgeval.ExtractionCoverage) — chunks from which no entity was extracted
- [`extraction_completeness`](https://kgeval.github.io/kgeval/reference/api/#kgeval.ExtractionCompleteness) — facts stated in chunks but missing from the graph

</details>

<details>
<summary><b>Questions and retrieval</b>: 3 metrics</summary>

- [`competency`](https://kgeval.github.io/kgeval/reference/api/#kgeval.Competency) — test questions that the graph lacks the facts to answer
- [`retrieval_recall`](https://kgeval.github.io/kgeval/reference/api/#kgeval.RetrievalRecall) — facts and entities that the retriever missed
- [`retrieval_precision`](https://kgeval.github.io/kgeval/reference/api/#kgeval.RetrievalPrecision) — retrieved elements that the answer does not need

</details>

## Documentation

For the full guide, see the [documentation](https://kgeval.github.io/kgeval/). For a
complete walkthrough, see the [example notebook](https://github.com/kgeval/kgeval/blob/main/examples/singapore/evaluate.ipynb).
