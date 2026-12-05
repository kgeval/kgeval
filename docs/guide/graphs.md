# Graphs

KGEval reads a graph from Neo4j or from a snapshot file, and gives each node a role based
on its labels.

## Connection

KGEval reads the connection from environment variables, which the CLI's options
override:

| Variable         | Option       | Default                  | Description                                                        |
| ---------------- | ------------ | ------------------------ | ------------------------------------------------------------------ |
| `NEO4J_URI`      | `--uri`      | `neo4j://localhost:7687` | The connection URI.                                                |
| `NEO4J_USERNAME` | `--username` | `neo4j`                  | The user.                                                          |
| `NEO4J_PASSWORD` | `--password` | None                     | The password. Without one, KGEval connects without authentication. |
| `NEO4J_DATABASE` | `--database` | The server's default     | The database to read.                                              |

In a terminal, KGEval prompts for the URI, user, and password when they are unset, and
offers the defaults. Elsewhere, such as in CI, it uses the defaults.

For Aura, use the `neo4j+s://` URI from the instance's connection details.

In Python, [`load_neo4j`][kgeval.load_neo4j] reads the same variables:

```python
graph = kgeval.load_neo4j()
```

To share one connection with code of your own, such as a retriever, open it with
[`connect_neo4j`][kgeval.connect_neo4j] and pass it to `load_neo4j`:

```python
with kgeval.connect_neo4j() as driver:
    graph = kgeval.load_neo4j(driver)
```

## Snapshots

A snapshot holds every node and relationship that KGEval reads from the graph. Save one
to evaluate the same graph again without a database:

=== "CLI"

    ```console
    kgeval snapshot -o graph.json
    kgeval run --graph graph.json
    ```

=== "Python"

    ```python
    kgeval.save_graph(graph, "graph.json")
    graph = kgeval.load_graph("graph.json")
    ```

A snapshot file whose name ends in `.gz` is gzipped.

A snapshot file holds a [`Graph`][kgeval.Graph] as JSON, so a graph from another
database can be evaluated by writing one:

```json title="graph.json"
{
  "snapshot_format": 1,
  "nodes": [
    {"id": "lee", "labels": ["Person"], "properties": {"name": "Lee Kuan Yew"}},
    {"id": "singapore", "labels": ["Location"], "properties": {"name": "Singapore"}}
  ],
  "relationships": [
    {"id": "born_in", "type": "BORN_IN", "source_id": "lee", "target_id": "singapore"}
  ]
}
```

A property value is a string, a number, a boolean, one of these objects, or a list of
them:

- A date, time, or datetime is an object with one key, `date`, `time`, or `datetime`,
  whose value is in ISO 8601 format, such as `{"date": "1923-09-16"}`.
- A duration is an object with the fields of [`Duration`][kgeval.Duration].
- A point is an object with the fields of [`Point`][kgeval.Point].

Embeddings appear only as their dimensions, under `embedding_dimensions`.

## Graph layout

KGEval gives each node a role based on its labels:

- **Entities** are the things the graph is about, such as people and organizations.
  An entity's labels, minus base labels such as `__Entity__`, are its node types.
- **Lexical nodes** are the documents and chunks that entities were extracted from.
  **Chunks** are the lexical nodes that entities are grounded in.
- **Community nodes** are summaries of groups of entities. Only
  `embedding_consistency` evaluates them.

Relationships between two entities are **facts**, unless the layout marks them as
expired. Relationships between an entity and a lexical node are **provenance
relationships**: they ground the entity in a chunk.

The layout decides which labels give each role, and which properties hold names, text,
and descriptions. KGEval detects it from the labels in the graph:

| Role            | Detected labels                                                                                                      |
| --------------- | -------------------------------------------------------------------------------------------------------------------- |
| Lexical nodes   | `Chunk`, `Document`, `Episodic`, `__Chunk__`, `__Document__`, on nodes that hold text or are joined to nodes that do |
| Community nodes | `__Community__`, and `Community` in Graphiti graphs                                                                  |
| Entities        | `__Entity__`, `__KGBuilder__`, `__Node__`, and `Entity` in Graphiti graphs                                           |

A graph is a Graphiti graph when it has Graphiti's `Episodic` label. When the graph has
none of the entity labels, every node that is not a lexical or community node is an
entity. When it has some, nodes without them are ignored.

Entity names come from the first of `name` and `title` that holds text, and then from
`id` when the graph has the `__Entity__` label. In a Graphiti graph, relationship types
come from the `name` property of its `RELATES_TO` relationships, and relationships with
an `expired_at` property are expired facts, which the metrics leave out.

The report's summary shows the layout KGEval used.

### Custom layout

For a graph with other labels or property keys, give a layout with only the fields to
change. The other fields keep their detected values.

```yaml title="layout.yaml"
lexical_labels: [Passage]
community_labels: [Topic]
base_labels: [Concept]
name_keys: [label]
text_keys: [body]
type_keys: [kind]
description_keys: [summary]
expired_keys: [retracted_at]
```

| Field              | Default                                     | Description                                                                                                                  |
| ------------------ | ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `lexical_labels`   | Detected                                    | Labels of lexical nodes.                                                                                                     |
| `community_labels` | Detected                                    | Labels of community nodes.                                                                                                   |
| `base_labels`      | Detected                                    | Labels that mark a node as an entity without being its node type.                                                            |
| `name_keys`        | `name`, `title`, and `id` with `__Entity__` | Properties tried in order for an entity's name.                                                                              |
| `text_keys`        | `text`, `content`                           | Properties tried in order for a chunk's text.                                                                                |
| `type_keys`        | None, or `name` for Graphiti                | Properties tried in order for a fact's relationship type, for graphs that store every fact under one generic type.           |
| `description_keys` | `fact`, `description`, `summary`            | Properties tried in order for an entity's or fact's description.                                                             |
| `expired_keys`     | None, or `expired_at` for Graphiti          | Properties that mark a relationship between entities as no longer current, so that it is an expired fact rather than a fact. |

=== "CLI"

    ```console
    kgeval run --layout layout.yaml
    ```

=== "Python"

    ```python
    layout = kgeval.load_layout("layout.yaml")
    report = kgeval.evaluate(graph, layout=layout)
    ```
