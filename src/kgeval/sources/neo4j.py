"""Implement the loading of knowledge graphs from Neo4j."""

from __future__ import annotations

import logging
import os
from collections import Counter
from collections.abc import Sized
from typing import Any

import neo4j
import neo4j.spatial
import neo4j.time
from neo4j.exceptions import DriverError, Neo4jError

from kgeval.errors import SourceError
from kgeval.graph.model import Duration, Graph, Node, Point, PropertyValue, Relationship, Scalar

__all__ = ["DEFAULT_URI", "DEFAULT_USERNAME", "connect_neo4j", "load_neo4j"]

logger = logging.getLogger(__name__)

try:
    from neo4j.vector import Vector

    _VECTORS: tuple[type[Sized], ...] = (Vector,)
except ImportError:  # Read no VECTOR values, which drivers before 6.0 do not support.
    _VECTORS = ()

DEFAULT_URI = "neo4j://localhost:7687"
"""Set the connection URI used when neither an argument nor ``NEO4J_URI`` gives one."""

DEFAULT_USERNAME = "neo4j"
"""Set the user used when neither an argument nor ``NEO4J_USERNAME`` gives one."""

_SYNTAX_ERROR = "Neo.ClientError.Statement.SyntaxError"

# Read non-empty float lists, which are embeddings, as their sizes; [] also matches LIST<FLOAT>.
_NODES_QUERY = """
MATCH (node)
RETURN elementId(node) AS id,
       labels(node) AS labels,
       [key IN keys(node) WHERE node[key] = [] OR node[key] IS NOT :: LIST<FLOAT>
        | [key, node[key]]] AS properties,
       [key IN keys(node) WHERE node[key] <> [] AND node[key] IS :: LIST<FLOAT>
        | [key, size(node[key])]] AS embedding_dimensions
"""

_RELATIONSHIPS_QUERY = """
MATCH (source)-[relationship]->(target)
RETURN elementId(relationship) AS id,
       type(relationship) AS type,
       elementId(source) AS source_id,
       elementId(target) AS target_id,
       [key IN keys(relationship)
        WHERE relationship[key] = [] OR relationship[key] IS NOT :: LIST<FLOAT>
        | [key, relationship[key]]] AS properties,
       [key IN keys(relationship)
        WHERE relationship[key] <> [] AND relationship[key] IS :: LIST<FLOAT>
        | [key, size(relationship[key])]] AS embedding_dimensions
"""


def connect_neo4j(
    uri: str | None = None, username: str | None = None, password: str | None = None
) -> neo4j.Driver:
    """Open a driver to Neo4j and check that it connects.

    Each setting that is omitted comes from ``NEO4J_URI``, ``NEO4J_USERNAME``, or
    ``NEO4J_PASSWORD``, or else defaults to ``neo4j://localhost:7687``, ``neo4j``, or no
    password. Without a password, the driver connects without authentication.

    Args:
        uri: The connection URI.
        username: The user.
        password: The password.

    Returns:
        An open driver; the caller closes it.

    Raises:
        SourceError: If the driver cannot connect.
    """
    uri = os.environ.get("NEO4J_URI", DEFAULT_URI) if uri is None else uri
    username = os.environ.get("NEO4J_USERNAME", DEFAULT_USERNAME) if username is None else username
    password = os.environ.get("NEO4J_PASSWORD") if password is None else password
    try:
        driver = neo4j.GraphDatabase.driver(uri, auth=(username, password) if password else None)
    except (ValueError, DriverError) as error:
        raise SourceError(f"cannot connect to {uri}: {error}") from error
    try:
        # Check now, so that an unreachable server fails at once and names its URI.
        driver.verify_connectivity()
    except (Neo4jError, DriverError) as error:
        driver.close()
        raise SourceError(f"cannot connect to {uri}: {_describe(error)}") from error
    return driver


def load_neo4j(driver: neo4j.Driver | None = None, database: str | None = None) -> Graph:
    """Load a graph snapshot of every node and relationship in a Neo4j database.

    Nodes and relationships are read in one transaction. Relationships created between
    the two reads, whose nodes the snapshot lacks, are dropped with a warning. Snapshots
    keep only the length of each embedding, a non-empty float-list or vector property,
    and leave out byte arrays and temporal values with years outside 1 to 9999, which
    Python cannot represent. Requires Neo4j 5.10 or later, the first release whose type
    predicates accept lists.

    Args:
        driver: An open driver, which the caller closes; when omitted, KGEval connects with
            the settings in ``NEO4J_URI``, ``NEO4J_USERNAME``, and ``NEO4J_PASSWORD``.
        database: The database to read; when omitted, the one in ``NEO4J_DATABASE``, or
            else the server's default database.

    Returns:
        The snapshot.

    Raises:
        SourceError: If KGEval cannot connect, or the database cannot be read.
    """
    if driver is None:
        with connect_neo4j() as opened:
            return load_neo4j(opened, database)
    database = os.environ.get("NEO4J_DATABASE") if database is None else database
    try:
        with driver.session(database=database, default_access_mode=neo4j.READ_ACCESS) as session:
            nodes, relationships = session.execute_read(_read_graph)
    except (Neo4jError, DriverError) as error:
        if isinstance(error, Neo4jError) and error.code == _SYNTAX_ERROR:
            # Name the cause, since the snapshot queries are valid Cypher from Neo4j 5.10 on.
            raise SourceError(
                "Neo4j rejected the snapshot query; KGEval needs Neo4j 5.10 or later "
                f"({_describe(error).splitlines()[0]})"
            ) from error
        raise SourceError(f"cannot read the graph from Neo4j: {_describe(error)}") from error
    node_ids = {node.id for node in nodes}
    kept = [
        relationship
        for relationship in relationships
        if relationship.source_id in node_ids and relationship.target_id in node_ids
    ]
    if dropped := len(relationships) - len(kept):
        logger.warning(
            "Dropped %d %s to nodes created while loading",
            dropped,
            "relationship" if dropped == 1 else "relationships",
        )
    logger.info("Loaded %d nodes and %d relationships", len(nodes), len(kept))
    return Graph(nodes=tuple(nodes), relationships=tuple(kept))


def _describe(error: Neo4jError | DriverError) -> str:
    # Prefer the server's message, since str() of a server error repeats it among status codes.
    if isinstance(error, Neo4jError) and error.message:
        return error.message
    return str(error)


def _read_graph(transaction: neo4j.ManagedTransaction) -> tuple[list[Node], list[Relationship]]:
    # Store repeated IDs, labels, types, and keys once.
    strings: dict[str, str] = {}
    dropped: Counter[str] = Counter()

    def share(text: str) -> str:
        return strings.setdefault(text, text)

    def values(record: neo4j.Record) -> dict[str, Any]:
        properties: dict[str, PropertyValue] = {}
        dimensions = {share(key): size for key, size in record["embedding_dimensions"]}
        for key, value in record["properties"]:
            if isinstance(value, _VECTORS):
                dimensions[share(key)] = len(value)
            elif (converted := _convert(value)) is not None:
                properties[share(key)] = converted
            else:
                dropped[key] += 1
        return {"properties": properties, "embedding_dimensions": dimensions}

    nodes = [
        Node(id=share(record["id"]), labels=tuple(map(share, record["labels"])), **values(record))
        for record in transaction.run(_NODES_QUERY)
    ]
    relationships = [
        Relationship(
            id=record["id"],
            type=share(record["type"]),
            source_id=share(record["source_id"]),
            target_id=share(record["target_id"]),
            **values(record),
        )
        for record in transaction.run(_RELATIONSHIPS_QUERY)
    ]
    if total := dropped.total():
        logger.warning(
            "Left out %d property %s that KGEval cannot read, under %s",
            total,
            "value" if total == 1 else "values",
            ", ".join(sorted(dropped)),
        )
    return nodes, relationships


def _convert(value: object) -> PropertyValue | None:
    """Convert a driver value to a property value, or ``None`` for unsupported types."""
    if not isinstance(value, list):
        return _convert_scalar(value)
    scalars: list[Scalar] = []
    for item in value:
        scalar = _convert_scalar(item)
        if scalar is None:
            return None
        scalars.append(scalar)
    return scalars


def _convert_scalar(value: object) -> Scalar | None:
    if isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, neo4j.time.Date | neo4j.time.DateTime | neo4j.time.Time):
        try:
            return value.to_native()
        except ValueError:
            return None
    if isinstance(value, neo4j.time.Duration):
        return Duration(
            months=value.months,
            days=value.days,
            seconds=value.seconds,
            nanoseconds=value.nanoseconds,
        )
    if isinstance(value, neo4j.spatial.Point) and value.srid is not None:
        return Point(srid=value.srid, coordinates=tuple(value))
    return None
