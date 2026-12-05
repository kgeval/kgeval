"""Provide the loading of graphs from databases."""

from kgeval.sources.neo4j import connect_neo4j, load_neo4j

__all__ = ["connect_neo4j", "load_neo4j"]
