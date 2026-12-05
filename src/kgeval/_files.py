"""Implement the file access that gzips files by name and loads YAML and JSON into models."""

from __future__ import annotations

import gzip
import json
import zlib
from collections import Counter
from collections.abc import Hashable
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import TypeAdapter, ValidationError

from kgeval.errors import InputError

__all__ = ["load_json", "load_yaml", "write_file"]

_T = TypeVar("_T")


class _Loader(yaml.SafeLoader):
    """Load YAML as ``yaml.safe_load`` does, but reject repeated keys, which it drops."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if repeated := _repeated(keys):
            raise yaml.constructor.ConstructorError(
                problem=f"repeated keys: {repeated}", problem_mark=node.start_mark
            )
        return super().construct_mapping(node, deep=deep)


def load_yaml(path: str | Path, adapter: TypeAdapter[_T]) -> _T:
    """Read and validate a YAML file, or JSON when named *.json, raising InputError.

    Either is gzipped when its name ends in .gz, as in *.json.gz.
    """
    # Read JSON as JSON, since YAML 1.1 parses some of it differently, such as escaped emoji.
    if Path(path).name.lower().removesuffix(".gz").endswith(".json"):
        return load_json(path, adapter)
    try:
        content = yaml.load(_read(path), Loader=_Loader)
        return adapter.validate_python(content)
    except (OSError, EOFError, zlib.error, yaml.YAMLError, ValidationError) as error:
        raise InputError(f"invalid file {path}: {error}") from error


def load_json(path: str | Path, adapter: TypeAdapter[_T]) -> _T:
    """Read and validate a JSON file, gzipped when its name ends in .gz, raising InputError."""
    try:
        # Pass bytes, so that json detects their encoding, such as the UTF-16 of PowerShell.
        content = json.loads(_read(path), object_pairs_hook=_unique)
        return adapter.validate_python(content)
    # Catch reading, decompression, decoding, parsing, and validation errors.
    except (OSError, EOFError, zlib.error, ValueError) as error:
        raise InputError(f"invalid file {path}: {error}") from error


def write_file(path: str | Path, data: bytes) -> None:
    """Write bytes to a file, gzipped when its name ends in .gz.

    Args:
        path: The file to write.
        data: The bytes to write, before any compression.

    Raises:
        OSError: If the file cannot be written.
    """
    if _gzipped(path):
        # Fix the timestamp, so that writing the same data writes the same bytes.
        data = gzip.compress(data, mtime=0)
    Path(path).write_bytes(data)


def _read(path: str | Path) -> bytes:
    """Return a file's bytes, decompressed when its name ends in .gz."""
    data = Path(path).read_bytes()
    return gzip.decompress(data) if _gzipped(path) else data


def _gzipped(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".gz"


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Return a JSON object's pairs as a dict, rejecting repeated keys, which json drops."""
    if repeated := _repeated([key for key, _ in pairs]):
        raise ValueError(f"repeated keys: {repeated}")
    return dict(pairs)


def _repeated(keys: list[Any]) -> str:
    """Return the keys that occur more than once, sorted and joined by commas."""
    # Count only hashable keys, since the YAML loader rejects the others itself.
    counts = Counter(key for key in keys if isinstance(key, Hashable))
    return ", ".join(sorted(str(key) for key, count in counts.items() if count > 1))
