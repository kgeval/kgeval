"""Implement the test doubles of the model."""

import hashlib
import threading
import time
from collections.abc import Mapping
from typing import Literal, TypeVar, get_args, get_origin

from pydantic import BaseModel

from kgeval.errors import ModelError, VerdictError
from kgeval.model import Model

OutputT = TypeVar("OutputT", bound=BaseModel)


class ScriptedModel(Model):
    """Approve every prompt except those containing one of the given texts; record every prompt."""

    name = "scripted"

    def __init__(self, *rejected: str, rejection: Mapping[str, object] | None = None) -> None:
        self.rejected = rejected
        self.rejection = dict(rejection or {})
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def ask(self, prompt: str, output_type: type[OutputT]) -> OutputT:
        with self._lock:
            self.prompts.append(prompt)
        rejected = any(text in prompt for text in self.rejected)
        verdict: dict[str, object] = {}
        for name, field in output_type.model_fields.items():
            if field.annotation is bool:
                verdict[name] = not rejected
            elif field.annotation is str:
                verdict[name] = "Scripted."
            elif get_origin(field.annotation) is Literal:
                choices = get_args(field.annotation)
                verdict[name] = self.rejection.get(name, choices[1]) if rejected else choices[0]
            else:
                verdict[name] = self.rejection.get(name, []) if rejected else []
        return output_type.model_validate(verdict)


class PricedModel(ScriptedModel):
    """Approve every prompt for a cent each."""

    name = "priced"
    cost = 0.0

    def ask(self, prompt: str, output_type: type[OutputT]) -> OutputT:
        with self._lock:
            self.cost += 0.01
        return super().ask(prompt, output_type)


class FailingModel(Model):
    """Fail on every prompt with a two-line error after an optional delay; count the prompts."""

    name = "failing"

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls = 0
        self._lock = threading.Lock()

    def ask(self, prompt: str, output_type: type[OutputT]) -> OutputT:
        with self._lock:
            self.calls += 1
        time.sleep(self.delay)
        raise ModelError("model unavailable:\n  the server is down")


class UnusableModel(ScriptedModel):
    """Give no usable verdict for prompts containing one of the given texts, up to a count."""

    name = "unusable"

    def __init__(self, *unusable: str, failures: int = 2) -> None:
        super().__init__()
        self.unusable = unusable
        self.failures: dict[str, int] = {}
        self.limit = failures

    def ask(self, prompt: str, output_type: type[OutputT]) -> OutputT:
        if any(text in prompt for text in self.unusable):
            with self._lock:
                count = self.failures[prompt] = self.failures.get(prompt, 0) + 1
            if count <= self.limit:
                raise VerdictError("unparsable verdict")
        return super().ask(prompt, output_type)


class AnsweringModel(Model):
    """Answer each prompt with the first verdict of its fields, or error, whose text it contains.

    A prompt without one gets empty lists, and a text unique to the prompt.
    """

    name = "answering"

    def __init__(self, verdicts: Mapping[str, Mapping[str, object] | VerdictError]) -> None:
        self.verdicts = verdicts
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def ask(self, prompt: str, output_type: type[OutputT]) -> OutputT:
        with self._lock:
            self.prompts.append(prompt)
        fields = output_type.model_fields
        verdict = next(
            (
                item
                for text, item in self.verdicts.items()
                if text in prompt
                and (isinstance(item, VerdictError) or item.keys() == fields.keys())
            ),
            None,
        )
        if isinstance(verdict, VerdictError):
            raise verdict
        if verdict is None:
            unique = f"Question {hashlib.sha256(prompt.encode()).hexdigest()[:8]}?"
            verdict = {
                name: unique if field.annotation is str else [] for name, field in fields.items()
            }
        return output_type.model_validate(verdict)
