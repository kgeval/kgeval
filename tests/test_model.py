"""Test the model that metrics ask when rules cannot decide."""

import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from kgeval.errors import ModelError, VerdictError
from kgeval.metrics.model.facts import SupportVerdict
from kgeval.model import DEFAULT_CACHE, Model

VERDICT = SupportVerdict(reason="Stated.", supported=True)


class ChatServer(ThreadingHTTPServer):
    """Respond to chat completions with the scripted error statuses, then with ``content``."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), ChatHandler)
        self.requests: list[dict[str, Any]] = []
        self.statuses: list[int] = []
        self.content = VERDICT.model_dump_json()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


class ChatHandler(BaseHTTPRequestHandler):
    server: ChatServer

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        status = self.server.statuses.pop(0) if self.server.statuses else 200
        reply: dict[str, Any] = {"error": {"message": f"status {status}", "type": "error"}}
        if status == 200:
            message = {"role": "assistant", "content": self.server.content}
            reply = {
                "id": "completion",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
            }
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        return None


@pytest.fixture(autouse=True)
def working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Keep the default cache of every model out of the repository.
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def server() -> Iterator[ChatServer]:
    chat_server = ChatServer()
    thread = threading.Thread(target=chat_server.serve_forever, daemon=True)
    thread.start()
    yield chat_server
    chat_server.shutdown()
    chat_server.server_close()


def model_for(server: ChatServer, **settings: Any) -> Model:
    return Model("openai/test-model", base_url=server.url, api_key="unused", **settings)


def test_model_asks_for_the_verdict_schema_and_validates_the_verdict(server: ChatServer) -> None:
    model = model_for(server, temperature=0, input_cost_per_token=1e-6)

    assert model.ask("Is it so?", SupportVerdict) == VERDICT
    [request] = server.requests
    assert request["model"] == "test-model"
    assert request["messages"] == [{"role": "user", "content": "Is it so?"}]
    assert request["response_format"]["json_schema"]["schema"]["required"] == [
        "reason",
        "supported",
    ]
    assert request["temperature"] == 0
    # Name the settings but not prices, so the cache and signatures tell models apart by verdicts.
    assert model.name == "openai/test-model|temperature=0"


@pytest.mark.parametrize(("status", "content"), [(400, ""), (200, '{"verdict": "yes"}')])
def test_model_reports_rejected_prompts_and_invalid_verdicts_as_unusable_verdicts(
    server: ChatServer, status: int, content: str
) -> None:
    server.statuses = [status] if status != 200 else []
    server.content = content

    with pytest.raises(VerdictError, match="gave no usable verdict for a prompt"):
        model_for(server).ask("Is it so?", SupportVerdict)
    assert len(server.requests) == 1


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_model_retries_rate_limits_and_server_errors(
    server: ChatServer, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    server.statuses = [status] * 5

    assert model_for(server, max_retries=0).ask("Is it so?", SupportVerdict) == VERDICT
    assert len(server.requests) == 6


def test_model_wraps_other_api_errors_as_failures_of_the_model(server: ChatServer) -> None:
    server.statuses = [401]

    with pytest.raises(ModelError, match="request failed") as raised:
        model_for(server).ask("Is it so?", SupportVerdict)
    assert not isinstance(raised.value, VerdictError)


def test_model_rejects_a_model_without_a_provider() -> None:
    with pytest.raises(ModelError, match="unknown model gpt5; name it as provider/model"):
        Model("gpt5")


def test_model_leaves_sign_in_to_providers_that_need_no_environment_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in [key for key in os.environ if key.startswith("AWS_")]:
        monkeypatch.delenv(key)

    Model("bedrock/anthropic.claude-test", aws_profile_name="default")


def test_model_rejects_settings_that_every_request_sets() -> None:
    with pytest.raises(ModelError, match="cannot set response_format, which every request sets"):
        Model("openai/test-model", response_format={"type": "json_object"})


def test_cached_verdicts_are_reused_across_instances(server: ChatServer, tmp_path: Path) -> None:
    cache = tmp_path / "verdicts.sqlite"

    for prompt in ("Is it so?", "Is it so?", "Is it not?"):
        assert model_for(server, cache=cache).ask(prompt, SupportVerdict) == VERDICT

    assert [request["messages"][0]["content"] for request in server.requests] == [
        "Is it so?",
        "Is it not?",
    ]


def test_model_adds_up_the_estimated_cost_of_the_requests_it_sends(
    server: ChatServer, tmp_path: Path
) -> None:
    model = Model(
        "openai/gpt-5-mini", base_url=server.url, api_key="unused", cache=tmp_path / "cache"
    )
    unpriced = model_for(server)
    costs = []

    for prompt in ("Is it so?", "Is it so?", "Is it not?"):
        model.ask(prompt, SupportVerdict)
        unpriced.ask(prompt, SupportVerdict)
        costs.append(model.cost)

    assert costs[0]
    assert costs == [costs[0], costs[0], pytest.approx(2 * costs[0])]
    assert unpriced.cost is None


def test_invalid_cached_verdicts_are_asked_again_and_replaced(
    server: ChatServer, tmp_path: Path
) -> None:
    model = model_for(server, cache=tmp_path / "verdicts.sqlite")
    model.ask("Is it so?", SupportVerdict)
    with closing(sqlite3.connect(tmp_path / "verdicts.sqlite")) as connection, connection:
        connection.execute("UPDATE verdicts SET verdict = '{}'")

    model.ask("Is it so?", SupportVerdict)
    model.ask("Is it so?", SupportVerdict)

    assert len(server.requests) == 2


def test_an_unusable_cache_file_raises_a_model_error(server: ChatServer, tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="cannot use the model cache"):
        model_for(server, cache=tmp_path)


def test_verdicts_are_kept_by_default_in_a_folder_that_git_ignores(
    server: ChatServer, working_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for prompt in ("Is it so?", "Is it so?"):
        model_for(server).ask(prompt, SupportVerdict)
        model_for(server, cache=None).ask(prompt, SupportVerdict)
    model = model_for(server)
    # Keep the folder of the directory the model was created in.
    monkeypatch.chdir(working_directory / DEFAULT_CACHE.parent)
    model.ask("Is it so?", SupportVerdict)

    assert len(server.requests) == 3
    assert (working_directory / DEFAULT_CACHE.parent / ".gitignore").read_text() == "*\n"


def test_verdicts_are_not_kept_when_the_default_folder_cannot_be_written(
    server: ChatServer, working_directory: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (working_directory / DEFAULT_CACHE.parent).write_text("not a folder")

    with caplog.at_level(logging.WARNING, logger="kgeval"):
        model = model_for(server)
    model.ask("Is it so?", SupportVerdict)
    model.ask("Is it so?", SupportVerdict)

    assert len(server.requests) == 2
    [message] = caplog.messages
    assert message.startswith("cannot use the model cache ")
    assert message.endswith(", so verdicts are not kept")
