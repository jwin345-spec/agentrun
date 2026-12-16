from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from agentrun.app import create_app
from agentrun.config import Settings
from agentrun.llm.scripted import Call, Say, ScriptedModel


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    model = ScriptedModel(
        [[Call("calculator", {"expression": "19 * 21"})], Say("19 x 21 = 399")] * 5
    )
    with TestClient(create_app(settings, model=model)) as c:
        yield c


def wait_for(client: TestClient, run_id: str, timeout: float = 5.0) -> dict:  # type: ignore[type-arg]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/runs/{run_id}").json()
        if body["status"] in ("succeeded", "failed"):
            return body  # type: ignore[no-any-return]
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not finish")


def test_run_lifecycle(client: TestClient) -> None:
    res = client.post("/runs", json={"input": "What is 19 * 21?"})
    assert res.status_code == 202
    run_id = res.json()["id"]
    assert res.headers["location"] == f"/runs/{run_id}"

    done = wait_for(client, run_id)
    assert done["status"] == "succeeded"
    assert done["output"] == "19 x 21 = 399"

    steps = client.get(f"/runs/{run_id}/steps").json()
    assert [s["kind"] for s in steps] == ["model", "tool", "model"]
    assert steps[1]["name"] == "calculator"
    assert steps[1]["response"]["content"] == '{"result": 399.0}'
    assert steps[1]["duration_ms"] is not None

    transcript = client.get(f"/runs/{run_id}/transcript").json()
    assert [m["role"] for m in transcript] == ["user", "assistant", "user", "assistant"]


def test_idempotency_key_replays_the_original_run(client: TestClient) -> None:
    headers = {"Idempotency-Key": "order-42"}
    first = client.post("/runs", json={"input": "What is 19 * 21?"}, headers=headers)
    again = client.post("/runs", json={"input": "What is 19 * 21?"}, headers=headers)
    assert first.status_code == 202
    assert again.status_code == 200
    assert again.json()["id"] == first.json()["id"]

    conflict = client.post("/runs", json={"input": "something else"}, headers=headers)
    assert conflict.status_code == 409


def test_validation_and_not_found(client: TestClient) -> None:
    assert client.post("/runs", json={"input": ""}).status_code == 422
    assert client.post("/runs", json={"input": "x", "max_steps": 500}).status_code == 422
    assert client.post("/runs", json={"input": "x", "surprise": 1}).status_code == 422
    assert client.get("/runs/nope").status_code == 404
    assert client.get("/runs/nope/steps").status_code == 404


def test_tools_and_health(client: TestClient) -> None:
    names = [t["name"] for t in client.get("/tools").json()]
    assert names == ["calculator", "create_support_ticket", "get_order_status"]
    assert client.get("/healthz").json() == {"status": "ok"}


@pytest.mark.parametrize("change", [{"system": "Answer in French."}, {"max_steps": 3}])
def test_idempotency_key_rejects_a_change_to_any_body_field(
    client: TestClient, change: dict[str, object]
) -> None:
    headers = {"Idempotency-Key": "order-43"}
    original = {"input": "What is 19 * 21?"}
    assert client.post("/runs", json=original, headers=headers).status_code == 202

    assert client.post("/runs", json={**original, **change}, headers=headers).status_code == 409
    assert client.post("/runs", json=original, headers=headers).status_code == 200


def test_idempotent_replay_ignores_formatting_and_server_defaults(settings: Settings) -> None:
    headers = {"Idempotency-Key": "order-44", "content-type": "application/json"}
    with TestClient(create_app(settings, model=ScriptedModel([]), start_workers=False)) as c:
        first = c.post("/runs", content='{"input": "hi", "max_steps": 4}', headers=headers)
        assert first.status_code == 202

    # Restart with different defaults, then retry the same request written differently.
    changed = replace(settings, system_prompt="A new prompt.", max_steps=2)
    with TestClient(create_app(changed, model=ScriptedModel([]), start_workers=False)) as c:
        again = c.post(
            "/runs", content='{"max_steps":4,"system":null,"input":"hi"}', headers=headers
        )
        assert again.status_code == 200
        assert again.json()["id"] == first.json()["id"]
