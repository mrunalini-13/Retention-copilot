
import os
import sys
from pathlib import Path
from unittest.mock import patch
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from pydantic import BaseModel
import pytest

os.environ["LANGSMITH_TRACING"] = "false"
os.environ.setdefault("AWS_DEFAULT_REGION", "eu-north-1")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "AgentCore"))

with (
    patch("boto3.client"),
    patch("langchain_aws.ChatBedrockConverse"),
    patch("langgraph_checkpoint_aws.DynamoDBSaver"),
):
    import app_memory as m


# 1. Payload validation

@pytest.mark.parametrize(
    "payload",
    [
        "invalid",
        {"action": "wrong"},
        {"action": "invoke", "input": ""},
        {"action": "invoke", "input": "x" * (m.MAX_INPUT_LENGTH + 1)},
    ],
)
def test_validate_payload_rejects_invalid_data(payload):
    with pytest.raises((TypeError, ValueError)):
        m.validate_payload(payload)


def test_validate_payload_accepts_valid_data():
    assert m.validate_payload({"input": "Hello"}) == "invoke"


# 2. Customer ID extraction

def test_find_customer_ids():
    result = m.find_customer_ids(
        "Customer 5138-WVKYJ and customer 5138-wvkyj"
    )
    assert result == ["5138-WVKYJ"]


# 3. Customer identification

def test_resolve_customer_actor():
    result = m.resolve_customer_actor(
        "Check churn for 5138-WVKYJ", None
    )
    assert result == "5138-WVKYJ"


def test_resolve_customer_actor_with_multiple_ids():
    result = m.resolve_customer_actor(
        "Compare 5138-WVKYJ and 7590-VHVEG", None
    )
    assert result is None


# 4. Text response extraction

def test_extract_text_response():
    result = m.extract_text_response("Customer has high churn risk.")
    assert result == "Customer has high churn risk."


# 5. Memory context

def test_build_memory_context():
    result = m.build_memory_context([])
    assert result == ""


def setup_mock_graph(monkeypatch, graph):
    @asynccontextmanager
    async def fake_build_graph():
        yield graph

    monkeypatch.setattr(m, "build_graph", fake_build_graph)
    monkeypatch.setattr(m, "retrieve_memory_records", lambda *args: [])
    monkeypatch.setattr(m, "create_memory_event", lambda *args: None)


def test_invoke_success(monkeypatch):
    graph = AsyncMock()
    graph.aget_state.return_value = None
    graph.ainvoke.return_value = {
        "messages": [SimpleNamespace(content="Customer has high churn risk.")]
    }

    setup_mock_graph(monkeypatch, graph)

    result = asyncio.run(
        m.invoke({
            "input": "Check churn for 9999-XXXXX",
            "thread_id": "test-01",
        })
    )

    assert result["status"] == "completed"
    assert result["response"] == "Customer has high churn risk."
    assert result["memory_status"] == "saved"


def test_invoke_invalid_request():
    result = asyncio.run(
        m.invoke({"action": "invalid"})
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "invalid_request"


def test_invoke_graph_failure(monkeypatch):
    graph = AsyncMock()
    graph.aget_state.return_value = None
    graph.ainvoke.side_effect = RuntimeError("Graph failed")

    setup_mock_graph(monkeypatch, graph)

    result = asyncio.run(
        m.invoke({
            "input": "Hello",
            "thread_id": "test-02",
        })
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "internal_error"


def test_invoke_memory_write_failure(monkeypatch):
    graph = AsyncMock()
    graph.aget_state.return_value = None
    graph.ainvoke.return_value = {
        "messages": [SimpleNamespace(content="Customer has high churn risk.")]
    }

    setup_mock_graph(monkeypatch, graph)

    def fail_memory_write(*args):
        raise RuntimeError("Memory write failed")

    monkeypatch.setattr(m, "create_memory_event", fail_memory_write)

    result = asyncio.run(
        m.invoke({
            "input": "Check churn for 9999-XXXXX",
            "thread_id": "test-03",
        })
    )

    assert result["status"] == "completed"
    assert result["memory_status"] == "write_failed"

def test_invoke_approval_required(monkeypatch):
    graph = AsyncMock()
    graph.aget_state.return_value = None
    graph.ainvoke.return_value = {
        "__interrupt__": [
            SimpleNamespace(value={"action": "create_case"})
        ]
    }

    setup_mock_graph(monkeypatch, graph)

    result = asyncio.run(
        m.invoke({
            "input": "Create a case for 9999-XXXXX",
            "thread_id": "test-04",
        })
    )

    assert result["status"] == "approval_required"

def test_invoke_without_customer_id(monkeypatch):
    graph = AsyncMock()
    graph.aget_state.return_value = None
    graph.ainvoke.return_value = {
        "messages": [SimpleNamespace(content="How can I help?")]
    }

    setup_mock_graph(monkeypatch, graph)

    result = asyncio.run(
        m.invoke({
            "input": "Hello, how are you?",
            "thread_id": "test-05",
        })
    )

    assert result["status"] == "completed"
    assert result["memory_status"] == "skipped_no_unambiguous_customer"

class CaseArgs(BaseModel):
    customer_id: str


@pytest.mark.parametrize("approved", [True, False])
def test_protect_create_case(approved):
    original = SimpleNamespace(
        name="create_case",
        description="Creates a case.",
        args_schema=CaseArgs,
        ainvoke=AsyncMock(return_value="case created"),
    )

    wrapped = m.protect_create_case(original)

    with patch.object(m, "interrupt", return_value={"approved": approved}):
        result = asyncio.run(
            wrapped.coroutine(customer_id="5138-WVKYJ")
        )

    if approved:
        assert result == "case created"
        original.ainvoke.assert_awaited_once()
    else:
        assert "cancelled" in result.lower()
        original.ainvoke.assert_not_awaited()
