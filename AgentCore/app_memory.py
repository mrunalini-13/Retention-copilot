import asyncio
import base64
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import boto3
from botocore.exceptions import BotoCoreError
from dotenv import load_dotenv

# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# 2. LOGGING & CONFIGURATION
# --------------------------------------------------

CONFIG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "config.json")
)

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("retention-copilot")

AWS_REGION = os.getenv("AWS_REGION", CONFIG["AWS_REGION"])

DYNAMODB_TABLE = os.getenv(
    "DYNAMODB_CHECKPOINT_TABLE",
    CONFIG["DYNAMODB_CHECKPOINT_TABLE"],
)

MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID",
    CONFIG["MODEL_ID"],
)

BEDROCK_GUARDRAIL_ID = os.getenv(
    "BEDROCK_GUARDRAIL_ID",
    CONFIG["BEDROCK_GUARDRAIL_ID"],
)

BEDROCK_GUARDRAIL_VERSION = str(os.getenv(
    "BEDROCK_GUARDRAIL_VERSION",
    CONFIG["BEDROCK_GUARDRAIL_VERSION"],
))

REQUEST_TIMEOUT_SECONDS = int(os.getenv(
    "REQUEST_TIMEOUT_SECONDS",
    CONFIG["REQUEST_TIMEOUT_SECONDS"],
))

MAX_INPUT_LENGTH = int(os.getenv(
    "MAX_INPUT_LENGTH",
    CONFIG["MAX_INPUT_LENGTH"],
))

MEMORY_ID = os.getenv(
    "AGENTCORE_MEMORY_ID",
    CONFIG["AGENTCORE_MEMORY_ID"],
)

PREFERENCE_STRATEGY_ID = os.getenv(
    "AGENTCORE_PREFERENCE_STRATEGY_ID",
    CONFIG["AGENTCORE_PREFERENCE_STRATEGY_ID"],
)

SUMMARY_STRATEGY_ID = os.getenv(
    "AGENTCORE_SUMMARY_STRATEGY_ID",
    CONFIG["AGENTCORE_SUMMARY_STRATEGY_ID"],
)

MEMORY_TOP_K = int(os.getenv(
    "AGENTCORE_MEMORY_TOP_K",
    CONFIG["AGENTCORE_MEMORY_TOP_K"],
))

# IBM Telco dataset customer IDs have the form 0000-AAAAA.
CUSTOMER_ID_PATTERN = re.compile(r"\b[0-9]{4}-[A-Z]{5}\b", re.IGNORECASE)

# --- AgentCore Gateway + Cognito (inbound auth) ---
GATEWAY_URL = os.getenv(
    "GATEWAY_URL",
    CONFIG["GATEWAY_URL"],
)

COGNITO_TOKEN_URL = os.getenv(
    "COGNITO_TOKEN_URL",
    CONFIG["COGNITO_TOKEN_URL"],
)

COGNITO_CLIENT_ID = os.getenv(
    "COGNITO_CLIENT_ID",
    CONFIG["COGNITO_CLIENT_ID"],
)

COGNITO_SCOPE = os.getenv(
    "COGNITO_SCOPE",
    CONFIG["COGNITO_SCOPE"],
)

COGNITO_SECRET_NAME = os.getenv(
    "COGNITO_SECRET_NAME",
    CONFIG["COGNITO_SECRET_NAME"],
)

_secrets_client = None


def _get_secrets_client():
    global _secrets_client
    if _secrets_client is None:
        _secrets_client = boto3.client(
            "secretsmanager",
            region_name=AWS_REGION,
        )
    return _secrets_client


# AgentCore Memory data-plane client. This is separate from the
# DynamoDB LangGraph checkpointer; both are intentionally retained.
memory_client = boto3.client(
    "bedrock-agentcore",
    region_name=AWS_REGION,
)


# --------------------------------------------------
# 3. LANGSMITH CONFIGURATION (tracing)
# --------------------------------------------------
# Must run BEFORE the LangChain/LangGraph imports below.

os.environ.setdefault("LANGSMITH_TRACING", "true")

os.environ.setdefault(
    "LANGSMITH_PROJECT",
    os.getenv("LANGSMITH_PROJECT", CONFIG["LANGSMITH_PROJECT"]),
)

if os.getenv("LANGSMITH_TRACING", "true").lower() == "true" and not os.getenv("LANGSMITH_API_KEY"):
    secret_name = os.getenv(
        "LANGSMITH_SECRET_NAME",
        CONFIG["LANGSMITH_SECRET_NAME"],
    )
    try:
        secret_response = _get_secrets_client().get_secret_value(
            SecretId=secret_name
        )
        secret_data = json.loads(secret_response["SecretString"])
        if secret_data.get("LANGSMITH_API_KEY"):
            os.environ["LANGSMITH_API_KEY"] = secret_data["LANGSMITH_API_KEY"]
    except (BotoCoreError, ValueError, KeyError, TypeError, AttributeError) as e:
        logger.warning(
            "Could not load LangSmith API key from Secrets Manager (%s): %s",
            secret_name,
            e,
        )

from bedrock_agentcore import BedrockAgentCoreApp
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import StructuredTool
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.types import Command, interrupt

# DynamoDB checkpointer
from langgraph_checkpoint_aws import DynamoDBSaver
from langgraph_supervisor import create_supervisor
from mcp.client.streamable_http import streamablehttp_client

from mcp import ClientSession

try:
    from langchain_core.tracers.langchain import wait_for_all_tracers
except ImportError:
    wait_for_all_tracers = None


# --------------------------------------------------
# 4. AGENTCORE APP, MODEL & CHECKPOINTER
# --------------------------------------------------

agentcore_app = BedrockAgentCoreApp()

guardrail_config = None
if BEDROCK_GUARDRAIL_ID and BEDROCK_GUARDRAIL_VERSION:
    guardrail_config = {
        "guardrailIdentifier": BEDROCK_GUARDRAIL_ID,
        "guardrailVersion": BEDROCK_GUARDRAIL_VERSION,
        "trace": "enabled",
    }

model = ChatBedrockConverse(
    model_id=MODEL_ID,
    region_name=AWS_REGION,
    temperature=0.0,
    guardrails=guardrail_config,
)

checkpointer = DynamoDBSaver(
    table_name=DYNAMODB_TABLE,
    region_name=AWS_REGION,
)


# --------------------------------------------------
# 5. SPECIALIST & SUPERVISOR PROMPTS
# --------------------------------------------------

RISK_PROMPT = """
You are the Risk Analyst of a Telecom Retention Copilot.

Your responsibility is to:
- Retrieve customer information using get_customer.
- Predict churn using predict_churn.
- Report churn probability, risk percentage and risk category.
- Use actual tool results only.
- Never invent customer information or prediction results.

Do not search retention policies or create cases.
Return concise, structured findings to the supervisor.
"""

POLICY_PROMPT = """
You are the Policy Expert specialist for the Telecom Customer
Retention Copilot.

Your responsibility is to search retention policy documents,
discount structures, eligibility rules, and guidelines using
search_policies.

Instructions:
- Use search_policies for policy-related questions.
- Identify all relevant matching policies and eligible offers.
- Do not return only the highest discount tier when multiple
  offers are eligible.
- Explain discount amounts, durations, eligibility conditions,
  and relevant restrictions.
- Distinguish offer eligibility from approval authority.
- Do not invent policy rules or discount amounts.
- If the retrieved information is insufficient, say so.
- Keep your response concise.

Do not predict churn or create cases.
Return concise policy findings to the supervisor.
"""

ACTION_PROMPT = """
You are the Action Drafter of a Telecom Retention Copilot.

Your responsibility is to:
- Prepare customer retention recommendations.
- Combine the customer risk information and applicable policies.
- Suggest an appropriate retention offer.
- Explain why the offer is suitable.
- Draft a case when the user explicitly requests case creation.
- When the user explicitly requests creating/opening/submitting a
  case, call the create_case tool using the relevant customer,
  policy/offer, and reason details from the conversation.
- Do NOT just write a text draft when asked to create a case.
  Invoke create_case so human approval can run.

Never invent customer information, churn scores or policy rules.

You have access to create_case, but you must only call it
when the user explicitly requests case creation.

The create_case tool requires human approval before execution.
Never claim that a case was created unless the tool confirms it.

Return concise results to the supervisor.
"""

SUPERVISOR_PROMPT = """
You are the supervisor of a Telecom Retention Copilot.

You manage three specialist agents:

1. risk_analyst:
    Retrieves customer details and predicts churn.

2. policy_expert:
    Searches retention policies and determines eligibility.

3. action_drafter:
    Prepares retention recommendations and creates cases
    only when explicitly requested by the user.

Delegation rules:

- For customer details or churn-related requests, use only risk_analyst.
- For retention policy questions, use only policy_expert.
- For retention recommendations, use the relevant specialists
  and then action_drafter.
- For ANY request to create, open, log, or submit a case:
  gather needed risk/policy info first, and ALWAYS transfer to
  action_drafter before giving your final response.
  Never answer a case-creation request yourself without calling
  action_drafter.
- Do not invoke unnecessary agents. Do not ask specialists to repeat work that is already completed.
- Use actual specialist results. Never invent information.
- Do not ask specialists to repeat work already completed.
- Present only the consolidated final answer.
- Never claim that a case was created without confirmation.

"""


# --------------------------------------------------
# 6. HELPER FUNCTIONS & PAYLOAD VALIDATION
# --------------------------------------------------

def extract_text_response(content) -> str:
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = [
            block["text"].strip()
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and "text" in block
        ]
        return "\n".join(text_parts)

    return str(content).strip()


def find_customer_ids(text_value):
    """Return unique dataset-style customer IDs in a text value."""
    if not isinstance(text_value, str):
        return []
    return list(dict.fromkeys(
        match.upper() for match in CUSTOMER_ID_PATTERN.findall(text_value)
    ))


def message_text(message):
    """Extract readable text from a LangChain message or message dict."""
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content", "")
    return extract_text_response(content)


def is_human_message(message):
    """Recognize LangChain HumanMessage objects and serialized messages."""
    message_type = getattr(message, "type", None)
    if message_type == "human":
        return True
    if isinstance(message, dict):
        return message.get("type") in {"human", "user"} or message.get("role") == "user"
    return False


def resolve_customer_actor(user_input, graph_state):
    """Resolve one customer actor without asking the LLM to invent an ID.

    An explicit single ID in the current turn wins. If the user uses a
    pronoun, the latest prior human turn containing exactly one customer ID
    is used. Multi-customer turns are deliberately not assigned to one actor.
    """
    current_ids = find_customer_ids(user_input)
    if len(current_ids) == 1:
        return current_ids[0]
    if len(current_ids) > 1:
        logger.info("Multiple customer IDs in this turn; customer memory is skipped.")
        return None

    values = getattr(graph_state, "values", {}) or {}
    messages = values.get("messages", [])
    for message in reversed(messages):
        if not is_human_message(message):
            continue
        prior_ids = find_customer_ids(message_text(message))
        if len(prior_ids) == 1:
            return prior_ids[0]
        if len(prior_ids) > 1:
            logger.info("Latest customer-specific user turn is ambiguous; memory is skipped.")
            return None

    return None


def retrieve_memory_records(actor_id, session_id, query):
    """Retrieve customer preferences and this thread's extracted summary."""
    records = []

    searches = [
        (
            PREFERENCE_STRATEGY_ID,
            f"/customers/{actor_id}/preferences/",
            "Customer preferences",
        ),
        (
            SUMMARY_STRATEGY_ID,
            f"/customers/{actor_id}/sessions/{session_id}/summary/",
            "Conversation summary",
        ),
    ]

    for strategy_id, namespace_path, label in searches:
        result = memory_client.retrieve_memory_records(
            memoryId=MEMORY_ID,
            namespace=namespace_path,
            searchCriteria={
                "searchQuery": query[:10000],
                "memoryStrategyId": strategy_id,
                "topK": MEMORY_TOP_K,
            },
            maxResults=MEMORY_TOP_K,
        )

        for record in result.get("memoryRecordSummaries", []):
            content = record.get("content", {})
            text_value = content.get("text") if isinstance(content, dict) else None
            if text_value:
                records.append({"type": label, "text": text_value})

    return records


def create_memory_event(actor_id, session_id, payload_messages):
    """Write one customer-scoped conversational event to AgentCore Memory."""
    if not payload_messages:
        return None

    payload = [
        {
            "conversational": {
                "content": {"text": item["text"]},
                "role": item["role"],
            }
        }
        for item in payload_messages
        if item.get("text")
    ]
    if not payload:
        return None

    return memory_client.create_event(
        memoryId=MEMORY_ID,
        actorId=actor_id,
        sessionId=session_id,
        eventTimestamp=datetime.now(UTC),
        payload=payload,
    )


def build_memory_context(records):
    if not records:
        return ""

    sections = [
        "Relevant retrieved memory for this customer. Treat it as historical context, not as a replacement for current tool results:"
    ]
    for record in records:
        sections.append(f"\n{record['type']}:\n{record['text']}")
    return "\n".join(sections)


def validate_payload(payload):
    if not isinstance(payload, dict):
        raise TypeError("Request payload must be a JSON object.")

    action = payload.get("action", "invoke")
    if action not in {"invoke", "resume"}:
        raise ValueError("Invalid action. Use 'invoke' or 'resume'.")

    thread_id = payload.get("thread_id")
    if thread_id is not None:
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("thread_id must be a non-empty string.")
        if len(thread_id) > 100 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", thread_id):
            raise ValueError(
                "thread_id must start with a letter or number and contain only "
                "letters, numbers, hyphens or underscores (maximum 100 characters)."
            )

    if action == "invoke":
        user_input = payload.get("input")
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("A non-empty 'input' field is required.")
        if len(user_input) > MAX_INPUT_LENGTH:
            raise ValueError(
                f"Input exceeds the {MAX_INPUT_LENGTH} character limit."
            )

    if action == "resume":
        if not thread_id:
            raise ValueError(
                "thread_id is required when resuming approval."
            )
        if not isinstance(payload.get("approved"), bool):
            raise ValueError("'approved' must be a JSON boolean.")

    return action


# --------------------------------------------------
# 7. GATEWAY AUTH (COGNITO CLIENT CREDENTIALS)
# --------------------------------------------------

_token_cache = {"token": None, "expires_at": 0.0}
_client_secret_cache = {"value": None}
_token_lock = asyncio.Lock()


def _get_client_secret() -> str:
    if _client_secret_cache["value"]:
        return _client_secret_cache["value"]

    secret = os.getenv("COGNITO_CLIENT_SECRET", "").strip()

    if not secret:
        response = _get_secrets_client().get_secret_value(
            SecretId=COGNITO_SECRET_NAME
        )
        secret_string = response["SecretString"]

        try:
            parsed = json.loads(secret_string)
            secret = (
                parsed.get("clientSecretValue")
                or parsed["COGNITO_CLIENT_SECRET"]
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            secret = secret_string

    _client_secret_cache["value"] = secret.strip()
    return _client_secret_cache["value"]


def _fetch_token() -> str:
    if not (GATEWAY_URL and COGNITO_TOKEN_URL and COGNITO_CLIENT_ID):
        raise RuntimeError(
            "Missing configuration. Set GATEWAY_URL, "
            "COGNITO_TOKEN_URL and COGNITO_CLIENT_ID."
        )

    credentials = base64.b64encode(
        f"{COGNITO_CLIENT_ID}:{_get_client_secret()}".encode()
    ).decode()

    body = {"grant_type": "client_credentials"}
    if COGNITO_SCOPE:
        body["scope"] = COGNITO_SCOPE

    request = urllib.request.Request(
        COGNITO_TOKEN_URL,
        data=urllib.parse.urlencode(body).encode(),
        headers={
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=10) as response:
        data = json.loads(response.read())

    _token_cache["token"] = data["access_token"]
    _token_cache["expires_at"] = (
        time.time() + int(data.get("expires_in", 3600)) - 300
    )

    logger.info("Fetched new Cognito access token.")
    return _token_cache["token"]


async def get_access_token() -> str:
    if _token_cache["token"] and time.time() < _token_cache["expires_at"]:
        return _token_cache["token"]

    async with _token_lock:
        if _token_cache["token"] and time.time() < _token_cache["expires_at"]:
            return _token_cache["token"]
        return await asyncio.to_thread(_fetch_token)


# --------------------------------------------------
# 8. HUMAN-IN-THE-LOOP CREATE_CASE WRAPPER
# --------------------------------------------------

def protect_create_case(original_tool):
    async def guarded_create_case(**kwargs):
        approval = interrupt({
            "action": "create_case",
            "message": "Human approval required before creating a case.",
            "arguments": kwargs,
        })

        if not isinstance(approval, dict) or approval.get("approved") is not True:
            return (
                "Case creation cancelled. "
                "Human approval was not granted."
            )

        logger.info("Human approval received for create_case.")
        result = await original_tool.ainvoke(kwargs)
        logger.info("create_case tool execution completed.")
        return result

    return StructuredTool(
        name=original_tool.name,
        description=(
            original_tool.description
            + " Human approval is required before execution."
        ),
        args_schema=original_tool.args_schema,
        coroutine=guarded_create_case,
    )


# --------------------------------------------------
# 9. BUILD LANGGRAPH WORKFLOW
# --------------------------------------------------

@asynccontextmanager
async def build_graph():
    token = await get_access_token()
    logger.info("Connecting to AgentCore Gateway.")

    async with streamablehttp_client(
        GATEWAY_URL,
        headers={"Authorization": f"Bearer {token}"},
    ) as (read, write, _), ClientSession(read, write) as session:
        await session.initialize()
        logger.info("MCP session initialized.")

        mcp_tools = await load_mcp_tools(session)

        tools = {}
        for tool in mcp_tools:
            clean_name = tool.name.split("___")[-1]
            tools[clean_name] = tool.model_copy(
                update={"name": clean_name}
            )

        required_tools = {
            "get_customer",
            "predict_churn",
            "search_policies",
            "create_case",
        }
        missing_tools = required_tools - set(tools.keys())
        if missing_tools:
            raise RuntimeError(
                "Gateway is missing required tools: "
                + ", ".join(sorted(missing_tools))
            )

        logger.info(
            "Loaded Gateway tools: %s",
            ", ".join(sorted(tools.keys())),
        )

        protected_case_tool = protect_create_case(
            tools["create_case"]
        )

        risk_agent = create_agent(
            model=model,
            tools=[
                tools["get_customer"],
                tools["predict_churn"],
            ],
            name="risk_analyst",
            system_prompt=RISK_PROMPT,
            middleware=[
                ModelCallLimitMiddleware(
                    run_limit=5,
                    exit_behavior="end"
                ),

                ToolCallLimitMiddleware(
                    tool_name="get_customer",
                    run_limit=1,
                    exit_behavior="continue"
                ),

                ToolCallLimitMiddleware(
                    tool_name="predict_churn",
                    run_limit=1,
                    exit_behavior="continue"
                ),
            ],
        )

        policy_agent = create_agent(
            model=model,
            tools=[
                tools["search_policies"],
            ],
            name="policy_expert",
            system_prompt=POLICY_PROMPT,
            middleware=[
                ModelCallLimitMiddleware(
                    run_limit=5,
                    exit_behavior="end"
                ),

                ToolCallLimitMiddleware(
                    tool_name="search_policies",
                    run_limit=2,
                    exit_behavior="continue"
                ),
            ],
        )

        action_agent = create_agent(
            model=model,
            tools=[
                protected_case_tool,
            ],
            name="action_drafter",
            system_prompt=ACTION_PROMPT,
        )

        workflow = create_supervisor(
            agents=[
                risk_agent,
                policy_agent,
                action_agent,
            ],
            model=model,
            prompt=SUPERVISOR_PROMPT,
            output_mode="last_message",
        )

        graph = workflow.compile(checkpointer=checkpointer)
        logger.info("LangGraph workflow compiled successfully.")
        yield graph


# --------------------------------------------------
# 10. FORMAT GRAPH RESPONSE
# --------------------------------------------------

def format_graph_response(result, thread_id):
    pending_interrupts = result.get("__interrupt__", [])
    if pending_interrupts:
        approvals = [pending.value for pending in pending_interrupts]
        return {
            "status": "approval_required",
            "thread_id": thread_id,
            "approvals": approvals,
        }

    messages = result.get("messages", [])
    if not messages:
        return {
            "status": "completed",
            "thread_id": thread_id,
            "response": "The workflow completed without a response.",
        }

    final_message = messages[-1]
    return {
        "status": "completed",
        "thread_id": thread_id,
        "response": extract_text_response(final_message.content),
    }


# --------------------------------------------------
# 11. AGENTCORE RUNTIME ENTRYPOINT & ERROR HANDLING
# --------------------------------------------------

@agentcore_app.entrypoint
async def invoke(payload):
    try:
        action = validate_payload(payload)
        thread_id = payload.get("thread_id") or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

        logger.info(
            "Request received. Action: %s | Thread ID: %s",
            action,
            thread_id,
        )

        async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
            async with build_graph() as graph:
                # Read existing checkpoint state before this turn. This lets
                # follow-ups such as "how can we retain him?" resolve to the
                # customer from the latest unambiguous user turn.
                try:
                    prior_state = await graph.aget_state(config)
                except Exception:
                    logger.exception("Could not read prior LangGraph state.")
                    prior_state = None

                actor_id = None
                original_user_input = None
                retrieved_records = []

                if action == "invoke":
                    original_user_input = payload["input"].strip()
                    actor_id = resolve_customer_actor(
                        original_user_input,
                        prior_state,
                    )

                    # Long-term AgentCore Memory retrieval is best-effort.
                    # DynamoDB checkpointer remains the source for immediate
                    # conversational continuity within this thread.
                    if actor_id:
                        try:
                            retrieved_records = await asyncio.to_thread(
                                retrieve_memory_records,
                                actor_id,
                                thread_id,
                                original_user_input,
                            )
                        except Exception:
                            logger.exception(
                                "AgentCore Memory retrieval failed for actor %s.",
                                actor_id,
                            )

                    memory_context = build_memory_context(retrieved_records)
                    graph_input = original_user_input
                    if memory_context:
                        graph_input = (
                            f"{memory_context}\n\n"
                            f"Current user request: {original_user_input}"
                        )

                    result = await graph.ainvoke(
                        {"messages": [("user", graph_input)]},
                        config=config,
                    )

                else:
                    # On resume, resolve the actor from the checkpointed
                    # conversation. The same thread_id must be supplied.
                    actor_id = resolve_customer_actor("", prior_state)
                    result = await graph.ainvoke(
                        Command(resume={"approved": payload["approved"]}),
                        config=config,
                    )

        response = format_graph_response(result, thread_id)

        # Store only customer-specific exchanges. Never copy a multi-customer
        # conversation into one customer's memory namespace.
        if actor_id:
            try:
                event_messages = []
                if action == "invoke":
                    event_messages.append({
                        "role": "USER",
                        "text": original_user_input,
                    })

                if response["status"] == "completed":
                    assistant_text = response.get("response", "")
                    if assistant_text:
                        event_messages.append({
                            "role": "ASSISTANT",
                            "text": assistant_text,
                        })

                # If approval is pending, save the user turn now. The final
                # assistant response is saved as a separate event on resume.
                if event_messages:
                    await asyncio.to_thread(
                        create_memory_event,
                        actor_id,
                        thread_id,
                        event_messages,
                    )
                    response["memory_status"] = "saved"
                else:
                    response["memory_status"] = "no_event_to_save"
                response["memory_actor_id"] = actor_id
            except Exception:
                # Memory must not take down the working copilot response.
                logger.exception(
                    "AgentCore Memory write failed for actor %s.",
                    actor_id,
                )
                response["memory_status"] = "write_failed"
        else:
            response["memory_status"] = "skipped_no_unambiguous_customer"

        logger.info(
            "Request completed with status: %s | Memory: %s",
            response["status"],
            response.get("memory_status"),
        )
        return response

    except ValueError as e:
        logger.warning("Invalid request: %s", e)
        return {
            "status": "error",
            "error": {
                "code": "invalid_request",
                "message": str(e),
            },
        }
    except TimeoutError:
        logger.exception("Application request timed out.")
        return {
            "status": "error",
            "error": {
                "code": "request_timeout",
                "message": "The request exceeded the configured timeout.",
            },
        }
    except Exception:
        logger.exception("Unexpected application error.")
        return {
            "status": "error",
            "error": {
                "code": "internal_error",
                "message": (
                    "An unexpected application error occurred. "
                    "Check application logs."
                ),
            },
        }
    finally:
        # Flush LangSmith traces before the runtime can freeze the container.
        if wait_for_all_tracers is not None:
            try:
                await asyncio.to_thread(wait_for_all_tracers)
            except (RuntimeError, TimeoutError, OSError) as e:
                logger.warning("Failed to flush LangSmith traces: %s", e)

# --------------------------------------------------
# 12. START AGENTCORE RUNTIME
# --------------------------------------------------

if __name__ == "__main__":
    logger.info("Starting Telecom Retention Copilot AgentCore Runtime.")
    agentcore_app.run()