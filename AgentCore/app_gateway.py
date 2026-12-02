import asyncio
import base64
import json
import logging
import os
import time
import urllib.parse
import urllib.request
import uuid
from contextlib import asynccontextmanager

import boto3
from dotenv import load_dotenv

# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# 2. LOGGING & CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("retention-copilot")

AWS_REGION = os.getenv("AWS_REGION", "eu-north-1")
DYNAMODB_TABLE = os.getenv(
    "DYNAMODB_CHECKPOINT_TABLE",
    "retention-copilot-checkpoints",
)
MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID",
    "eu.amazon.nova-pro-v1:0",
)
REQUEST_TIMEOUT_SECONDS = int(
    os.getenv("REQUEST_TIMEOUT_SECONDS", "840")
)
MAX_INPUT_LENGTH = int(
    os.getenv("MAX_INPUT_LENGTH", "8000")
)

# --- AgentCore Gateway + Cognito (inbound auth) ---
GATEWAY_URL = os.getenv("GATEWAY_URL")
print(GATEWAY_URL)
COGNITO_TOKEN_URL = os.getenv("COGNITO_TOKEN_URL", "")
COGNITO_CLIENT_ID = os.getenv("COGNITO_CLIENT_ID", "")
COGNITO_SCOPE = os.getenv("COGNITO_SCOPE", "")
COGNITO_SECRET_NAME = os.getenv(
    "COGNITO_SECRET_NAME",
    "cognito-idp!7io6qti43fkghe0lfcc0mquo4",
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


# --------------------------------------------------
# 3. LANGSMITH CONFIGURATION
# --------------------------------------------------

os.environ.setdefault("LANGSMITH_TRACING", "true")
os.environ.setdefault("LANGSMITH_OTEL_ENABLED", "true")
os.environ.setdefault(
    "LANGSMITH_PROJECT",
    "telecom-retention-copilot",
)

if os.getenv("LANGSMITH_TRACING", "true").lower() == "true" and not os.getenv("LANGSMITH_API_KEY"):
    secret_name = os.getenv(
        "LANGSMITH_SECRET_NAME",
        "langgraph-agentcore/langsmith-api-key",
    )
    try:
        secret_response = _get_secrets_client().get_secret_value(
            SecretId=secret_name
        )
        secret_data = json.loads(secret_response["SecretString"])
        if secret_data.get("LANGSMITH_API_KEY"):
            os.environ["LANGSMITH_API_KEY"] = secret_data["LANGSMITH_API_KEY"]
    except Exception:
        logger.warning(
            "Could not load LangSmith API key from Secrets Manager (%s).",
            secret_name,
        )

import httpx
import langsmith
from langsmith import Langsmith

from bedrock_agentcore import BedrockAgentCoreApp
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_core.tools import StructuredTool
from langchain_aws import ChatBedrockConverse

from langchain.agents import create_agent
from langgraph_supervisor import create_supervisor
from langgraph.types import interrupt, Command

# DynamoDB checkpointer
from langgraph_checkpoint_aws import DynamoDBSaver


ls_client = Langsmith(
    max_retries=2,
    timeout=httpx.Timeout(
        60.0,
        read=60.0,
        write=60.0,
        connect=20.0,
    )
)


# --------------------------------------------------
# 4. AGENTCORE APP, MODEL & CHECKPOINTER
# --------------------------------------------------

agentcore_app = BedrockAgentCoreApp()

model = ChatBedrockConverse(
    model_id=MODEL_ID,
    region_name=AWS_REGION,
    temperature=0.0,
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

- For customer details or churn-related requests, use risk_analyst.
- For retention policy questions, use policy_expert.
- For retention recommendations, use the relevant specialists
  and then action_drafter.
- For ANY request to create, open, log, or submit a case:
  gather needed risk/policy info first, and ALWAYS transfer to
  action_drafter before giving your final response.
  Never answer a case-creation request yourself without calling
  action_drafter.
- Do not invoke unnecessary agents.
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


def validate_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object.")

    action = payload.get("action", "invoke")
    if action not in {"invoke", "resume"}:
        raise ValueError("Invalid action. Use 'invoke' or 'resume'.")

    thread_id = payload.get("thread_id")
    if thread_id is not None:
        if not isinstance(thread_id, str) or not thread_id.strip():
            raise ValueError("thread_id must be a non-empty string.")
        if len(thread_id) > 128:
            raise ValueError("thread_id is too long.")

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
    ) as (read, write, _):
        async with ClientSession(read, write) as session:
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
            )

            policy_agent = create_agent(
                model=model,
                tools=[
                    tools["search_policies"],
                ],
                name="policy_expert",
                system_prompt=POLICY_PROMPT,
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
        config = {"configurable": {"thread_id": thread_id}}

        logger.info(
            "Request received. Action: %s | Thread ID: %s",
            action,
            thread_id,
        )

        async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
            async with build_graph() as graph:
                if action == "invoke":
                    user_input = payload["input"].strip()
                    result = await graph.ainvoke(
                        {"messages": [("user", user_input)]},
                        config=config,
                    )
                else:
                    result = await graph.ainvoke(
                        Command(resume={"approved": payload["approved"]}),
                        config=config,
                    )

        response = format_graph_response(result, thread_id)
        logger.info(
            "Request completed with status: %s",
            response["status"],
        )
        return response

    except langsmith.APIConnectionError:
        logger.exception("LangSmith server could not be reached.")
        return {
            "status": "error",
            "error": {
                "code": "langsmith_connection_error",
                "message": "The LangSmith server could not be reached.",
            },
        }
    except langsmith.RateLimitError:
        logger.exception("LangSmith rate limit exceeded.")
        return {
            "status": "error",
            "error": {
                "code": "langsmith_rate_limit",
                "message": "LangSmith rate limit exceeded.",
            },
        }
    except langsmith.APITimeoutError:
        logger.exception("LangSmith request timed out.")
        return {
            "status": "error",
            "error": {
                "code": "langsmith_timeout",
                "message": "LangSmith request timed out.",
            },
        }
    except langsmith.APIStatusError as e:
        logger.exception("LangSmith API status error.")
        return {
            "status": "error",
            "error": {
                "code": "langsmith_api_status_error",
                "message": f"LangSmith returned HTTP status {e.status_code}.",
            },
        }
    except langsmith.APIError:
        logger.exception("General LangSmith API error.")
        return {
            "status": "error",
            "error": {
                "code": "langsmith_api_error",
                "message": "A general LangSmith API error occurred.",
            },
        }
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


# --------------------------------------------------
# 12. START AGENTCORE RUNTIME
# --------------------------------------------------

if __name__ == "__main__":
    logger.info("Starting Telecom Retention Copilot AgentCore Runtime.")
    agentcore_app.run()