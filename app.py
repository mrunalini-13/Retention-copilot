
import json
import os
import uuid
from datetime import datetime

import boto3
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Telecom Retention Copilot",
    page_icon="📡",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

REGION = os.getenv("AWS_REGION", CONFIG["AWS_REGION"])
RUNTIME_ARN = os.getenv(
    "AGENTCORE_RUNTIME_ARN",
    CONFIG["AGENTCORE_RUNTIME_ARN"]
)
QUALIFIER = os.getenv(
    "AGENTCORE_QUALIFIER",
    CONFIG["AGENTCORE_QUALIFIER"]
)

@st.cache_resource
def get_agentcore_client():
    return boto3.client(
        "bedrock-agentcore",
        region_name=REGION
    )


client = get_agentcore_client()


# --------------------------------------------------
# 2. SESSION STATE INITIALIZATION
# --------------------------------------------------

if "sessions" not in st.session_state:
    st.session_state.sessions = {}

if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None


def create_new_session():

    session_id = str(uuid.uuid4())

    st.session_state.sessions[session_id] = {
        "runtime_session_id": session_id,
        "thread_id": None,
        "title": "New Conversation",
        "messages": [],
        "pending_approval": None,
        "created_at": datetime.now().strftime("%d-%m-%Y %H:%M")
    }

    st.session_state.active_session_id = session_id


if not st.session_state.sessions:
    create_new_session()

if st.session_state.active_session_id not in st.session_state.sessions:
    create_new_session()


# --------------------------------------------------
# 3. AGENTCORE RUNTIME INVOCATION
# --------------------------------------------------

def invoke_runtime(payload, session_id):

    response = client.invoke_agent_runtime(
        agentRuntimeArn=RUNTIME_ARN,
        runtimeSessionId=session_id,
        payload=json.dumps(payload).encode("utf-8"),
        qualifier=QUALIFIER,
        contentType="application/json",
        accept="application/json"
    )

    raw_body = response["response"].read().decode("utf-8")

    try:
        return json.loads(raw_body)

    except json.JSONDecodeError:
        return {
            "status": "completed",
            "response": raw_body
        }


# --------------------------------------------------
# 4. RESPONSE NORMALIZATION
# --------------------------------------------------

def parse_json_string(value):

    if not isinstance(value, str):
        return value

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def find_approval_response(result, depth=0):
    """
    Find approval_required even when the runtime
    response wraps it inside response/output/result.
    """

    if depth > 5:
        return None

    result = parse_json_string(result)

    if not isinstance(result, dict):
        return None

    if result.get("status") == "approval_required":
        return result

    for key in ("response", "output", "message", "result", "body"):

        nested = result.get(key)

        if isinstance(nested, (dict, str)):

            approval = find_approval_response(
                nested,
                depth + 1
            )

            if approval:
                return approval

    return None


def get_response_text(result, depth=0):
    """
    Extract readable assistant text without exposing
    raw approval JSON.
    """

    if depth > 5:
        return "The assistant returned an unsupported response format."

    result = parse_json_string(result)

    if isinstance(result, str):
        return result

    if not isinstance(result, dict):
        return str(result)

    # Never display approval payload as ordinary chat text.
    if result.get("status") == "approval_required":
        return (
            "Human approval is required before this case "
            "can be created. Please review the approval details below."
        )

    for key in ("response", "output", "message"):

        value = result.get(key)

        if isinstance(value, str):
            return value

        if isinstance(value, dict):
            return get_response_text(value, depth + 1)

    return "The request was processed, but no text response was returned. Please try again"


# --------------------------------------------------
# 5. MESSAGE MANAGEMENT
# --------------------------------------------------

def add_message(session, role, content):
    """
    Avoid appending the same consecutive message twice.
    """

    if session["messages"]:

        last_message = session["messages"][-1]

        if (
            last_message["role"] == role
            and last_message["content"] == content
        ):
            return

    session["messages"].append({
        "role": role,
        "content": content
    })


# --------------------------------------------------
# 6. HANDLE USER MESSAGE
# --------------------------------------------------

def send_message(question):

    session = st.session_state.sessions[
        st.session_state.active_session_id
    ]

    add_message(session, "user", question)

    if session["title"] == "New Conversation":
        session["title"] = question[:35]

    payload = {
        "action": "invoke",
        "input": question
    }

    if session["thread_id"]:
        payload["thread_id"] = session["thread_id"]

    try:

        with st.spinner("Retention Copilot is thinking..."):

            result = invoke_runtime(
                payload,
                session["runtime_session_id"]
            )

        # Locate approval response, including nested responses.
        approval = find_approval_response(result)

        if approval:

            thread_id = (
                approval.get("thread_id")
                or result.get("thread_id")
                or session["thread_id"]
            )

            if thread_id:
                session["thread_id"] = thread_id

            session["pending_approval"] = {
                "thread_id": thread_id,
                "approvals": approval.get("approvals", [])
            }

            response_text = (
                "Human approval is required before this case "
                "can be created. Please review the approval details below."
            )

        else:

            if isinstance(result, dict) and result.get("thread_id"):
                session["thread_id"] = result["thread_id"]

            response_text = get_response_text(result)

        add_message(session, "assistant", response_text)

    except (BotoCoreError, ClientError, UnicodeDecodeError) as e:

        add_message(
            session,
            "assistant",
            f"Runtime invocation failed: {e!s}"
        )


# --------------------------------------------------
# 7. HANDLE HUMAN APPROVAL
# --------------------------------------------------

def handle_approval(approved):

    session = st.session_state.sessions[
        st.session_state.active_session_id
    ]

    pending = session["pending_approval"]

    if not pending:
        return

    resume_payload = {
        "action": "resume",
        "thread_id": pending["thread_id"],
        "approved": approved
    }

    try:

        with st.spinner("Processing approval decision..."):

            result = invoke_runtime(
                resume_payload,
                session["runtime_session_id"]
            )

        # Check if another approval is requested.
        approval = find_approval_response(result)

        if approval:

            session["pending_approval"] = {
                "thread_id": (
                    approval.get("thread_id")
                    or pending["thread_id"]
                ),
                "approvals": approval.get("approvals", [])
            }

            add_message(
                session,
                "assistant",
                "Another approval is required. Please review the details below."
            )

        else:

            response_text = get_response_text(result)

            if isinstance(result, dict) and result.get("thread_id"):
                session["thread_id"] = result["thread_id"]

            add_message(
                session,
                "assistant",
                response_text
            )

            session["pending_approval"] = None

    except (BotoCoreError, ClientError, UnicodeDecodeError) as e:

        add_message(
            session,
            "assistant",
            f"Approval processing failed: {e!s}"
        )


# --------------------------------------------------
# 8. DISPLAY APPROVAL DETAILS
# --------------------------------------------------

def display_approval_details(approvals):

    for index, item in enumerate(approvals, start=1):

        arguments = item.get("arguments", {})

        if not isinstance(arguments, dict):
            arguments = {}

        with st.container(border=True):

            st.markdown(f"**Approval Request {index}**")

            st.write(
                "**Action:**",
                item.get("action", "Create case").replace("_", " ").title()
            )

            if item.get("message"):
                st.write(item["message"])

            if arguments.get("customer_id"):
                st.write(
                    "**Customer ID:**",
                    arguments["customer_id"]
                )

            if arguments.get("risk_category"):
                st.write(
                    "**Risk Category:**",
                    arguments["risk_category"]
                )

            if arguments.get("issue_description"):
                st.write(
                    "**Issue Description:**",
                    arguments["issue_description"]
                )


# --------------------------------------------------
# 9. SIDEBAR - SESSION MANAGEMENT
# --------------------------------------------------

with st.sidebar:

    st.title("📡 Retention Copilot")

    st.caption("AI-powered Telecom Retention Assistant")

    if st.button("➕ New Chat", use_container_width=True):

        create_new_session()
        st.rerun()

    st.divider()

    st.subheader("Conversation History")

    session_ids = list(st.session_state.sessions.keys())

    selected_session = st.selectbox(
        "Your Sessions",
        options=session_ids,
        index=session_ids.index(
            st.session_state.active_session_id
        ),
        format_func=lambda sid:
            st.session_state.sessions[sid]["title"]
    )

    st.session_state.active_session_id = selected_session

    st.divider()

    active_session = st.session_state.sessions[
        st.session_state.active_session_id
    ]

    st.caption(
        f"Messages: {len(active_session['messages'])}"
    )

    if st.button(
        "🗑️ Clear Current Conversation",
        use_container_width=True
    ):

        active_session["messages"] = []
        active_session["thread_id"] = None
        active_session["pending_approval"] = None
        active_session["title"] = "New Conversation"

        active_session["runtime_session_id"] = str(uuid.uuid4())

        st.rerun()


# --------------------------------------------------
# 10. MAIN CHAT INTERFACE
# --------------------------------------------------

st.title("Telecom Retention Copilot")

st.caption(
    "Ask questions about customers, churn risk, "
    "retention policies and case creation."
)

session = st.session_state.sessions[
    st.session_state.active_session_id
]


# Display conversation history once.

for message in session["messages"]:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# 11. APPROVAL INTERFACE
# --------------------------------------------------

if session["pending_approval"]:

    st.divider()

    st.subheader("⚠️ Human Approval Required")

    approvals = session["pending_approval"]["approvals"]

    display_approval_details(approvals)

    st.warning(
        "A case will only proceed after your approval."
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "✅ Approve",
            use_container_width=True
        ):

            handle_approval(True)
            st.rerun()

    with col2:

        if st.button(
            "❌ Reject",
            use_container_width=True
        ):

            handle_approval(False)
            st.rerun()


# --------------------------------------------------
# 12. CHAT INPUT
# --------------------------------------------------

if not session["pending_approval"]:

    question = st.chat_input(
        "Ask Retention Copilot..."
    )

    if question:

        send_message(question)
        st.rerun()
