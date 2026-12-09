import json
import uuid

import boto3

REGION = "eu-north-1"
RUNTIME_ARN = (
    "arn:aws:bedrock-agentcore:eu-north-1:"
    "445380328453:runtime/retention_copilot-R5l3Mk5rBJ"
)

client = boto3.client(
    "bedrock-agentcore",
    region_name=REGION,
)


def invoke_runtime(payload: dict, session_id: str) -> dict:
    response = client.invoke_agent_runtime(
        agentRuntimeArn=RUNTIME_ARN,
        runtimeSessionId=session_id,
        payload=json.dumps(payload).encode("utf-8"),
        qualifier="DEFAULT",
        contentType="application/json",
        accept="application/json",
    )
    raw_body = response["response"].read().decode("utf-8")
    try:
        return json.loads(raw_body)
    except json.JSONDecodeError:
        return {"raw_response": raw_body}


def handle_approval_if_needed(result: dict, session_id: str, thread_id: str | None) -> dict:
    """Handle human-in-the-loop approval interruptions and resume execution."""
    active_thread_id = result.get("thread_id") or thread_id

    while result.get("status") == "approval_required":
        approvals = result.get("approvals", [])
        print("\n--- Human Approval Required ---")
        print("Thread ID:", active_thread_id or "<auto>")
        for item in approvals:
            print(json.dumps(item, indent=2))

        choice = input("\nApprove action? (y/n): ").strip().lower()
        approved = choice in {"y", "yes","1"}

        resume_payload = {
            "action": "resume",
            "approved": approved,
        }
        if active_thread_id is not None:
            resume_payload["thread_id"] = active_thread_id

        result = invoke_runtime(resume_payload, session_id)
        active_thread_id = result.get("thread_id") or active_thread_id

        print("\n--- Resume Response ---")
        print(json.dumps(result, indent=2))

    return result


def test_runtime(question: str, session_id: str | None = None, thread_id: str | None = None):
    if session_id is None:
        session_id = str(uuid.uuid4())

    payload = {
        "action": "invoke",
        "input": question,
    }
    if thread_id is not None:
        payload["thread_id"] = thread_id

    print("\nQuestion:", question)
    print("Session ID:", session_id)
    print("Thread ID:", thread_id or "<auto>")
    print("Testing Runtime Version: 10")

    try:
        parsed = invoke_runtime(payload, session_id)
        print("\nRuntime Response:")
        print(json.dumps(parsed, indent=2))

        if parsed.get("status") == "approval_required":
            parsed = handle_approval_if_needed(parsed, session_id, thread_id)

        returned_thread_id = parsed.get("thread_id") or thread_id
        return session_id, returned_thread_id

    except (RuntimeError, ValueError, TypeError, KeyError, OSError) as e:
        print("\nInvocation Error:")
        print(str(e))
        return session_id, thread_id


if __name__ == "__main__":
    # Same runtimeSessionId AND same thread_id across turns in a conversation
    shared_session_id = str(uuid.uuid4())

    _, active_thread_id = test_runtime(
        # "when do customers recieve automated alerts and how do they recieve them?",
        # "get details of 5138-WVKYJ",
        "Create case for 5138-WVKYJ",
        session_id=shared_session_id,
    )


    # test_runtime(
    #     "What is his churn status?",
    #     session_id=shared_session_id,
    #     thread_id=active_thread_id,
    # )

    # test_runtime(
    #     "How can we retent him?",
    #     session_id=shared_session_id,
    #     thread_id=active_thread_id,
    # )

    # Example turn that can trigger an approval interruption:
        # test_runtime(
        #     "Create case for 5138-WVKYJ",
        #     session_id=shared_session_id,
        #     thread_id=active_thread_id,
        # )