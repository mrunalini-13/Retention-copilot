
import os
import sys
import time

import boto3
from botocore.exceptions import BotoCoreError, ClientError


def wait_for_runtime(client, runtime_id, version):
    print(f"Waiting for runtime version {version}...")

    for attempt in range(120):
        response = client.get_agent_runtime(
            agentRuntimeId=runtime_id,
            agentRuntimeVersion=version,
        )

        status = response["status"]
        print(f"Runtime status: {status}")

        if status == "READY":
            return

        if status in ("CREATE_FAILED", "UPDATE_FAILED", "DELETE_FAILED"):
            raise RuntimeError(
                f"Runtime deployment failed: "
                f"{response.get('failureReason', 'Unknown reason')}"
            )

        time.sleep(15)

    raise TimeoutError("Runtime did not become READY within 30 minutes.")


def wait_for_staging(client, runtime_id, version):
    print("Waiting for STAGING endpoint...")

    for attempt in range(120):
        response = client.get_agent_runtime_endpoint(
            agentRuntimeId=runtime_id,
            endpointName="STAGING",
        )

        status = response["status"]
        live_version = str(response.get("liveVersion", ""))

        print(
            f"STAGING status: {status}, "
            f"live version: {live_version}"
        )

        if status == "READY" and live_version == str(version):
            return

        if status in ("CREATE_FAILED", "UPDATE_FAILED", "DELETE_FAILED"):
            raise RuntimeError(
                f"STAGING update failed: "
                f"{response.get('failureReason', 'Unknown reason')}"
            )

        time.sleep(15)

    raise TimeoutError("STAGING did not become ready within 30 minutes.")


def main():
    region = os.environ["AWS_REGION"]
    runtime_arn = os.environ["AGENTCORE_RUNTIME_ARN"]
    image_uri = os.environ["IMAGE_URI"]

    runtime_id = runtime_arn.split("/")[-1]

    client = boto3.client(
        "bedrock-agentcore-control",
        region_name=region,
    )

    # Read the current runtime configuration.
    current = client.get_agent_runtime(
        agentRuntimeId=runtime_id
    )

    # Start with the new container image and existing execution role.
    update_params = {
        "agentRuntimeId": runtime_id,
        "agentRuntimeArtifact": {
            "containerConfiguration": {
                "containerUri": image_uri,
            }
        },
        "roleArn": current["roleArn"],
    }

    # Preserve other settings supported by UpdateAgentRuntime.
    update_shape = client.meta.service_model.operation_model(
        "UpdateAgentRuntime"
    ).input_shape

    for field in update_shape.members:
        if field in update_params:
            continue

        if field in current and current[field] is not None:
            update_params[field] = current[field]

    # Check that all required API parameters are present.
    missing = [
        field
        for field in update_shape.required_members
        if field not in update_params
    ]

    if missing:
        raise RuntimeError(
            f"Missing required AgentCore update parameters: {missing}"
        )

    print("Updating AgentCore runtime...")
    print(f"New image: {image_uri}")
    print(
        "Preserved configuration fields:",
        [field for field in update_params if field not in (
            "agentRuntimeId",
            "agentRuntimeArtifact",
            "roleArn",
        )],
    )

    response = client.update_agent_runtime(**update_params)

    version = response["agentRuntimeVersion"]
    print(f"New runtime version: {version}")

    # Wait until the new runtime version is ready.
    wait_for_runtime(client, runtime_id, version)

    # Update STAGING only. PROD is intentionally untouched.
    print("Updating STAGING endpoint...")

    client.update_agent_runtime_endpoint(
        agentRuntimeId=runtime_id,
        endpointName="STAGING",
        agentRuntimeVersion=version,
    )

    wait_for_staging(client, runtime_id, version)

    print("Deployment successful!")
    print(f"Runtime version: {version}")
    print("STAGING is ready.")
    print("PROD was not changed.")


if __name__ == "__main__":
    try:
        main()
    except (
        KeyError,
        ValueError,
        RuntimeError,
        TimeoutError,
        BotoCoreError,
        ClientError,
    ) as error:
        print(f"Deployment failed: {error}")
        sys.exit(1)
