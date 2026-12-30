import argparse
import json
import os
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR.parent / "config.json"

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

REGION = os.getenv("AWS_REGION", CONFIG["AWS_REGION"])

MODEL_PACKAGE_GROUP = os.getenv(
    "SAGEMAKER_MODEL_GROUP",
    CONFIG["SAGEMAKER_MODEL_GROUP"],
)

ROLE_ARN = os.getenv(
    "SAGEMAKER_EXECUTION_ROLE",
    CONFIG["SAGEMAKER_EXECUTION_ROLE"],
)

ENDPOINT_NAME = os.getenv(
    "SAGEMAKER_ENDPOINT_NAME",
    CONFIG["SAGEMAKER_ENDPOINT_NAME"],
)

MEMORY_MB = int(
    os.getenv("SAGEMAKER_MEMORY_MB", CONFIG["SAGEMAKER_MEMORY_MB"])
)

MAX_CONCURRENCY = int(
    os.getenv(
        "SAGEMAKER_MAX_CONCURRENCY",
        CONFIG["SAGEMAKER_MAX_CONCURRENCY"],
    )
)


def get_approved_package(sm_client, group_name: str, model_package_arn: str | None) -> dict:
    if model_package_arn:
        pkg = sm_client.describe_model_package(ModelPackageName=model_package_arn)
        status = pkg.get("ModelApprovalStatus")
        if status != "Approved":
            raise RuntimeError(
                f"Model package '{model_package_arn}' has status '{status}', expected 'Approved'."
            )
        return pkg

    resp = sm_client.list_model_packages(
        ModelPackageGroupName=group_name,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=10,
    )
    packages = resp.get("ModelPackageSummaryList", [])
    if not packages:
        raise RuntimeError(f"No Approved model packages found in group '{group_name}'.")

    return sm_client.describe_model_package(ModelPackageName=packages[0]["ModelPackageArn"])


def model_exists(sm_client, model_name: str) -> bool:
    try:
        sm_client.describe_model(ModelName=model_name)
        return True
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        msg = exc.response.get("Error", {}).get("Message", "")
        if code in ("ValidationException", "ResourceNotFound") or "Could not find model" in msg:
            return False
        raise


def endpoint_config_exists(sm_client, config_name: str) -> bool:
    try:
        sm_client.describe_endpoint_config(EndpointConfigName=config_name)
        return True
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        msg = exc.response.get("Error", {}).get("Message", "")
        if (
            code in ("ValidationException", "ResourceNotFound")
            or "Could not find endpoint configuration" in msg
        ):
            return False
        raise


def delete_and_wait_for_endpoint_gone(sm_client, endpoint_name: str, timeout_sec: int = 300) -> None:
    print(f"Endpoint '{endpoint_name}' is in Failed state; deleting before recreating...")
    sm_client.delete_endpoint(EndpointName=endpoint_name)

    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            desc = sm_client.describe_endpoint(EndpointName=endpoint_name)
            print(f"Waiting for deleted endpoint '{endpoint_name}' (status={desc['EndpointStatus']})...")
            time.sleep(10)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            msg = exc.response.get("Error", {}).get("Message", "")
            if code in ("ValidationException", "ResourceNotFound") or "Could not find endpoint" in msg:
                print(f"Endpoint '{endpoint_name}' deleted.")
                return
            raise

    raise TimeoutError(f"Timed out waiting for failed endpoint '{endpoint_name}' to be deleted.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Idempotently deploy an Approved SageMaker model package")
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", REGION))
    parser.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN", ROLE_ARN))
    parser.add_argument("--model-group", default=os.environ.get("MODEL_GROUP", MODEL_PACKAGE_GROUP))
    parser.add_argument(
        "--model-package-arn",
        default=os.environ.get("MODEL_PACKAGE_ARN") or None,
    )
    parser.add_argument("--endpoint-name", default=os.environ.get("ENDPOINT_NAME", ENDPOINT_NAME))
    parser.add_argument("--instance-type", default=os.environ.get("INSTANCE_TYPE") or None)
    parser.add_argument("--memory-mb", type=int, default=int(os.environ.get("MEMORY_MB", MEMORY_MB)))
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=int(os.environ.get("MAX_CONCURRENCY", MAX_CONCURRENCY)),
    )
    parser.add_argument(
        "--serverless",
        action="store_true",
        default=os.environ.get("SERVERLESS", "true").lower() in ("1", "true", "yes"),
    )
    args = parser.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)
    pkg = get_approved_package(sm, args.model_group, args.model_package_arn)
    pkg_arn = pkg["ModelPackageArn"]
    pkg_version = pkg.get("ModelPackageVersion", "unknown")

    model_name = f"retention-copilot-v{pkg_version}"
    endpoint_config_name = (
        f"{args.endpoint_name}-v{pkg_version}-m{args.memory_mb}-c{args.max_concurrency}"
    )

    print(f"Target approved package v{pkg_version}: {pkg_arn}")

    if model_exists(sm, model_name):
        print(f"Model '{model_name}' already exists; skipping create_model.")
    else:
        sm.create_model(
            ModelName=model_name,
            ExecutionRoleArn=args.role_arn,
            Containers=[{"ModelPackageName": pkg_arn}],
        )
        print(f"Created model '{model_name}'.")

    if args.serverless or not args.instance_type:
        variant = {
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InitialVariantWeight": 1.0,
            "ServerlessConfig": {
                "MemorySizeInMB": args.memory_mb,
                "MaxConcurrency": args.max_concurrency,
            },
        }
    else:
        variant = {
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InitialInstanceCount": 1,
            "InstanceType": args.instance_type,
            "InitialVariantWeight": 1.0,
        }

    if endpoint_config_exists(sm, endpoint_config_name):
        print(f"Endpoint config '{endpoint_config_name}' already exists; skipping create_endpoint_config.")
    else:
        sm.create_endpoint_config(
            EndpointConfigName=endpoint_config_name,
            ProductionVariants=[variant],
        )
        print(f"Created endpoint config '{endpoint_config_name}'.")

    endpoint_exists = False
    try:
        desc = sm.describe_endpoint(EndpointName=args.endpoint_name)
        current_status = desc["EndpointStatus"]
        if current_status == "Failed":
            delete_and_wait_for_endpoint_gone(sm, args.endpoint_name)
            endpoint_exists = False
        elif current_status == "InService":
            if desc.get("EndpointConfigName") == endpoint_config_name:
                print(
                    f"Endpoint '{args.endpoint_name}' already serves v{pkg_version} "
                    f"with config '{endpoint_config_name}'. Nothing to do."
                )
                return
            endpoint_exists = True
        else:
            raise RuntimeError(
                f"Endpoint '{args.endpoint_name}' is in transitional state '{current_status}' "
                f"and cannot be modified now."
            )
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code", "")
        message = exc.response.get("Error", {}).get("Message", "")
        if error_code in ("ValidationException", "ResourceNotFound") or "Could not find endpoint" in message:
            endpoint_exists = False
        else:
            raise

    if endpoint_exists:
        sm.update_endpoint(
            EndpointName=args.endpoint_name,
            EndpointConfigName=endpoint_config_name,
        )
        action = "updated"
    else:
        sm.create_endpoint(
            EndpointName=args.endpoint_name,
            EndpointConfigName=endpoint_config_name,
        )
        action = "created"

    sm.get_waiter("endpoint_in_service").wait(EndpointName=args.endpoint_name)
    final_desc = sm.describe_endpoint(EndpointName=args.endpoint_name)
    if final_desc.get("EndpointConfigName") != endpoint_config_name:
        raise RuntimeError(
            f"Endpoint is InService but still on '{final_desc.get('EndpointConfigName')}' "
            f"instead of '{endpoint_config_name}'. The update probably rolled back: "
            f"{final_desc.get('FailureReason', 'no failure reason reported')}"
        )
    print(
        f"Endpoint '{args.endpoint_name}' {action}; status={final_desc['EndpointStatus']}, "
        f"config={final_desc['EndpointConfigName']}"
    )


if __name__ == "__main__":
    main()