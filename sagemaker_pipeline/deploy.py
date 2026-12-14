import argparse
import time

import boto3
from botocore.exceptions import ClientError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", required=True)
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--image-uri", required=True)
    parser.add_argument("--model-data-url", required=True)
    parser.add_argument("--endpoint-name", required=True)
    parser.add_argument("--instance-type", default=None)
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--max-concurrency", type=int, default=5)
    parser.add_argument("--serverless", action="store_true", default=True)
    args = parser.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)
    ts = time.strftime("%Y%m%d-%H%M%S")
    model_name = f"retention-xgb-model-{ts}"
    endpoint_config_name = f"retention-xgb-epc-{ts}"

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": args.image_uri,
            "ModelDataUrl": args.model_data_url,
        },
        ExecutionRoleArn=args.role_arn,
    )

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

    sm.create_endpoint_config(
        EndpointConfigName=endpoint_config_name,
        ProductionVariants=[variant],
    )

    endpoint_exists = False
    try:
        desc = sm.describe_endpoint(EndpointName=args.endpoint_name)
        endpoint_exists = True
        current_status = desc["EndpointStatus"]
        if current_status not in ("InService", "Failed"):
            raise RuntimeError(
                f"Endpoint '{args.endpoint_name}' is in state '{current_status}' and cannot be updated now."
            )
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code", "")
        message = exc.response.get("Error", {}).get("Message", "")
        if error_code == "ValidationException" and "Could not find endpoint" in message:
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
    print(
        f"Endpoint '{args.endpoint_name}' {action}; status={final_desc['EndpointStatus']}, "
        f"config={final_desc['EndpointConfigName']}"
    )


if __name__ == "__main__":
    main()