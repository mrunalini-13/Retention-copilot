import argparse
import os

import boto3

REGION = "eu-north-1"
PIPELINE_NAME = "retention-copilot-churn-retraining-v3"


def main() -> None:
    parser = argparse.ArgumentParser(description="Start SageMaker pipeline execution")
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", REGION))
    parser.add_argument("--pipeline-name", default=os.environ.get("PIPELINE_NAME", PIPELINE_NAME))
    parser.add_argument("--deploy-endpoint", default=os.environ.get("DEPLOY_ENDPOINT", "no"))
    args = parser.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)

    resp = sm.start_pipeline_execution(
        PipelineName=args.pipeline_name,
        PipelineParameters=[
            {"Name": "DeployEndpoint", "Value": args.deploy_endpoint},
        ],
    )
    print(f"Started execution: {resp['PipelineExecutionArn']}")


if __name__ == "__main__":
    main()