import argparse
import json
import os
from pathlib import Path

import boto3

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR.parent / "config.json"

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

REGION = os.getenv("AWS_REGION", CONFIG["AWS_REGION"])
PIPELINE_NAME = os.getenv(
    "SAGEMAKER_PIPELINE_NAME",
    CONFIG["SAGEMAKER_PIPELINE_NAME"],
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start SageMaker pipeline execution")
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--pipeline-name", default=PIPELINE_NAME)
    args = parser.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)

    resp = sm.start_pipeline_execution(PipelineName=args.pipeline_name)
    print(f"Started execution: {resp['PipelineExecutionArn']}")


if __name__ == "__main__":
    main()