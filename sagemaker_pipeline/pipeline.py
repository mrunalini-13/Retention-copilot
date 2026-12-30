"""
Retention Copilot - XGBoost retraining pipeline (SageMaker Python SDK v3)

Requires:  pip install "sagemaker>=3.0.0,<4"
Files in the same folder: pipeline.py, evaluate.py

  TrainXGBoost -> EvaluateXGBoost -> CheckAUC -> RegisterXGBoost

`python pipeline.py` validates the definition and upserts it. It does NOT start a run.
"""
import json
import os
from pathlib import Path

import boto3
from sagemaker.core import image_uris
from sagemaker.core.model_metrics import MetricsSource, ModelMetrics
from sagemaker.core.processing import Processor
from sagemaker.core.shapes import (
    ProcessingInput,
    ProcessingOutput,
    ProcessingS3Input,
    ProcessingS3Output,
)
from sagemaker.core.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.core.workflow.functions import JsonGet
from sagemaker.core.workflow.parameters import ParameterFloat, ParameterString
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.core.workflow.properties import PropertyFile
from sagemaker.mlops.workflow.condition_step import ConditionStep
from sagemaker.mlops.workflow.model_step import ModelStep
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.mlops.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.serve import ModelBuilder
from sagemaker.train import ModelTrainer
from sagemaker.train.configs import Compute, InputData, OutputDataConfig

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CONFIG_PATH = BASE_DIR.parent / "config.json"

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

REGION = os.getenv(
    "AWS_REGION",
    CONFIG["AWS_REGION"],
)

BUCKET = os.getenv(
    "SAGEMAKER_BUCKET",
    CONFIG["SAGEMAKER_BUCKET"],
)

PREFIX = os.getenv(
    "SAGEMAKER_DATA_PREFIX",
    CONFIG["SAGEMAKER_DATA_PREFIX"],
)

ROLE = os.getenv(
    "SAGEMAKER_EXECUTION_ROLE",
    CONFIG["SAGEMAKER_EXECUTION_ROLE"],
)

MODEL_GROUP = os.getenv(
    "SAGEMAKER_MODEL_GROUP",
    CONFIG["SAGEMAKER_MODEL_GROUP"],
)

PIPELINE_NAME = os.getenv(
    "SAGEMAKER_PIPELINE_NAME",
    CONFIG["SAGEMAKER_PIPELINE_NAME"],
)

INSTANCE_TYPE = os.getenv(
    "SAGEMAKER_INSTANCE_TYPE",
    CONFIG["SAGEMAKER_INSTANCE_TYPE"],
)

XGBOOST_VERSION = os.getenv(
    "SAGEMAKER_XGBOOST_VERSION",
    CONFIG["SAGEMAKER_XGBOOST_VERSION"],
)

MIN_ROC_AUC = float(
    os.getenv(
        "SAGEMAKER_MIN_ROC_AUC",
        CONFIG["SAGEMAKER_MIN_ROC_AUC"],
    )
)

MODEL_APPROVAL_STATUS = os.getenv(
    "SAGEMAKER_MODEL_APPROVAL_STATUS",
    CONFIG["SAGEMAKER_MODEL_APPROVAL_STATUS"],
)

OUTPUT_PREFIX = os.getenv(
    "SAGEMAKER_OUTPUT_PREFIX",
    CONFIG["SAGEMAKER_OUTPUT_PREFIX"],
)

EVAL_SCRIPT_LOCAL = BASE_DIR / "evaluate.py"


def _upload_eval_script_to_s3(boto_session: boto3.Session) -> str:
    s3_client = boto_session.client("s3")
    eval_key = f"{PREFIX}/scripts/evaluate.py"
    s3_client.upload_file(str(EVAL_SCRIPT_LOCAL), BUCKET, eval_key)
    return f"s3://{BUCKET}/{eval_key}"


def build_pipeline() -> Pipeline:
    boto_session = boto3.Session(region_name=REGION)
    pipeline_session = PipelineSession(boto_session=boto_session, default_bucket=BUCKET)

    eval_script_s3 = _upload_eval_script_to_s3(boto_session)

    xgb_image = image_uris.retrieve(
        framework="xgboost",
        region=REGION,
        version=XGBOOST_VERSION,
        py_version="py3",
        instance_type=INSTANCE_TYPE,
    )

    # -----------------------------------------------------------------------
    # Parameters
    # -----------------------------------------------------------------------
    train_uri = ParameterString("TrainDataUri", default_value=f"s3://{BUCKET}/{PREFIX}/train.csv")
    val_uri = ParameterString("ValidationDataUri", default_value=f"s3://{BUCKET}/{PREFIX}/validation.csv")
    test_uri = ParameterString("TestDataUri", default_value=f"s3://{BUCKET}/{PREFIX}/test.csv")
    min_auc = ParameterFloat("MinRocAuc", default_value=MIN_ROC_AUC)
    approval_status = ParameterString("ModelApprovalStatus", default_value=MODEL_APPROVAL_STATUS)

    # -----------------------------------------------------------------------
    # 1. Train (ModelTrainer replaces Estimator in v3)
    # -----------------------------------------------------------------------
    xgb_trainer = ModelTrainer(
        training_image=xgb_image,
        compute=Compute(instance_type=INSTANCE_TYPE, instance_count=1),
        output_data_config=OutputDataConfig(s3_output_path=f"s3://{BUCKET}/{OUTPUT_PREFIX}/"),
        hyperparameters={
            "objective": "binary:logistic",
            "num_round": "200",
            "max_depth": "3",
            "eta": "0.03",
            "subsample": "0.8",
            "colsample_bytree": "1.0",
            "scale_pos_weight": "1",
            "eval_metric": "auc",
            "seed": "42",
        },
        sagemaker_session=pipeline_session,
        role=ROLE,
    )

    step_train = TrainingStep(
        name="TrainXGBoost",
        step_args=xgb_trainer.train(
            input_data_config=[
                InputData(channel_name="train", data_source=train_uri, content_type="text/csv"),
                InputData(channel_name="validation", data_source=val_uri, content_type="text/csv"),
            ]
        ),
    )

    model_artifacts_uri = step_train.properties.ModelArtifacts.S3ModelArtifacts

    # -----------------------------------------------------------------------
    # 2. Evaluate (same XGBoost image)
    # -----------------------------------------------------------------------
    eval_processor = Processor(
        image_uri=xgb_image,
        entrypoint=["python3"],
        instance_type=INSTANCE_TYPE,
        instance_count=1,
        sagemaker_session=pipeline_session,
        role=ROLE,
    )

    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )

    eval_output_prefix = f"s3://{BUCKET}/{OUTPUT_PREFIX}/evaluation"

    step_eval = ProcessingStep(
        name="EvaluateXGBoost",
        step_args=eval_processor.run(
            inputs=[
                ProcessingInput(
                    input_name="model",
                    s3_input=ProcessingS3Input(
                        s3_uri=model_artifacts_uri,
                        local_path="/opt/ml/processing/model",
                        s3_data_type="S3Prefix",
                        s3_input_mode="File",
                    ),
                ),
                ProcessingInput(
                    input_name="test",
                    s3_input=ProcessingS3Input(
                        s3_uri=test_uri,
                        local_path="/opt/ml/processing/test",
                        s3_data_type="S3Prefix",
                        s3_input_mode="File",
                    ),
                ),
                ProcessingInput(
                    input_name="eval_script",
                    s3_input=ProcessingS3Input(
                        s3_uri=eval_script_s3,
                        local_path="/opt/ml/processing/code",
                        s3_data_type="S3Prefix",
                        s3_input_mode="File",
                    ),
                ),
            ],
            outputs=[
                ProcessingOutput(
                    output_name="evaluation",
                    s3_output=ProcessingS3Output(
                        s3_uri=eval_output_prefix,
                        local_path="/opt/ml/processing/evaluation",
                        s3_upload_mode="EndOfJob",
                    ),
                ),
            ],
            arguments=[
                "/opt/ml/processing/code/evaluate.py",
                "--model-tar", "/opt/ml/processing/model/model.tar.gz",
                "--test-csv", "/opt/ml/processing/test/test.csv",
                "--output-dir", "/opt/ml/processing/evaluation",
            ],
        ),
        property_files=[evaluation_report],
    )

    # -----------------------------------------------------------------------
    # 3. Register in Model Registry with metrics (ModelBuilder.register in v3)
    # -----------------------------------------------------------------------
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=f"{eval_output_prefix}/evaluation.json",
            content_type="application/json",
        )
    )

    model_builder = ModelBuilder(
        image_uri=xgb_image,
        s3_model_data_url=model_artifacts_uri,
        role_arn=ROLE,
        sagemaker_session=pipeline_session,
    )

    step_register = ModelStep(
        name="RegisterXGBoost",
        step_args=model_builder.register(
            content_types=["text/csv"],
            response_types=["text/csv"],
            inference_instances=[INSTANCE_TYPE],
            transform_instances=[INSTANCE_TYPE],
            model_package_group_name=MODEL_GROUP,
            approval_status=approval_status,
            model_metrics=model_metrics,
        ),
    )

    # -----------------------------------------------------------------------
    # 4. Quality gate
    # -----------------------------------------------------------------------
    step_gate = ConditionStep(
        name="CheckAUC",
        conditions=[
            ConditionGreaterThanOrEqualTo(
                left=JsonGet(
                    step_name=step_eval.name,
                    property_file=evaluation_report,
                    json_path="binary_classification_metrics.roc_auc.value",
                ),
                right=min_auc,
            )
        ],
        if_steps=[step_register],
        else_steps=[],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[
            train_uri,
            val_uri,
            test_uri,
            min_auc,
            approval_status,
        ],
        steps=[step_train, step_eval, step_gate],
        sagemaker_session=pipeline_session,
    )


if __name__ == "__main__":
    pipeline = build_pipeline()
    json.loads(pipeline.definition())
    print("Pipeline definition is well-formed.")

    pipeline.upsert(role_arn=ROLE)
    print(f"Pipeline '{PIPELINE_NAME}' upserted. Not started.")