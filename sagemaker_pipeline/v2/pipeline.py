import boto3
from sagemaker import image_uris
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import (
    ConditionEquals,
    ConditionGreaterThanOrEqualTo,
)
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import (
    ParameterFloat,
    ParameterInteger,
    ParameterString,
)
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

REGION = "eu-north-1"
BUCKET = "churn-retention-dataset"
PREFIX = "sagemaker-data"
ROLE = "arn:aws:iam::445380328453:role/service-role/AmazonSageMakerAdminIAMExecutionRole_2"
MODEL_GROUP = "retention-copilot-churn"
PIPELINE_NAME = "retention-copilot-retrain-serverless"


def build_pipeline() -> Pipeline:
    boto_session = boto3.Session(region_name=REGION)
    pipeline_session = PipelineSession(boto_session=boto_session, default_bucket=BUCKET)

    xgb_image = image_uris.retrieve(
        framework="xgboost",
        region=REGION,
        version="1.7-1",
        instance_type="ml.m5.large",
    )

    # Pipeline parameters
    train_data_uri = ParameterString(
        name="TrainDataUri",
        default_value=f"s3://{BUCKET}/{PREFIX}/train.csv",
    )
    validation_data_uri = ParameterString(
        name="ValidationDataUri",
        default_value=f"s3://{BUCKET}/{PREFIX}/validation.csv",
    )
    test_data_uri = ParameterString(
        name="TestDataUri",
        default_value=f"s3://{BUCKET}/{PREFIX}/test.csv",
    )
    min_roc_auc = ParameterFloat(
        name="MinRocAuc",
        default_value=0.84,
    )
    model_approval_status = ParameterString(
        name="ModelApprovalStatus",
        default_value="PendingManualApproval",
    )
    deploy_endpoint = ParameterString(
        name="DeployEndpoint",
        default_value="no",  # "yes" or "no"
    )
    endpoint_name = ParameterString(
        name="EndpointName",
        default_value="retention-copilot-churn-serverless",
    )
    serverless_memory_mb = ParameterInteger(
        name="ServerlessMemoryMB",
        default_value=2048,
    )
    serverless_max_concurrency = ParameterInteger(
        name="ServerlessMaxConcurrency",
        default_value=5,
    )

    # 1. Training Step
    xgb_estimator = Estimator(
        image_uri=xgb_image,
        role=ROLE,
        instance_count=1,
        instance_type="ml.m5.large",
        output_path=f"s3://{BUCKET}/sagemaker-output/pipeline-models/",
        sagemaker_session=pipeline_session,
        hyperparameters={
            "objective": "binary:logistic",
            "num_round": 200,
            "max_depth": 3,
            "eta": 0.03,
            "subsample": 0.8,
            "colsample_bytree": 1.0,
            "scale_pos_weight": 1,
            "eval_metric": "auc",
            "seed": 42,
        },
    )

    step_train = TrainingStep(
        name="TrainXGBoostModel",
        step_args=xgb_estimator.fit(
            inputs={
                "train": TrainingInput(s3_data=train_data_uri, content_type="text/csv"),
                "validation": TrainingInput(
                    s3_data=validation_data_uri, content_type="text/csv"
                ),
            }
        ),
    )

    # 2. Evaluation Step (runs in XGBoost container)
    eval_processor = ScriptProcessor(
        image_uri=xgb_image,
        command=["python3"],
        role=ROLE,
        instance_type="ml.m5.large",
        instance_count=1,
        sagemaker_session=pipeline_session,
    )

    evaluation_report = PropertyFile(
        name="ChurnEvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )

    model_tar_s3_uri = step_train.properties.ModelArtifacts.S3ModelArtifacts

    eval_args = eval_processor.run(
        code="evaluate_model.py",
        inputs=[
            ProcessingInput(
                source=model_tar_s3_uri,
                destination="/opt/ml/processing/model",
            ),
            ProcessingInput(
                source=test_data_uri,
                destination="/opt/ml/processing/test",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/evaluation",
            ),
        ],
        arguments=[
            "--model-tar", "/opt/ml/processing/model/model.tar.gz",
            "--test-csv", "/opt/ml/processing/test/test.csv",
            "--output-dir", "/opt/ml/processing/evaluation",
        ],
    )

    step_eval = ProcessingStep(
        name="EvaluateXGBoostModel",
        step_args=eval_args,
        property_files=[evaluation_report],
    )

    # 3. Register Model with Evaluation Metrics
    eval_s3_uri = Join(
        on="/",
        values=[
            step_eval.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri,
            "evaluation.json",
        ],
    )

    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=eval_s3_uri,
            content_type="application/json",
        )
    )

    model_for_registry = Model(
        image_uri=xgb_image,
        model_data=model_tar_s3_uri,
        role=ROLE,
        sagemaker_session=pipeline_session,
    )

    step_register = ModelStep(
        name="RegisterXGBoostModel",
        step_args=model_for_registry.register(
            content_types=["text/csv"],
            response_types=["text/csv"],
            inference_instances=["ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=MODEL_GROUP,
            approval_status=model_approval_status,
            model_metrics=model_metrics,
            description="Retrained XGBoost churn model passing ROC-AUC quality gate",
        ),
    )

    # 4. Optional Serverless Endpoint Deployment Step (lightweight ml.t3.medium)
    deploy_processor = SKLearnProcessor(
        framework_version="1.2-1",
        role=ROLE,
        instance_type="ml.t3.medium",
        instance_count=1,
        sagemaker_session=pipeline_session,
    )

    deploy_args = deploy_processor.run(
        code="deploy_endpoint.py",
        arguments=[
            "--region", REGION,
            "--role-arn", ROLE,
            "--image-uri", xgb_image,
            "--model-data-url", model_tar_s3_uri,
            "--endpoint-name", endpoint_name,
            "--memory-size-mb", serverless_memory_mb.to_string(),
            "--max-concurrency", serverless_max_concurrency.to_string(),
        ],
    )

    step_deploy_endpoint = ProcessingStep(
        name="DeployServerlessEndpoint",
        step_args=deploy_args,
        depends_on=[step_register],
    )

    step_deploy_gate = ConditionStep(
        name="CheckDeployEndpointFlag",
        conditions=[
            ConditionEquals(
                left=deploy_endpoint,
                right="yes",
            )
        ],
        if_steps=[step_deploy_endpoint],
        else_steps=[],
        depends_on=[step_register],
    )

    roc_auc_value = JsonGet(
        step_name=step_eval.name,
        property_file=evaluation_report,
        json_path="binary_classification_metrics.roc_auc.value",
    )

    step_auc_gate = ConditionStep(
        name="CheckRocAucThreshold",
        conditions=[
            ConditionGreaterThanOrEqualTo(
                left=roc_auc_value,
                right=min_roc_auc,
            )
        ],
        if_steps=[step_register, step_deploy_gate],
        else_steps=[],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[
            train_data_uri,
            validation_data_uri,
            test_data_uri,
            min_roc_auc,
            model_approval_status,
            deploy_endpoint,
            endpoint_name,
            serverless_memory_mb,
            serverless_max_concurrency,
        ],
        steps=[step_train, step_eval, step_auc_gate],
        sagemaker_session=pipeline_session,
    )


if __name__ == "__main__":
    pipeline = build_pipeline()
    pipeline.upsert(role_arn=ROLE)
    print(f"Upserted pipeline '{PIPELINE_NAME}' successfully.")