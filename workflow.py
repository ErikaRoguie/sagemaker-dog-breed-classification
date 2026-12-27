"""Explicit, separately invoked stages of the SageMaker course project."""
from pathlib import Path

import boto3
import sagemaker
from sagemaker.debugger import CollectionConfig, DebuggerHookConfig, ProfilerRule, rule_configs
from sagemaker.pytorch import PyTorch
from sagemaker.tuner import ContinuousParameter, HyperparameterTuner


SOURCE = str(Path(__file__).resolve().with_name("train_model.py"))
INSTANCE = "ml.g4dn.xlarge"
METRICS = [{"Name": "validation_loss", "Regex": r"validation_loss=([0-9.]+)"}]


def session(region):
    return sagemaker.Session(boto_session=boto3.Session(region_name=region))


def upload_data(data_dir, bucket, prefix, sm_session):
    root = Path(data_dir)
    split_dirs = {channel: root / directory for channel, directory in
                  (("train", "train"), ("validation", "valid"), ("test", "test"))}
    classes = None
    for channel, directory in split_dirs.items():
        if not directory.is_dir():
            raise ValueError(f"Missing {channel} directory: {directory}")
        present = {p.name for p in directory.iterdir() if p.is_dir()}
        if not present or (classes is not None and present != classes):
            raise ValueError(f"Class directories are empty or do not match in {directory}")
        for name in present:
            if not any(p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                       for p in (directory / name).iterdir()):
                raise ValueError(f"No images in {directory / name}")
        classes = present
    return {channel: sm_session.upload_data(str(directory), bucket=bucket,
                                            key_prefix=f"{prefix}/{channel}")
            for channel, directory in split_dirs.items()}


def estimator(role, sm_session, output_path, hyperparameters, debug=False):
    options = {}
    if debug:
        options["debugger_hook_config"] = DebuggerHookConfig(
            s3_output_path=output_path,
            collection_configs=[CollectionConfig(name="losses", parameters={"save_interval": "50"})])
        options["rules"] = [ProfilerRule.sagemaker(rule_configs.ProfilerReport())]
    return PyTorch(
        entry_point=SOURCE, role=role, instance_count=1, instance_type=INSTANCE,
        framework_version="1.12.0", py_version="py38", sagemaker_session=sm_session,
        output_path=output_path, hyperparameters=hyperparameters,
        metric_definitions=METRICS, max_run=3600, base_job_name="dog-breed",
        **options,
    )


def start_tuning(role, sm_session, output_path, channels):
    job = estimator(role, sm_session, output_path,
                    {"epochs": 3, "batch-size": 32, "debug": 0})
    tuner = HyperparameterTuner(
        job, objective_metric_name="validation_loss", objective_type="Minimize",
        hyperparameter_ranges={
            "learning-rate": ContinuousParameter(0.0001, 0.01, scaling_type="Logarithmic"),
            "weight-decay": ContinuousParameter(0.00001, 0.01, scaling_type="Logarithmic"),
        },
        metric_definitions=METRICS, max_jobs=2, max_parallel_jobs=1,
    )
    tuner.fit({"train": channels["train"], "validation": channels["validation"]}, wait=False)
    return tuner


def start_profiled_training(role, sm_session, output_path, channels, tuning_job):
    client = sm_session.sagemaker_client
    tuning = client.describe_hyper_parameter_tuning_job(HyperParameterTuningJobName=tuning_job)
    best = tuning.get("BestTrainingJob")
    if tuning["HyperParameterTuningJobStatus"] != "Completed" or not best:
        raise ValueError("Tuning must complete successfully and have a best training job.")
    description = client.describe_training_job(TrainingJobName=best["TrainingJobName"])
    values = description["HyperParameters"]
    hyperparameters = {
        "learning-rate": float(values["learning-rate"]),
        "weight-decay": float(values["weight-decay"]),
        "epochs": 3, "batch-size": 32, "debug": 1,
    }
    print("Selected hyperparameters:", hyperparameters)
    job = estimator(role, sm_session, output_path, hyperparameters, debug=True)
    job.fit(channels, wait=False)
    return job


def deploy_and_predict(training_job, sm_session, image_path, endpoint_name):
    """Deploy the completed job, invoke once and delete the endpoint/config."""
    job = PyTorch.attach(training_job, sagemaker_session=sm_session)
    predictor = job.deploy(initial_instance_count=1, instance_type="ml.m5.large",
                           endpoint_name=endpoint_name)
    try:
        path = Path(image_path)
        content_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        response = sm_session.boto_session.client("sagemaker-runtime").invoke_endpoint(
            EndpointName=endpoint_name, ContentType=content_type, Accept="application/json",
            Body=path.read_bytes())
        return response["Body"].read().decode("utf-8")
    finally:
        predictor.delete_endpoint(delete_endpoint_config=True)
