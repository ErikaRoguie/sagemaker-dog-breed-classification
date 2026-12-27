import importlib.util
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def workflow(monkeypatch):
    class Capture:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs = args, kwargs

    class ProfilerRule:
        @staticmethod
        def sagemaker(value):
            return value

    class Tuner(Capture):
        def fit(self, inputs, wait):
            self.inputs, self.wait = inputs, wait

    boto3 = types.ModuleType("boto3")
    sage = types.ModuleType("sagemaker")
    debugger = types.ModuleType("sagemaker.debugger")
    pytorch = types.ModuleType("sagemaker.pytorch")
    tuner = types.ModuleType("sagemaker.tuner")
    debugger.CollectionConfig = debugger.DebuggerHookConfig = Capture
    debugger.ProfilerRule = ProfilerRule
    debugger.rule_configs = types.SimpleNamespace(ProfilerReport=lambda: "report")
    pytorch.PyTorch = Capture
    tuner.ContinuousParameter = Capture
    tuner.HyperparameterTuner = Tuner
    for name, module in (("boto3", boto3), ("sagemaker", sage),
                         ("sagemaker.debugger", debugger), ("sagemaker.pytorch", pytorch),
                         ("sagemaker.tuner", tuner)):
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        "workflow_test_module", Path(__file__).resolve().parents[1] / "workflow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tuning_excludes_test_split_and_limits_concurrency(workflow):
    channels = {"train": "train", "validation": "valid", "test": "test"}
    tuner = workflow.start_tuning("role", object(), "s3://bucket/output", channels)
    assert tuner.inputs == {"train": "train", "validation": "valid"}
    assert tuner.kwargs["max_jobs"] == 2
    assert tuner.kwargs["max_parallel_jobs"] == 1
    assert set(tuner.kwargs["hyperparameter_ranges"]) == {"learning-rate", "weight-decay"}
    assert tuner.wait is False


def test_upload_checks_all_splits_before_upload(workflow, tmp_path):
    for split in ("train", "valid", "test"):
        directory = tmp_path / split / ("different" if split == "test" else "breed")
        directory.mkdir(parents=True)
        (directory / "image.jpg").write_bytes(b"image")
    calls = []
    session = types.SimpleNamespace(upload_data=lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="do not match"):
        workflow.upload_data(tmp_path, "bucket", "prefix", session)
    assert calls == []


def test_incomplete_tuning_never_launches_training(workflow):
    client = types.SimpleNamespace(
        describe_hyper_parameter_tuning_job=lambda **kwargs: {
            "HyperParameterTuningJobStatus": "InProgress"})
    session = types.SimpleNamespace(sagemaker_client=client)
    with pytest.raises(ValueError, match="Tuning must complete"):
        workflow.start_profiled_training("role", session, "s3://bucket/output", {}, "tuning")
