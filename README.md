# Dog breed classification with SageMaker

This project uses ImageNet-pretrained ResNet-18 with a new classification head for the Udacity dog image dataset. The supplied archive contains 133 breeds, with 6,680 training, 835 validation and 836 test images. The original splits are retained. The backbone is frozen (including batch-normalization statistics); the head is trained using Adam and cross-entropy. Validation loss selects both the tuning job and its best checkpoint. The held-out test split is used only in the final training job.

## Status and important limitations

The implementation is prepared, **not an executed course submission**. No AWS training, debugger report, endpoint, screenshots, accuracy, or prediction has been produced. Record real results in the section below after running the project.

AWS states that [SageMaker Debugger is no longer open to new customers](https://docs.aws.amazon.com/sagemaker/latest/dg/debugger-availability-change.html); confirm that the course lab can use it before spending credits. AWS also [limits legacy framework profiling](https://docs.aws.amazon.com/sagemaker/latest/dg/debugger-built-in-profiler-rules.html) to SDK <= 2.130.0 and PyTorch < 2.0. This project uses SDK 2.130.0 and PyTorch 1.12.0 for the course's Debugger report, rather than a current supported production stack. Old containers may no longer be available or receive security fixes; verify image availability, lab quotas and course requirements before running. AWS lists CloudWatch, TensorBoard and MLflow as modern alternatives, but those do not automatically satisfy the course's Debugger report requirement.

## Setup

1. Start the course lab and use **fresh** lab credentials through its supported authentication process. Previously shared credentials must be considered compromised and must not be reused. Do not put credentials, account identifiers, or personal information in code, resource names, screenshots, or commits.
2. Open a SageMaker Studio notebook with Python 3.8 or 3.9 and install `sagemaker==2.130.0` and `ipykernel` in its environment. This legacy SDK may not work with current Python versions. Use the existing lab execution role and an existing S3 bucket in `us-east-1`; the role needs SageMaker, S3, CloudWatch Logs, and required ECR permissions. The training container must be able to download torchvision's pretrained ResNet-18 weights. Check internet access and image availability with the lab instructions; do not silently replace pretrained weights.
3. Extract the provided `dogImages.zip` locally in the notebook's working directory. Expected folders are `dogImages/train/<breed>/`, `dogImages/valid/<breed>/`, and `dogImages/test/<breed>/`. Never commit the dataset. Open `train_and_deploy.ipynb`, set the role ARN, bucket, region, and data path in its setup cell, and execute stages in order. Uploading the data incurs S3 charges.
4. Obtain explicit approval **before each billable tuning, training, or endpoint stage**. The notebook creates no AWS jobs until its stage cells are run. If a call is interrupted or its outcome is uncertain, check the SageMaker console before retrying.

## Costs and safeguards

The configured tuning run has **two sequential** `ml.g4dn.xlarge` jobs, each with a one-hour maximum runtime. Final profiled training adds one such job, also capped at one hour. Inference uses one `ml.m5.large` until deletion; there is no automatic spend cap on an endpoint. Storage, S3 requests, logs, profiling, data transfer, startup and other charges may also apply. Check current [SageMaker pricing](https://aws.amazon.com/sagemaker/ai/pricing/) and lab quotas for `us-east-1`: estimate training as up to three instance-hours times the current training rate, plus endpoint runtime times its hosting rate and additional charges. Confirm this estimate and remaining credit (the course budget is $25 total) before approval; runtime limits are **not a dollar cap**. Do not start a resource if the estimate or lab permissions are unclear.

## Tuning and final training

`workflow.start_tuning` searches learning rate from `0.0001` to `0.01` and weight decay from `0.00001` to `0.01`, both logarithmically, minimizing logged `validation_loss`. Each trial runs at most three epochs with batch size 32. The notebook displays the best training job; `start_profiled_training` retrieves and prints its actual selected hyperparameters and launches a separate job with those values.

`train_model.py` prints training and validation loss/accuracy each epoch and evaluates the best checkpoint on the test split at the end of the final job. The model artifact stores the class mapping and state dictionary. Its inference handler accepts JPEG or PNG and returns a JSON class name and probability. `hpo.py` is a local wrapper around the same training entry point; the SageMaker workflow uses `train_model.py` directly for both stages to ensure the deployed model has the same inference code.

## Debugging and profiler report

The final job configures Debugger's `losses` collection and the built-in `ProfilerReport` rule. Look in the training job's CloudWatch logs for losses, accuracy and test results. The notebook prints the report's S3 prefix; after the rule finishes, find `profiler-report.html` beneath `rule-output/ProfilerReport-*/profiler-output/`. Download the report and its associated files from that prefix using the S3 console or the [AWS instructions](https://docs.aws.amazon.com/sagemaker/latest/dg/debugger-profiling-report-download.html). Inspect CPU/GPU utilization, bottlenecks and triggered rules, then document actual observations below. Save the real report and course-required screenshots separately; do not fabricate them.

## Deployment and cleanup

The notebook deploys the completed final job, sends one local test image to the endpoint, prints the returned JSON, and requests endpoint and endpoint-configuration deletion in a `finally` block. Capture the required active endpoint screenshot before deleting it if the rubric requires one; for that, use the SageMaker console or modify the interactive sequence deliberately. The convenience function deletes immediately after prediction.

**Always verify cleanup in the SageMaker console**, especially if deployment fails before returning a predictor, the notebook stops, or a delete call fails. Delete only the resources created for this project: its endpoint, endpoint configuration and SageMaker model; cancel any active tuning/training jobs as appropriate. Model artifacts, profiler data, dataset copies and CloudWatch logs remain after endpoint deletion and may incur storage charges. Retain the report/evidence needed for the submission, then remove only project-owned data when no longer needed, following lab rules. The execution role and bucket may be shared: do not delete them.

## Results

- Selected hyperparameters and validation metric: **not yet measured**.
- Test loss and accuracy: **not yet measured**.
- Profiler report and observations: **not yet generated**.
- Endpoint prediction and required screenshots: **not yet generated**.
