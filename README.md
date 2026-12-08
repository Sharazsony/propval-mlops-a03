# PropVal Analytics - MLOps Assignment 03

[![CI](https://github.com/Sharazsony/propval-mlops-a03/actions/workflows/ci.yml/badge.svg)](https://github.com/Sharazsony/propval-mlops-a03/actions/workflows/ci.yml)

End-to-end residential valuation system for California census block groups.
The project has three layers:

1. Airflow DAGs (Astro) for retraining, champion-challenger promotion and scheduled batch scoring.
2. A FastAPI service with a slim Streamlit card and an automated test client.
3. AWS deployment with SageMaker Serverless, a containerized API on EC2, and a Lambda proxy.

The model is trained on `sklearn.datasets.fetch_california_housing` with
`random_state=42` and predicts `MedHouseVal` (hundreds of thousands of dollars).

## Repository layout

```
propval-mlops-a03/
├── dags/                  Airflow DAGs
├── include/ml/            Data split, preprocessing, training, evaluation
├── app/                   FastAPI service and Pydantic schemas
├── frontend/app.py        Streamlit card (HTTP only, never imports joblib)
├── client/test_client.py  Automated endpoint checks
├── aws/                   SageMaker, EC2, Lambda and teardown scripts
├── terraform/             EC2 + IAM + Lambda infrastructure
├── docs/aws-runbook.md    Copy-paste AWS runbook (steps 0-9)
├── data/                  Generated CSV splits (not committed)
├── artifacts/             Champion model, metrics and logs (not committed)
├── Dockerfile             Multi-stage image (Astro runtime + lean API target)
└── README.md
```

## 1. Prerequisites

- Python 3.12 and Docker
- Astro CLI for local Airflow
- AWS CLI v2 and Terraform >= 1.5 for the cloud layer
- An AWS account that is still inside Free Tier limits

Create the local virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r starter-requirements.txt
```

## 2. Starter kit and champion v1.0

Generate the deterministic 60/20/10/10 dataset split and train the baseline
Ridge model. Run these from the repository root:

```bash
python include/ml/load_data.py --output-dir data --seed 42

python include/ml/train.py \
  --data-path data/baseline_train.csv \
  --model-name ridge \
  --output-path artifacts/champion/model.joblib

python include/ml/evaluate.py \
  --model-path artifacts/champion/model.joblib \
  --eval-path data/eval_holdout.csv \
  --metrics-path artifacts/champion/metrics.json \
  --model-version 1.0.0 \
  --model-family Ridge
```

`artifacts/champion/metrics.json` now contains the model version, family,
feature list, RMSE, MAE and R2 used by the API and the promotion DAG.

## 3. Airflow with Astro

The repository already contains the Astro project. Start the local stack:

```bash
astro dev start
```

Open http://localhost:8080 and confirm both DAGs import without errors:
`retrain_and_promote_pipeline` (daily) and `batch_scoring_pipeline`
(`0 */6 * * *`).

## 4. Local FastAPI and Streamlit

Copy the environment template if you want to override defaults:

```bash
cp .env.example .env
```

Start the API on port 8000:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Useful URLs:

- Swagger UI: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

Start the Streamlit card in a second terminal:

```bash
streamlit run frontend/app.py --server.port 8501
```

The card reads `API_BASE_URL` (default `http://127.0.0.1:8000`) and calls the
API over HTTP only. To point it at EC2:

```bash
API_BASE_URL=http://<EC2_PUBLIC_IP>:8000 streamlit run frontend/app.py --server.port 8501
```

### Automated test client

With the API running:

```bash
python client/test_client.py --base-url http://127.0.0.1:8000
```

The script checks `/health`, `/model/info`, three valid `/predict` calls, one
invalid `/predict` expecting HTTP 422, `/predict/batch` with three records,
`/stats` and `/model/reload`. It prints a PASS/FAIL table with status codes and
latency, and exits with code 1 if any check fails.

## 5. Docker image

Build only the lean API stage:

```bash
docker build --target api -t propval-api:1.0 .
```

Run it locally:

```bash
docker run --rm -p 8000:8000 propval-api:1.0
```

Then verify with `python client/test_client.py --base-url http://127.0.0.1:8000`.

## 6. AWS deployment

All resources live in `ap-southeast-2`. The complete step-by-step procedure,
with the expected output and the report screenshot for each step, is in
`docs/aws-runbook.md`. Keep everything in the Free Tier, capture the
screenshots you need, then run the teardown steps in section 6.5.

### 6.1 Terraform infrastructure

The repository must be public on GitHub and pushed before `terraform apply`,
because the instance clones it at boot. Terraform renders
`aws/ec2_user_data.sh` with `templatefile()` and passes `repo_url`, so the
script does not need editing. The defaults are in `terraform/variables.tf`:

| Variable | Default | Purpose |
|----------|---------|---------|
| `repo_url` | none (required) | Public repo cloned on the instance |
| `aws_region` | `ap-southeast-2` | Region for every resource |

Create the variable file and apply:

```bash
cd terraform
cp terraform.tfvars.example terraform.tfvars
# edit my_ip_cidr, public_key_path and repo_url in terraform.tfvars
terraform init
terraform fmt
terraform validate
terraform apply
```

Useful outputs:

```bash
terraform output ec2_public_ip
terraform output ssh_command
terraform output api_docs_url
terraform output lambda_function_url
terraform output sagemaker_role_arn
terraform output notebook_url
```

The instance boots and cloud-init installs Docker and clones `repo_url` into
`/home/ubuntu/propval-mlops-a03`. It does not build or start the container. Wait
for cloud-init, copy the gitignored model artifacts, then build and run over
SSH:

```bash
ssh -i ~/.ssh/propval-a03 ubuntu@<EC2_PUBLIC_IP> cloud-init status --wait
scp -i ~/.ssh/propval-a03 -r artifacts/champion ubuntu@<EC2_PUBLIC_IP>:/home/ubuntu/propval-mlops-a03/artifacts/
ssh -i ~/.ssh/propval-a03 ubuntu@<EC2_PUBLIC_IP> 'cd propval-mlops-a03 && docker build --target api -t propval-api:1.0 . && docker run -d --name propval-api -p 8000:8000 -e INFERENCE_MODE=local propval-api:1.0 && docker ps'
```

Then open the Swagger UI from `api_docs_url` and run the test client against
the public IP:

```bash
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
```

### 6.2 SageMaker training and serverless endpoint

This account has quota 0 for every training-job instance type, so the model is
trained on the Free Tier notebook instance that Terraform creates
(`propval-a03-notebook`, `ml.t3.medium`). Terraform also associates a code
repository that clones this repo into the notebook when it starts.

Open the notebook console page:

```bash
terraform -chdir=terraform output notebook_url
```

Click `Open JupyterLab`, start a `Terminal`, and run exactly:

```bash
cd ~/SageMaker/propval-mlops-a03 && git pull && source activate python3 && pip install -q "numpy<2" "scikit-learn==1.2.1" "sagemaker>=2.200,<3" && python aws/notebook_train_and_deploy.py --s3-data s3://sagemaker-ap-southeast-2-372811096748/propval-a03/data/
```

The `python3` environment is the default conda env on `notebook-al2023-v1`. The
scikit-learn pin is required because the SageMaker sklearn `1.2-1` serving
container ships scikit-learn 1.2.1; the script refuses to run with any other
version. The `--s3-data` flag downloads `baseline_train.csv`, `new_batch.csv`
and `eval_holdout.csv` (the same split files the Airflow DAG uses; no dataset
download, since sklearn 1.2.1's `fetch_california_housing` URL is dead) into
`data/`, trains the
HistGradientBoosting pipeline on `baseline_train + new_batch`, prints
RMSE/MAE/R2 on `eval_holdout`, uploads `model.tar.gz` to
`s3://<default-bucket>/propval-a03/model/`, and deploys the serverless endpoint
`propval-housing-serverless` with 2048 MB memory and `max_concurrency=2`. It
then invokes the endpoint once with boto3 and prints the prediction and latency.

`aws/run_sagemaker_job.py` is kept as the training-job variant (needs training
quota). On an account with training quota it does the same work with a managed
Training Job:

```bash
python aws/run_sagemaker_job.py \
  --role-arn "$(terraform -chdir=terraform output -raw sagemaker_role_arn)" \
  --region ap-southeast-2
```

### 6.3 Invoke the endpoint

```bash
python aws/invoke_endpoint.py \
  --endpoint-name propval-housing-serverless \
  --region ap-southeast-2
```

The output shows the prediction and the measured round-trip latency.

### 6.4 Lambda Function URL

```bash
LAMBDA_URL="$(terraform -chdir=terraform output -raw lambda_function_url)"

curl -s -X POST "$LAMBDA_URL" \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41,"AveRooms":6.9841,"AveBedrms":1.0238,"Population":322,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}'

curl -s -X POST "$LAMBDA_URL" \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252}'
```

The first request returns the prediction plus `lambda_latency_ms`. The second
returns HTTP 400 with a clear "missing required feature keys" message. Lambda
logs each status and latency to CloudWatch.

To forward inference to SageMaker instead of the local model, replace the
container over SSH. The instance is not replaced, so the public IP stays the
same, and the instance IAM role supplies the credentials:

```bash
ssh -i ~/.ssh/propval-a03 ubuntu@<EC2_PUBLIC_IP> 'docker rm -f propval-api && docker run -d --name propval-api -p 8000:8000 -e INFERENCE_MODE=sagemaker -e SAGEMAKER_ENDPOINT_NAME=propval-housing-serverless -e AWS_REGION=ap-southeast-2 propval-api:1.0'
```

### 6.5 Teardown

Remove the SageMaker endpoint, Function URL config, stop the notebook instance
and EC2:

```bash
bash aws/teardown.sh \
  --endpoint-name propval-housing-serverless \
  --lambda-function-name propval-proxy \
  --notebook-name propval-a03-notebook \
  --region ap-southeast-2
```

The script finds the endpoint config and model automatically and prints what
is left. Then remove the Terraform-managed resources (this also deletes the
notebook instance and code repository):

```bash
terraform -chdir=terraform destroy
```

Confirm in the console that no SageMaker endpoint, EC2 instance or Lambda
Function URL is left running.

## 7. API summary

| Method | Path            | Purpose                                             |
|--------|-----------------|-----------------------------------------------------|
| GET    | `/health`       | Status, model loaded flag and model version         |
| POST   | `/predict`      | One property record, returns valuation and latency  |
| POST   | `/predict/batch`| 1-50 records plus count/mean/min/max summary        |
| GET    | `/model/info`   | Champion metadata and held-out metrics              |
| GET    | `/stats`        | Live serving counters plus latest batch summary     |
| POST   | `/model/reload` | Hot reload champion artifacts without a restart     |

Feature fields must match exactly: `MedInc`, `HouseAge`, `AveRooms`,
`AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`.

## 8. CI/CD pipeline

GitHub Actions runs `.github/workflows/ci.yml` on every push to `main`, on pull
requests and on manual dispatch. It has three jobs:

- `test` (Ubuntu 24.04, Python 3.12): installs the API dependencies, rebuilds
  the deterministic data split, retrains the Ridge champion, runs `py_compile`
  over every Python module, boots `uvicorn app.main:app`, runs
  `client/test_client.py` and uploads `artifacts/champion` as the
  `champion-model` artifact (kept 7 days).
- `terraform`: checks formatting with `terraform fmt -check -recursive`, then
  runs `terraform init -backend=false` and `terraform validate`.
- `docker` (needs `test`): downloads the champion artifact, builds the `api`
  target and pushes it to GitHub Container Registry as
  `ghcr.io/sharazsony/propval-api:sha-<short-sha>` and `:latest` (only for pushes
  to `main`; pull requests build without pushing), then boots the image and
  checks that `/health` and `/predict` both return HTTP 200.

## 9. Notes

- No `.env`, AWS keys, `.pem` files, CSV splits or model binaries are committed.
- Every dependency and Docker base image is pinned to an exact version.
- `random_state=42` is used for every split and model initialization.
- The frontend never imports `joblib`; it only speaks HTTP to FastAPI.
