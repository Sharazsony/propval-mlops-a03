# AWS runbook (Milestone 3, ap-southeast-2)

The account used here only works in `ap-southeast-2` (Sydney), and every command
below assumes it. Run all commands from the repository root, in the order shown.
Each step gives the expected output and the report screenshot it feeds.

Steps 8 and 9 have more than one command because they compare two responses or
prove the teardown. Run them in the order shown.

## Step 0 - load the `aws login` credentials into the shell

```bash
eval "$(aws configure export-credentials --format env)"
```

Expected output: nothing. That is how you know it worked. These are the
short-lived role credentials from `aws login`; Terraform cannot read them on its
own. If `terraform` later fails with `ExpiredToken`, `ExpiredTokenException` or
`The security token included in the request is invalid`, run this step again in
the same terminal. A new terminal starts without them, so run it again there
too.

Screenshot: none. Do not screenshot this, the screen would show your access key
and secret key. Use it only to make the later steps run.

## Step 1 - create the public GitHub repository and push

The instance clones the code from GitHub, so the repository has to be public and
pushed before `terraform apply`. Before the first commit, run `git status` and
check that no `.env`, `.pem`, `.csv` or `.joblib` files are listed. The trained
model files are gitignored and are copied to the instance later with `scp`.

Only run `git init` if the folder is not a repository yet:

```bash
git init -b main
```

Create the public repository on GitHub, then make three commits (one per
milestone) with plain messages and push:

```bash
gh repo create propval-mlops-a03 --public --source . --remote origin

git add .
git commit -m "Milestone 1: starter kit, data split and champion model"
git add .
git commit -m "Milestone 2: Airflow DAGs, FastAPI service and test client"
git add .
git commit -m "Milestone 3: AWS deployment with SageMaker, EC2 and Lambda"

git push -u origin main
```

Expected output from `gh repo create`: `✓ Created repository <you>/propval-mlops-a03 on GitHub`.
The three commits can be split by adding the files each milestone produced
before each `git commit`, so the history reads like normal student progress.

Screenshot: not one of the required shots. The public repository URL is enough
for the report.

## Step 2 - create the SSH key and terraform.tfvars

```bash
rm -f ~/.ssh/propval-a03 ~/.ssh/propval-a03.pub && ssh-keygen -t ed25519 -N '' -f ~/.ssh/propval-a03 && sed "s|203.0.113.10|$(curl -s https://checkip.amazonaws.com)|" terraform/terraform.tfvars.example > terraform/terraform.tfvars
```

Expected output from `ssh-keygen`:

```
Generating public/private ed25519 key pair.
Your identification has been saved in /home/<you>/.ssh/propval-a03
Your public key has been saved in /home/<you>/.ssh/propval-a03.pub
The key fingerprint is:
SHA256:<hash> <you>@<host>
The key's randomart image is:
...
```

Then check the file with `cat terraform/terraform.tfvars`. It should show
`my_ip_cidr = "<your-public-ip>/32"`, `public_key_path = "~/.ssh/propval-a03.pub"`,
`aws_region = "ap-southeast-2"` and `repo_url = "https://github.com/<you>/propval-mlops-a03.git"`.
The script starts from `terraform.tfvars.example`, so the placeholders are
replaced, not invented.

If your public IP changes (VPN, mobile hotspot), edit `my_ip_cidr` and run
step 3 again or SSH stops working.

Screenshot: none, the file contains your IP address. Not required.

## Step 3 - create the infrastructure

```bash
terraform -chdir=terraform init && terraform -chdir=terraform apply
```

Expected output from `init`:

```
Initializing the backend...
Initializing provider plugins...
- Installing hashicorp/aws v5.99.0...
- Installing hashicorp/archive v2.7.0...
Terraform has been successfully initialized!
```

`apply` prints a plan with `Plan: 16 to add, 0 to change, 0 to destroy.` and
asks `Enter a value:`. Type `yes`. After a minute or two:

```
Apply complete! Resources: 16 added, 0 changed, 0 destroyed.

Outputs:

api_docs_url = "http://<ec2-ip>:8000/docs"
ec2_public_ip = "<ec2-ip>"
lambda_function_url = "https://<id>.lambda-url.ap-southeast-2.on.aws/"
notebook_url = "https://ap-southeast-2.console.aws.amazon.com/sagemaker/home?region=ap-southeast-2#/notebook-instances/propval-a03-notebook"
sagemaker_role_arn = "arn:aws:iam::<account-id>:role/propval-a03-sagemaker-role"
ssh_command = "ssh -i /home/<you>/.ssh/propval-a03 ubuntu@<ec2-ip>"
```

The instance runs cloud-init for another 2 to 4 minutes while it installs Docker
and clones the repository. It does not build or start the container; that is
done by hand over SSH so the report can show the SSH steps. Wait for cloud-init
to finish, copy the trained model files (they are gitignored, so `scp` them),
then build and start the container:

```bash
ssh -i ~/.ssh/propval-a03 ubuntu@<ec2-ip> cloud-init status --wait

scp -i ~/.ssh/propval-a03 -r artifacts/champion ubuntu@<ec2-ip>:/home/ubuntu/propval-mlops-a03/artifacts/

ssh -i ~/.ssh/propval-a03 ubuntu@<ec2-ip> 'cd propval-mlops-a03 && docker build --target api -t propval-api:1.0 . && docker run -d --name propval-api -p 8000:8000 -e INFERENCE_MODE=local propval-api:1.0 && docker ps'
```

Expected output: `cloud-init status --wait` ends with `status: done`; the build
ends with `naming to docker.io/library/propval-api:1.0`; `docker ps` shows
`propval-api` up and mapped `0.0.0.0:8000->8000/tcp`. The matching console shots
for report 7(b) are the EC2 instance summary and the Security Group inbound
rules.

As an alternative to building on the t3.micro, you can pull the image that the
GitHub Actions workflow publishes. The package has to be made public once in
GitHub (Packages -> propval-api -> Package settings -> Change visibility):

```bash
ssh -i ~/.ssh/propval-a03 ubuntu@<ec2-ip> 'docker pull ghcr.io/sharazsony/propval-api:latest && docker run -d --name propval-api -p 8000:8000 -e INFERENCE_MODE=local ghcr.io/sharazsony/propval-api:latest && docker ps'
```

That image already contains the champion model, so no `scp` is needed. The
`scp` + `docker build` path above stays the main one.

Screenshot: report 7(b), EC2 summary and Security Group. Keep the apply output
and the SSH build/run output for the appendix.

## Step 4 - train on the SageMaker notebook instance and deploy the endpoint

This account has quota 0 for every training-job instance type, but it does have
quota for notebook usage. `terraform apply` in step 3 created the notebook
instance `propval-a03-notebook` (ml.t3.medium) and a code repository that clones
this repo into it. Get the console link with:

```bash
terraform -chdir=terraform output notebook_url
```

Open that URL, then click `Open JupyterLab`. Start a `Terminal` and run exactly:

```bash
cd ~/SageMaker/propval-mlops-a03 && git pull && source activate python3 && pip install -q "numpy<2" "scikit-learn==1.2.1" "sagemaker>=2.200,<3" && python aws/notebook_train_and_deploy.py --s3-data s3://sagemaker-ap-southeast-2-372811096748/propval-a03/data/
```

The `python3` conda environment is the default one on `notebook-al2023-v1`. The pip
line is required: the SageMaker scikit-learn `1.2-1` serving container ships
scikit-learn 1.2.1, so the model has to be pickled with the same version or the
endpoint fails to load it. The script checks this at startup and stops with that
exact command if the version is wrong.

Expected output (the first run takes a few minutes while the endpoint deploys):

```
Training rows: 16,512 | eval rows: 2,064
Evaluation on eval_holdout:
  RMSE: <n>
  MAE : <n>
  R2  : <n>
Serving self-check: {"predictions": [<n>]}
Model tarball uploaded to: s3://sagemaker-ap-southeast-2-<account-id>/propval-a03/model/model.tar.gz
Deploying serverless endpoint: propval-housing-serverless
Endpoint name  : propval-housing-serverless
Endpoint status: InService
Invocation latency: <n> ms
Prediction        : {"predictions": [2.4137]}
```

The model tarball line is your evidence that `model.tar.gz` is in the default
`sagemaker-ap-southeast-2-<account-id>` bucket. In the console, the endpoint
`propval-housing-serverless` in `ap-southeast-2` should move to status
`InService`.

Screenshot: report 6(a), the endpoint status `InService` in the console, and the
script output showing the S3 URI, endpoint status and prediction.

## Step 5 - invoke the SageMaker endpoint with boto3

```bash
python aws/invoke_endpoint.py --endpoint-name propval-housing-serverless --region ap-southeast-2
```

Expected output:

```
Endpoint : propval-housing-serverless
Latency  : 6240.18 ms
Raw body : {"predictions": [2.4137]}
Prediction: [2.4137]
```

The first call after the endpoint has been idle is the cold one and takes a few
seconds. Run the same command again straight away and the latency drops to a
few hundred milliseconds; that is the warm call. Copy both numbers if you want
them for Table 3.

Screenshot: report 6(a), the boto3 prediction output. This is a required shot.

## Step 6 - switch EC2 to sagemaker mode

Before this step, run the client in step 7 once in local mode. The instance is
the same one from step 3 and its public IP does not change, so no Terraform
apply is needed. Replace the container over SSH with the SageMaker settings.
The instance IAM role supplies the credentials, so no keys are passed:

```bash
ssh -i ~/.ssh/propval-a03 ubuntu@<ec2-ip> 'docker rm -f propval-api && docker run -d --name propval-api -p 8000:8000 -e INFERENCE_MODE=sagemaker -e SAGEMAKER_ENDPOINT_NAME=propval-housing-serverless -e AWS_REGION=ap-southeast-2 propval-api:1.0'
```

Expected output: `docker rm` prints `propval-api`, then `docker run` prints the
new container ID. The container uses the instance role to call
`sagemaker:InvokeEndpoint`.

Screenshot: none on its own. The proof is the step 7 client run in sagemaker
mode, where `/predict` returns `"inference_source": "sagemaker"`.

## Step 7 - run the automated client against EC2

```bash
python client/test_client.py --base-url "http://$(terraform -chdir=terraform output -raw ec2_public_ip):8000"
```

Expected output (all checks pass):

```
Target: http://<ec2-ip>:8000

Check                              Method  Endpoint              Status  Want  Latency(ms)  Result
----------------------------------------------------------------------------------------------
Health check                       GET     /health                  200   200        45.21    PASS
Model metadata                     GET     /model/info              200   200        48.77    PASS
Valid prediction #1                POST    /predict                 200   200        61.04    PASS
...
Total: 9 checks | Passed: 9 | Failed: 0
```

Run it in local mode (before step 6) and in sagemaker mode (after step 6); the
IP stays the same because the instance is not replaced. The command picks the
IP up itself. Both runs should pass.

For Table 3, read the latency column. In sagemaker mode, "Valid prediction #1"
is the cold number if the endpoint has been idle since step 5. Wait about 10
minutes after the instance is up, then run the client: request #1 is cold,
requests #2 and #3 are warm. In local mode there is no SageMaker cold start, so
request #1 is the first-after-boot number and the rest are steady state. For
the "Local FastAPI" row, run the same client against a local
`uvicorn app.main:app --host 0.0.0.0 --port 8000` with
`--base-url http://127.0.0.1:8000`.

To see the `inference_source` field, open `http://<ec2-ip>:8000/docs`, use
`POST /predict`, or run:

```bash
curl -s -X POST "http://$(terraform -chdir=terraform output -raw ec2_public_ip):8000/predict" -H "Content-Type: application/json" -d '{"MedInc":8.3252,"HouseAge":41,"AveRooms":6.9841,"AveBedrms":1.0238,"Population":322,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}'
```

Expected body in sagemaker mode includes `"inference_source": "sagemaker"`.

For the running-container shot in report 7(b), SSH in with the command from
`terraform -chdir=terraform output -raw ssh_command` and run
`sudo docker ps --filter name=propval-api`. It should show the container up and
mapped to port 8000.

Screenshot: report 7(b), the client output from your laptop targeting the EC2
public IP. Use the sagemaker-mode run for the `inference_source` evidence.

## Step 8 - test the Lambda Function URL and read the logs

This one command sends a valid body and an invalid body and prints the HTTP
status and the round-trip time for each:

```bash
LAMBDA_URL="$(terraform -chdir=terraform output -raw lambda_function_url)"; for body in '{"MedInc":8.3252,"HouseAge":41,"AveRooms":6.9841,"AveBedrms":1.0238,"Population":322,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}' '{"MedInc":8.3252}'; do curl -s -w '\nHTTP %{http_code} in %{time_total}s\n\n' -X POST "$LAMBDA_URL" -H "Content-Type: application/json" -d "$body"; done
```

Expected output: the first response is the prediction plus proxy fields and
`HTTP 200`:

```
{"predicted_median_value":2.4137,"model_version":"...","latency_ms":...,"inference_source":"sagemaker","lambda_status_code":200,"lambda_latency_ms":...}
HTTP 200 in 0.4s
```

The second response is `HTTP 400` with the missing keys:

```
{"error": "Missing required feature keys: HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude"}
HTTP 400 in 0.02s
```

The first Lambda call after deploy is the cold one and can take about a second
or more; the next is the warm one. That gives you the Lambda row in Table 3.

Now tail the CloudWatch log:

```bash
aws logs tail /aws/lambda/propval-proxy --region ap-southeast-2 --since 10m
```

Expected lines:

```
... [proxy] status=200 latency_ms=...
... [proxy] validation failed: Missing required feature keys: ...
```

Press Ctrl+C to stop. If it says the log group does not exist, wait 30 seconds
and run it again.

Screenshot: report 8(c), the valid and invalid curl output and the CloudWatch
log line.

## Step 9 - tear everything down

Remove the SageMaker endpoint, endpoint config, model and Function URL config,
then stop the notebook instance and EC2:

```bash
bash aws/teardown.sh --region ap-southeast-2
```

Expected output:

```
Region: ap-southeast-2
Stopping SageMaker notebook instance: propval-a03-notebook (InService)
Removing SageMaker endpoint: propval-housing-serverless
Removing SageMaker endpoint config: propval-housing-serverless-...
Removing SageMaker model: propval-housing-serverless-...
Removing Lambda Function URL config: propval-proxy
Stopping EC2 instance: i-...
...
Teardown complete. Run 'terraform -chdir=terraform destroy' to remove the rest.
```

The endpoint deletion takes a few minutes and the script waits for it. Then
remove the Terraform-managed resources:

```bash
terraform -chdir=terraform destroy
```

Expected output: `Plan: 0 to add, 0 to change, 16 to destroy.`, the
`Enter a value:` prompt (type `yes`), then
`Destroy complete! Resources: 16 destroyed.` This also deletes the notebook
instance and the code repository.

Finally, prove nothing is left:

```bash
aws sagemaker list-endpoints --region ap-southeast-2 --query "Endpoints[?contains(EndpointName, 'propval')].[EndpointName, EndpointStatus]" --output table; aws sagemaker list-notebook-instances --region ap-southeast-2 --query "NotebookInstances[?contains(NotebookInstanceName, 'propval')].[NotebookInstanceName, NotebookInstanceStatus]" --output table; aws ec2 describe-instances --region ap-southeast-2 --filters "Name=tag:Project,Values=propval-a03" --query "Reservations[].Instances[].[InstanceId, State.Name]" --output table; aws lambda list-functions --region ap-southeast-2 --query "Functions[?contains(FunctionName, 'propval')].[FunctionName, Runtime]" --output table
```

Expected output: four empty tables, no rows. A terminated instance can show as
`terminated` for a minute or two; wait and run it again. The SageMaker training
bucket still holds `train.csv` and `model.tar.gz` (a few MB, well inside the
Free Tier). If you want it gone too, run:

```bash
aws s3 rm "s3://sagemaker-ap-southeast-2-<account-id>/propval" --recursive
```

Screenshot: report 8(d), the teardown confirmation with the empty lists, plus
the console view of the deleted endpoint and the terminated instance.
