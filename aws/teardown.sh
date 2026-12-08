#!/usr/bin/env bash
# Tear down the billable PropVal AWS resources except the Terraform-managed
# infrastructure. Terraform destroys the EC2 instance, security group, roles
# and Lambda after this script has removed the endpoint and function URL.
#
# Resource names can be passed as flags or environment variables:
#   SAGEMAKER_ENDPOINT_NAME, SAGEMAKER_ENDPOINT_CONFIG_NAME, SAGEMAKER_MODEL_NAME,
#   SAGEMAKER_NOTEBOOK_NAME, LAMBDA_FUNCTION_NAME, EC2_INSTANCE_ID, AWS_REGION

set -u

ENDPOINT_NAME="${SAGEMAKER_ENDPOINT_NAME:-propval-housing-serverless}"
ENDPOINT_CONFIG_NAME="${SAGEMAKER_ENDPOINT_CONFIG_NAME:-}"
MODEL_NAME="${SAGEMAKER_MODEL_NAME:-}"
NOTEBOOK_NAME="${SAGEMAKER_NOTEBOOK_NAME:-propval-a03-notebook}"
LAMBDA_FUNCTION_NAME="${LAMBDA_FUNCTION_NAME:-propval-proxy}"
INSTANCE_ID="${EC2_INSTANCE_ID:-}"
REGION="${AWS_REGION:-ap-southeast-2}"

usage() {
  cat <<'EOF'
Usage: bash aws/teardown.sh [options]

  --endpoint-name NAME          SageMaker endpoint (default: propval-housing-serverless)
  --endpoint-config-name NAME   Endpoint config (default: read from the endpoint)
  --model-name NAME             SageMaker model (default: read from the endpoint config)
  --notebook-name NAME          SageMaker notebook instance (default: propval-a03-notebook)
  --lambda-function-name NAME   Lambda function (default: propval-proxy)
  --instance-id ID              EC2 instance id (default: find by Project=propval-a03)
  --region REGION               AWS region (default: ap-southeast-2)
  -h, --help                    Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --endpoint-name) ENDPOINT_NAME="$2"; shift 2 ;;
    --endpoint-config-name) ENDPOINT_CONFIG_NAME="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    --notebook-name) NOTEBOOK_NAME="$2"; shift 2 ;;
    --lambda-function-name) LAMBDA_FUNCTION_NAME="$2"; shift 2 ;;
    --instance-id) INSTANCE_ID="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

if ! command -v aws >/dev/null 2>&1; then
  echo "aws CLI not found. Install it before running teardown." >&2
  exit 1
fi

echo "Region: ${REGION}"

# Stop the notebook instance first so it stops billing while the rest is removed.
NOTEBOOK_STATUS="$(aws sagemaker describe-notebook-instance \
  --notebook-instance-name "${NOTEBOOK_NAME}" --region "${REGION}" \
  --query "NotebookInstanceStatus" --output text 2>/dev/null || true)"
if [ -n "${NOTEBOOK_STATUS}" ] && [ "${NOTEBOOK_STATUS}" != "None" ]; then
  echo "Stopping SageMaker notebook instance: ${NOTEBOOK_NAME} (${NOTEBOOK_STATUS})"
  aws sagemaker stop-notebook-instance --notebook-instance-name "${NOTEBOOK_NAME}" --region "${REGION}" \
    || echo "Could not stop notebook instance ${NOTEBOOK_NAME}."
else
  echo "No SageMaker notebook instance named ${NOTEBOOK_NAME}."
fi

# The SageMaker SDK names the config and model automatically, so look them up
# from the endpoint before it is deleted unless the caller supplied them.
if [ -z "${ENDPOINT_CONFIG_NAME}" ]; then
  ENDPOINT_CONFIG_NAME="$(aws sagemaker describe-endpoint \
    --endpoint-name "${ENDPOINT_NAME}" --region "${REGION}" \
    --query "EndpointConfigName" --output text 2>/dev/null || true)"
fi
if [ -z "${MODEL_NAME}" ] && [ -n "${ENDPOINT_CONFIG_NAME}" ] && [ "${ENDPOINT_CONFIG_NAME}" != "None" ]; then
  MODEL_NAME="$(aws sagemaker describe-endpoint-config \
    --endpoint-config-name "${ENDPOINT_CONFIG_NAME}" --region "${REGION}" \
    --query "ProductionVariants[0].ModelName" --output text 2>/dev/null || true)"
fi

echo "Removing SageMaker endpoint: ${ENDPOINT_NAME}"
aws sagemaker delete-endpoint --endpoint-name "${ENDPOINT_NAME}" --region "${REGION}" \
  && aws sagemaker wait endpoint-deleted --endpoint-name "${ENDPOINT_NAME}" --region "${REGION}" \
  || echo "Endpoint was already absent or could not be deleted."

if [ -n "${ENDPOINT_CONFIG_NAME}" ] && [ "${ENDPOINT_CONFIG_NAME}" != "None" ]; then
  echo "Removing SageMaker endpoint config: ${ENDPOINT_CONFIG_NAME}"
  aws sagemaker delete-endpoint-config --endpoint-config-name "${ENDPOINT_CONFIG_NAME}" --region "${REGION}" \
    || echo "Endpoint config was already absent."
fi

if [ -n "${MODEL_NAME}" ] && [ "${MODEL_NAME}" != "None" ]; then
  echo "Removing SageMaker model: ${MODEL_NAME}"
  aws sagemaker delete-model --model-name "${MODEL_NAME}" --region "${REGION}" \
    || echo "Model was already absent."
fi

echo "Removing Lambda Function URL config: ${LAMBDA_FUNCTION_NAME}"
aws lambda delete-function-url-config --function-name "${LAMBDA_FUNCTION_NAME}" --region "${REGION}" \
  || echo "Function URL config was already absent."

if [ -z "${INSTANCE_ID}" ]; then
  echo "Looking up EC2 instance by tag Project=propval-a03"
  INSTANCE_ID="$(aws ec2 describe-instances \
    --region "${REGION}" \
    --filters "Name=tag:Project,Values=propval-a03" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query "Reservations[].Instances[].InstanceId" \
    --output text 2>/dev/null | awk '{print $1}')"
fi

if [ -n "${INSTANCE_ID}" ] && [ "${INSTANCE_ID}" != "None" ]; then
  echo "Stopping EC2 instance: ${INSTANCE_ID}"
  aws ec2 stop-instances --instance-ids "${INSTANCE_ID}" --region "${REGION}" >/dev/null \
    || echo "Could not stop EC2 instance ${INSTANCE_ID}."
else
  echo "No EC2 instance id supplied or found."
fi

echo
echo "Remaining PropVal resources in ${REGION}:"
aws sagemaker list-endpoints --region "${REGION}" \
  --query "Endpoints[?contains(EndpointName, 'propval')].[EndpointName, EndpointStatus]" \
  --output table 2>/dev/null || true
aws sagemaker list-models --region "${REGION}" \
  --query "Models[?contains(ModelName, 'propval')].[ModelName, CreationTime]" \
  --output table 2>/dev/null || true
aws sagemaker list-notebook-instances --region "${REGION}" \
  --query "NotebookInstances[?contains(NotebookInstanceName, 'propval')].[NotebookInstanceName, NotebookInstanceStatus]" \
  --output table 2>/dev/null || true
aws lambda list-functions --region "${REGION}" \
  --query "Functions[?contains(FunctionName, 'propval')].[FunctionName, Runtime, LastModified]" \
  --output table 2>/dev/null || true
aws ec2 describe-instances --region "${REGION}" \
  --filters "Name=tag:Project,Values=propval-a03" \
  --query "Reservations[].Instances[].[InstanceId, State.Name, PublicIpAddress]" \
  --output table 2>/dev/null || true

echo
echo "Teardown complete. Run 'terraform -chdir=terraform destroy' to remove the rest."
