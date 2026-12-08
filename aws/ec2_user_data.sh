#!/usr/bin/env bash
# Cloud-init user data for Ubuntu 24.04.
#
# This is a Terraform template, not a plain script. Terraform renders it with
# templatefile() and fills in repo_url. Shell variables below that point are
# escaped as $${...} so Terraform leaves them alone.
#
# The instance only installs Docker and clones the repository. The API image is
# built and the container is started by hand over SSH (see docs/aws-runbook.md),
# so the runbook can show the SSH steps in the report.

set -euxo pipefail

REPO_URL="${repo_url}"
APP_DIR="/home/ubuntu/propval-mlops-a03"

export DEBIAN_FRONTEND=noninteractive

# Wait for cloud-init's own apt lock to clear, then install Docker.
sleep 10
apt-get update
apt-get install -y ca-certificates curl git docker.io
systemctl enable docker
systemctl start docker

# Let the ubuntu user run docker without sudo.
usermod -aG docker ubuntu

# Clone the repository into the ubuntu user's home directory.
if [ ! -d "$${APP_DIR}/.git" ]; then
  git clone "$${REPO_URL}" "$${APP_DIR}"
fi
chown -R ubuntu:ubuntu "$${APP_DIR}"

echo "Docker installed and repository cloned to $${APP_DIR}."
