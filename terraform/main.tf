provider "aws" {
  region = var.aws_region
}

# Latest official Ubuntu 24.04 LTS (Noble) amd64 image.
data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"]

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }

  filter {
    name   = "root-device-type"
    values = ["ebs"]
  }
}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

# ---------------------------------------------------------------------------
# SSH key pair
# ---------------------------------------------------------------------------

resource "aws_key_pair" "propval" {
  key_name   = var.key_pair_name
  public_key = file(pathexpand(var.public_key_path))

  tags = {
    Name    = var.key_pair_name
    Project = var.project_name
  }
}

# ---------------------------------------------------------------------------
# Networking
# ---------------------------------------------------------------------------

resource "aws_security_group" "propval" {
  name        = "${var.project_name}-sg"
  description = "SSH from my IP and FastAPI from anywhere"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = [var.my_ip_cidr]
  }

  ingress {
    description = "FastAPI"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "All outbound traffic"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name    = "${var.project_name}-sg"
    Project = var.project_name
  }
}

# ---------------------------------------------------------------------------
# EC2 role: lets the API container call sagemaker:InvokeEndpoint
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "ec2_assume" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "ec2" {
  name               = "${var.project_name}-ec2-role"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json

  tags = {
    Project = var.project_name
  }
}

resource "aws_iam_role_policy" "ec2_sagemaker" {
  name = "${var.project_name}-ec2-sagemaker"
  role = aws_iam_role.ec2.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "sagemaker:InvokeEndpoint",
          "sagemaker:DescribeEndpoint",
        ]
        Resource = "*"
      }
    ]
  })
}

resource "aws_iam_instance_profile" "ec2" {
  name = "${var.project_name}-ec2-profile"
  role = aws_iam_role.ec2.name
}

# ---------------------------------------------------------------------------
# SageMaker execution role
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "sagemaker_assume" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sagemaker" {
  name               = "${var.project_name}-sagemaker-role"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_assume.json

  tags = {
    Project = var.project_name
  }
}

resource "aws_iam_role_policy_attachment" "sagemaker_full" {
  role       = aws_iam_role.sagemaker.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
}

resource "aws_iam_role_policy" "sagemaker_s3" {
  name = "${var.project_name}-sagemaker-s3"
  role = aws_iam_role.sagemaker.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:ListBucket",
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
        ]
        Resource = "*"
      }
    ]
  })
}

# The notebook script creates the endpoint with its own role, so it has to be
# allowed to pass that role to SageMaker.
resource "aws_iam_role_policy" "sagemaker_passrole" {
  name = "${var.project_name}-sagemaker-passrole"
  role = aws_iam_role.sagemaker.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "iam:PassRole"
        Resource = aws_iam_role.sagemaker.arn
      }
    ]
  })
}

# ---------------------------------------------------------------------------
# SageMaker notebook instance that trains the model
#
# Quota for training-job instances is 0 in this account, but ml.t3.medium for
# notebook usage is available. The code repository clones the public repo into
# ~/SageMaker/propval-mlops-a03 when the notebook starts.
# ---------------------------------------------------------------------------

resource "aws_sagemaker_code_repository" "propval" {
  code_repository_name = "propval-mlops-a03"

  git_config {
    repository_url = var.repo_url
    branch         = "main"
  }

  tags = {
    Project = var.project_name
  }
}

# platform_identifier omitted: pinned aws provider 5.99 only accepts retired AL2 values, so let AWS use its current default platform.
resource "aws_sagemaker_notebook_instance" "propval" {
  name                    = "${var.project_name}-notebook"
  instance_type           = "ml.t3.medium"
  role_arn                = aws_iam_role.sagemaker.arn
  volume_size             = 5
  default_code_repository = aws_sagemaker_code_repository.propval.code_repository_name

  tags = {
    Name    = "${var.project_name}-notebook"
    Project = var.project_name
  }
}

# ---------------------------------------------------------------------------
# Lambda proxy + Function URL
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    effect  = "Allow"
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${var.project_name}-lambda-role"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json

  tags = {
    Project = var.project_name
  }
}

resource "aws_iam_role_policy_attachment" "lambda_basic" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

data "archive_file" "lambda_zip" {
  type        = "zip"
  source_file = "${path.module}/../aws/lambda_function.py"
  output_path = "${path.module}/lambda_function.zip"
}

resource "aws_lambda_function" "proxy" {
  function_name    = var.lambda_function_name
  description      = "Validates requests and proxies them to the PropVal API on EC2"
  role             = aws_iam_role.lambda.arn
  runtime          = "python3.12"
  handler          = "lambda_function.lambda_handler"
  filename         = data.archive_file.lambda_zip.output_path
  source_code_hash = data.archive_file.lambda_zip.output_base64sha256
  timeout          = 30
  memory_size      = 128

  environment {
    variables = {
      EC2_API_URL = "http://${aws_instance.propval.public_ip}:8000"
    }
  }

  depends_on = [aws_iam_role_policy_attachment.lambda_basic]

  tags = {
    Project = var.project_name
  }
}

resource "aws_lambda_function_url" "proxy" {
  function_name      = aws_lambda_function.proxy.function_name
  authorization_type = "NONE"
}

# Since late 2025 a public Lambda Function URL needs both lambda:InvokeFunctionUrl
# (added by aws_lambda_function_url) and lambda:InvokeFunction. Provider 5.99 has
# no invoked_via_function_url condition, so this broader statement is used only for
# the short test and is removed by terraform destroy.
resource "aws_lambda_permission" "url_invoke" {
  statement_id  = "AllowPublicInvokeForFunctionUrl"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.proxy.function_name
  principal     = "*"
}

# ---------------------------------------------------------------------------
# EC2 instance running the FastAPI container
# ---------------------------------------------------------------------------

resource "aws_instance" "propval" {
  ami                         = data.aws_ami.ubuntu.id
  instance_type               = var.instance_type
  key_name                    = aws_key_pair.propval.key_name
  subnet_id                   = tolist(data.aws_subnets.default.ids)[0]
  vpc_security_group_ids      = [aws_security_group.propval.id]
  associate_public_ip_address = true
  iam_instance_profile        = aws_iam_instance_profile.ec2.name
  user_data = templatefile("${path.module}/../aws/ec2_user_data.sh", {
    repo_url = var.repo_url
  })
  user_data_replace_on_change = true

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  tags = {
    Name    = "${var.project_name}-api"
    Project = var.project_name
  }
}
