variable "aws_region" {
  description = "AWS region for all resources."
  type        = string
  default     = "ap-southeast-2"
}

variable "project_name" {
  description = "Prefix used for resource names and tags."
  type        = string
  default     = "propval-a03"
}

variable "instance_type" {
  description = "Free Tier EC2 instance type."
  type        = string
  default     = "t3.micro"
}

variable "key_pair_name" {
  description = "Name of the EC2 key pair created from the local public key."
  type        = string
  default     = "propval-a03-key"
}

variable "public_key_path" {
  description = "Local path to the SSH public key used for the key pair."
  type        = string
  default     = "~/.ssh/propval-a03.pub"
}

variable "my_ip_cidr" {
  description = "Your public IP in CIDR form, allowed to SSH to the instance. Example: 203.0.113.10/32"
  type        = string
}

variable "lambda_function_name" {
  description = "Name of the Lambda proxy function."
  type        = string
  default     = "propval-proxy"
}

variable "repo_url" {
  description = "Public Git repository cloned on the instance."
  type        = string
}
