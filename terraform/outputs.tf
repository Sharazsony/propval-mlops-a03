output "ec2_public_ip" {
  description = "Public IP of the FastAPI EC2 instance."
  value       = aws_instance.propval.public_ip
}

output "ssh_command" {
  description = "SSH command for the Ubuntu instance."
  value       = "ssh -i ${trimsuffix(pathexpand(var.public_key_path), ".pub")} ubuntu@${aws_instance.propval.public_ip}"
}

output "api_docs_url" {
  description = "Swagger UI for the deployed FastAPI service."
  value       = "http://${aws_instance.propval.public_ip}:8000/docs"
}

output "lambda_function_url" {
  description = "Public Function URL for the Lambda proxy."
  value       = aws_lambda_function_url.proxy.function_url
}

output "sagemaker_role_arn" {
  description = "Role ARN used by SageMaker training and serving."
  value       = aws_iam_role.sagemaker.arn
}

output "notebook_url" {
  description = "Open the SageMaker notebook instance in the console."
  value       = "https://${var.aws_region}.console.aws.amazon.com/sagemaker/home?region=${var.aws_region}#/notebook-instances/${aws_sagemaker_notebook_instance.propval.name}"
}
