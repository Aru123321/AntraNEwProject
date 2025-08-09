output "bucket_name" {
  value = aws_s3_bucket.data.bucket
}
output "sf_machine_arn" { value = aws_sfn_state_machine.train_and_deploy.arn }
output "endpoint_name"  { value = local.endpoint_name }
