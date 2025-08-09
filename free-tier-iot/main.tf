terraform {
  required_providers {
    aws   = { source = "hashicorp/aws",   version = ">= 5.0" }
    random = { source = "hashicorp/random", version = ">= 3.5" }
    local  = { source = "hashicorp/local",  version = ">= 2.4" }
  }
}

provider "aws" {
  region = var.region
}

# ---------- Vars ----------
variable "project" {
  type    = string
  default = "free-tier-iot"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

# ---------- Random suffix for unique bucket ----------
resource "random_string" "suffix" {
  length  = 6
  upper   = false
  special = false
}

# ---------- Locals ----------
locals {
  bucket_name   = "${var.project}-${random_string.suffix.result}"
  raw_prefix    = "raw/"
  cleaned_prefix= "cleaned/"
  scripts_prefix= "scripts/"
}

# ---------- S3 Bucket ----------
resource "aws_s3_bucket" "data" {
  bucket = local.bucket_name
}

resource "aws_s3_bucket_public_access_block" "block" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ---------- Glue IAM Role ----------
data "aws_iam_policy_document" "glue_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["glue.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "glue_role" {
  name               = "${var.project}-glue-role"
  assume_role_policy = data.aws_iam_policy_document.glue_assume.json
}

# Minimal S3 (this bucket) + CW Logs
data "aws_iam_policy_document" "glue_inline" {
  statement {
    sid     = "S3Access"
    actions = ["s3:PutObject","s3:GetObject","s3:ListBucket","s3:DeleteObject"]
    resources = [
      aws_s3_bucket.data.arn,
      "${aws_s3_bucket.data.arn}/*"
    ]
  }
  statement {
    sid     = "Logs"
    actions = ["logs:CreateLogGroup","logs:CreateLogStream","logs:PutLogEvents"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "glue_inline" {
  role   = aws_iam_role.glue_role.id
  name   = "${var.project}-glue-inline"
  policy = data.aws_iam_policy_document.glue_inline.json
}

resource "aws_iam_role_policy_attachment" "glue_service_role" {
  role       = aws_iam_role.glue_role.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"
}

# ---------- Glue script (local -> S3) ----------
resource "local_file" "glue_job1_clean" {
  filename = "${path.module}/glue_job1_clean.py"
  content  = <<PY
import sys
from awsglue.utils import getResolvedOptions
from pyspark.sql import SparkSession, functions as F

args = getResolvedOptions(sys.argv, ["INPUT_S3", "OUTPUT_S3"])
spark = SparkSession.builder.getOrCreate()

# Read CSV with header
df = spark.read.option("header", True).csv(args["INPUT_S3"])

# Cast + basic cleaning
df = (
  df.withColumn("timestamp", F.to_timestamp("timestamp"))
    .withColumn("temperature_c", F.col("temperature_c").cast("double"))
    .withColumn("humidity_pct", F.col("humidity_pct").cast("double"))
    .dropna(subset=["timestamp","temperature_c","humidity_pct"])
    .filter((F.col("temperature_c") > -50) & (F.col("temperature_c") < 60))
    .filter((F.col("humidity_pct") >= 0) & (F.col("humidity_pct") <= 100))
)

# Write as Parquet
df.write.mode("overwrite").parquet(args["OUTPUT_S3"])
PY
}

resource "aws_s3_object" "glue_job1_clean" {
  bucket = aws_s3_bucket.data.id
  key    = "${local.scripts_prefix}glue_job1_clean.py"
  source = local_file.glue_job1_clean.filename
}

# ---------- Glue Job 1 (clean) ----------
resource "aws_glue_job" "job1_clean" {
  name               = "${var.project}-job1-clean"
  role_arn           = aws_iam_role.glue_role.arn
  glue_version       = "4.0"
  number_of_workers  = 2
  worker_type        = "G.1X"
  timeout            = 10

  command {
    name            = "glueetl"
    python_version  = "3"
    script_location = "s3://${aws_s3_bucket.data.bucket}/${local.scripts_prefix}glue_job1_clean.py"
  }

  default_arguments = {
    "--enable-metrics"                   = "true"
    "--job-language"                     = "python"
    "--enable-continuous-cloudwatch-log" = "true"
    "--enable-glue-datacatalog"          = "true"
    "--INPUT_S3"                         = "s3://${aws_s3_bucket.data.bucket}/${local.raw_prefix}"
    "--OUTPUT_S3"                        = "s3://${aws_s3_bucket.data.bucket}/${local.cleaned_prefix}"
  }
}
# ---------- Script for Glue Job 2 (windowed agg -> training CSV) ----------
resource "local_file" "glue_job2_agg" {
  filename = "${path.module}/glue_job2_agg.py"
  content  = <<PY
import sys
from awsglue.utils import getResolvedOptions
from pyspark.sql import SparkSession, functions as F

args = getResolvedOptions(sys.argv, ["INPUT_S3", "OUTPUT_TRAIN_S3"])
spark = SparkSession.builder.getOrCreate()

df = spark.read.parquet(args["INPUT_S3"])

# 5-minute window averages
win = F.window("timestamp", "5 minutes")
agg = (df.groupBy(win)
         .agg(F.avg("temperature_c").alias("avg_temp"),
              F.avg("humidity_pct").alias("avg_humidity")))

# Flatten window, add simple time features
out = (agg
       .withColumn("window_start", F.col("window").getField("start"))
       .drop("window")
       .withColumn("hour", F.hour("window_start"))
       .withColumn("dow", F.dayofweek("window_start")))  # 1=Sun..7=Sat

# Training CSV for XGBoost: label first column (predict avg_temp)
final = out.select("avg_temp","avg_humidity","hour","dow")

(final.coalesce(1)                # small demo -> single file
 .write.mode("overwrite")
 .option("header","false")
 .csv(args["OUTPUT_TRAIN_S3"]))
PY
}

resource "aws_s3_object" "glue_job2_agg" {
  bucket = aws_s3_bucket.data.id
  key    = "${local.scripts_prefix}glue_job2_agg.py"
  source = local_file.glue_job2_agg.filename
}

# ---------- Glue Job 2 ----------
resource "aws_glue_job" "job2_agg" {
  name               = "${var.project}-job2-agg"
  role_arn           = aws_iam_role.glue_role.arn
  glue_version       = "4.0"
  number_of_workers  = 2
  worker_type        = "G.1X"
  timeout            = 10

  command {
    name            = "glueetl"
    python_version  = "3"
    script_location = "s3://${aws_s3_bucket.data.bucket}/${local.scripts_prefix}glue_job2_agg.py"
  }

  default_arguments = {
    "--enable-metrics"                   = "true"
    "--job-language"                     = "python"
    "--enable-continuous-cloudwatch-log" = "true"
    "--enable-glue-datacatalog"          = "true"
    "--INPUT_S3"                         = "s3://${aws_s3_bucket.data.bucket}/${local.cleaned_prefix}"
    "--OUTPUT_TRAIN_S3"                  = "s3://${aws_s3_bucket.data.bucket}/processed/features/train/"
  }
}

# ---------- Glue Workflow & Triggers (Job2 after Job1 SUCCESS) ----------
resource "aws_glue_workflow" "etl_workflow" {
  name = "${var.project}-etl-workflow"
}

# Start Job1 on-demand via workflow
resource "aws_glue_trigger" "start_job1" {
  name          = "${var.project}-start-job1"
  type          = "ON_DEMAND"
  workflow_name = aws_glue_workflow.etl_workflow.name

  actions { job_name = aws_glue_job.job1_clean.name }
}

# When Job1 succeeds, run Job2
resource "aws_glue_trigger" "job2_after_job1" {
  name          = "${var.project}-job2-after-job1"
  type          = "CONDITIONAL"
  workflow_name = aws_glue_workflow.etl_workflow.name

  predicate {
    conditions {
      job_name = aws_glue_job.job1_clean.name
      state    = "SUCCEEDED"
    }
  }
  actions { job_name = aws_glue_job.job2_agg.name }
}
# ===== SageMaker + Step Functions to train and deploy =====

# ---- XGBoost image (us-east-1) ----
variable "xgb_image_uri" {
  type    = string
  default = "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1"
}

# ---- Locals for SM artifacts ----
locals {
  sm_output_prefix = "sm-output/"
  endpoint_name    = "${var.project}-xgb-endpoint"
}

# ---- SageMaker role ----
data "aws_iam_policy_document" "sm_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}
resource "aws_iam_role" "sagemaker_role" {
  name               = "${var.project}-sagemaker-role"
  assume_role_policy = data.aws_iam_policy_document.sm_assume.json
}
resource "aws_iam_role_policy_attachment" "sm_full" {
  role       = aws_iam_role.sagemaker_role.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
}
resource "aws_iam_role_policy_attachment" "sm_s3" {
  role       = aws_iam_role.sagemaker_role.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonS3FullAccess"
}

# ---- Step Functions role ----
data "aws_iam_policy_document" "sfn_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["states.amazonaws.com"]
    }
  }
}
resource "aws_iam_role" "sfn_role" {
  name               = "${var.project}-sfn-role"
  assume_role_policy = data.aws_iam_policy_document.sfn_assume.json
}
data "aws_iam_policy_document" "sfn_inline" {
  statement {
    sid     = "SageMaker"
    actions = [
      "sagemaker:CreateTrainingJob","sagemaker:DescribeTrainingJob",
      "sagemaker:CreateModel","sagemaker:CreateEndpointConfig",
      "sagemaker:CreateEndpoint","sagemaker:DescribeEndpoint",
      "sagemaker:DescribeEndpointConfig"
    ]
    resources = ["*"]
  }
  statement {
    sid     = "PassRole"
    actions = ["iam:PassRole"]
    resources = [aws_iam_role.sagemaker_role.arn]
  }
  statement {
    sid     = "S3"
    actions = ["s3:GetObject","s3:PutObject","s3:ListBucket"]
    resources = [
      aws_s3_bucket.data.arn,
      "${aws_s3_bucket.data.arn}/*"
    ]
  }
}
resource "aws_iam_role_policy" "sfn_inline" {
  role   = aws_iam_role.sfn_role.id
  name   = "${var.project}-sfn-inline"
  policy = data.aws_iam_policy_document.sfn_inline.json
}

# ---- Step Functions: Train -> Model -> Endpoint ----
resource "aws_sfn_state_machine" "train_and_deploy" {
  name     = "${var.project}-train-deploy"
  role_arn = aws_iam_role.sfn_role.arn

  definition = jsonencode({
    Comment = "Train XGBoost and deploy endpoint"
    StartAt = "Train"
    States  = {
      Train = {
        Type     = "Task"
        Resource = "arn:aws:states:::sagemaker:createTrainingJob.sync"
        Parameters = {
          TrainingJobName = { "States.Format": ["xgb-{}", { "Ref": "$$.Execution.Id" }] }
          AlgorithmSpecification = {
            TrainingImage     = var.xgb_image_uri
            TrainingInputMode = "File"
          }
          InputDataConfig = [{
            ChannelName = "train"
            DataSource  = {
              S3DataSource = {
                S3DataType             = "S3Prefix"
                S3Uri                  = "s3://${aws_s3_bucket.data.bucket}/processed/features/train/"
                S3DataDistributionType = "FullyReplicated"
              }
            }
            ContentType = "text/csv"
          }]
          OutputDataConfig = {
            S3OutputPath = "s3://${aws_s3_bucket.data.bucket}/${local.sm_output_prefix}"
          }
          ResourceConfig = {
            InstanceCount  = 1
            InstanceType   = "ml.m5.large"   # small & common; keep run short
            VolumeSizeInGB = 5
          }
          RoleArn           = aws_iam_role.sagemaker_role.arn
          StoppingCondition = { MaxRuntimeInSeconds = 600 }
          HyperParameters   = {
            "objective"        = "reg:squarederror",
            "num_round"        = "50",
            "max_depth"        = "3",
            "eta"              = "0.2",
            "subsample"        = "0.8",
            "colsample_bytree" = "0.8"
          }
        }
        Next = "CreateModel"
      }
      CreateModel = {
        Type     = "Task"
        Resource = "arn:aws:states:::sagemaker:createModel"
        Parameters = {
          ModelName = { "States.Format": ["xgb-model-{}", { "Ref": "$$.Execution.Id" }] }
          PrimaryContainer = {
            Image        = var.xgb_image_uri
            Mode         = "SingleModel"
            ModelDataUrl = { "States.JsonToString": { "States.Path": "$.TrainingJob.ModelArtifacts.S3ModelArtifacts" } }
          }
          ExecutionRoleArn = aws_iam_role.sagemaker_role.arn
        }
        Next = "CreateEndpointConfig"
      }
      CreateEndpointConfig = {
        Type     = "Task"
        Resource = "arn:aws:states:::sagemaker:createEndpointConfig"
        Parameters = {
          EndpointConfigName = { "States.Format": ["xgb-epc-{}", { "Ref": "$$.Execution.Id" }] }
          ProductionVariants = [{
            ModelName            = { "States.Path": "$.Model.ModelName" }
            VariantName          = "AllTraffic"
            InitialInstanceCount = 1
            InstanceType         = "ml.t2.medium"   # tiny hosting instance
          }]
        }
        Next = "CreateEndpoint"
      }
      CreateEndpoint = {
        Type     = "Task"
        Resource = "arn:aws:states:::sagemaker:createEndpoint.sync"
        Parameters = {
          EndpointName       = local.endpoint_name
          EndpointConfigName = { "States.Path": "$.EndpointConfig.EndpointConfigName" }
        }
        End = true
      }
    }
  })
}

# ---- EventBridge: auto-start training after Job2 success ----
resource "aws_cloudwatch_event_rule" "on_job2_success" {
  name        = "${var.project}-on-job2-success"
  description = "Start SFN when Glue job2 succeeds"
  event_pattern = jsonencode({
    "source": ["aws.glue"],
    "detail-type": ["Glue Job State Change"],
    "detail": { "jobName": ["${aws_glue_job.job2_agg.name}"], "state": ["SUCCEEDED"] }
  })
}
resource "aws_cloudwatch_event_target" "start_sfn" {
  rule      = aws_cloudwatch_event_rule.on_job2_success.name
  target_id = "StartTrainDeploy"
  arn       = aws_sfn_state_machine.train_and_deploy.arn
}
