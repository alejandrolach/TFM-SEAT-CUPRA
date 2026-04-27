terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = "eu-west-1"
}

# ── S3 ──────────────────────────────────────────────────────────────
resource "aws_s3_bucket" "tfm_bucket" {
  bucket = "tfm-dasweltauto-seat-cupra-skoda"

  tags = {
    Project = "TFM"
    Name    = "tfm-dasweltauto"
  }
}

resource "aws_s3_object" "raw_seat" {
  bucket  = aws_s3_bucket.tfm_bucket.id
  key     = "raw/seat/"
  content = ""
}