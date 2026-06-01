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

# ── S3 — Buckets medallion (bronze / silver / gold) ──────────────────
# Un bucket por capa. Permite IAM, lifecycle y métricas de coste
# distintas para cada una; dentro, los datos se organizan por
# fuente/dataset/fecha (e.g. dasweltauto/seat/2026/05/06/).

resource "aws_s3_bucket" "bronze" {
  bucket = "tfm-seatcode-bronze"

  tags = {
    Project = "TFM"
    Layer   = "bronze"
  }
}

resource "aws_s3_bucket" "silver" {
  bucket = "tfm-seatcode-silver"

  tags = {
    Project = "TFM"
    Layer   = "silver"
  }
}

resource "aws_s3_bucket" "gold" {
  bucket = "tfm-seatcode-gold"

  tags = {
    Project = "TFM"
    Layer   = "gold"
  }
}

# ── Versionado + expiración de versiones no-actuales (silver / gold) ──
# Defensa en profundidad tras el incidente 01/06/2026: el guardrail evita
# que un scrape parcial corrompa el silver, y el versionado permite
# recuperación punto-en-el-tiempo ante OTROS fallos (deploy con bug,
# borrado accidental). silver y gold sobreescriben ficheros in-place cada
# semana, así que es donde tiene valor. bronze no se versiona (cada scrape
# es un fichero único, nunca se sobreescribe). Ver
# docs/incidente_2026-06-01_scrape_parcial.md.
#
# NOTA: estos recursos se crearon imperativamente con la AWS CLI
# (`aws s3api put-bucket-versioning` / `put-bucket-lifecycle-configuration`)
# porque terraform local está roto por el bug SSL KB5089549. Antes del
# próximo `terraform apply` desde CloudShell, importarlos:
#   terraform import aws_s3_bucket_versioning.silver tfm-seatcode-silver
#   terraform import aws_s3_bucket_versioning.gold   tfm-seatcode-gold
#   terraform import aws_s3_bucket_lifecycle_configuration.silver tfm-seatcode-silver
#   terraform import aws_s3_bucket_lifecycle_configuration.gold   tfm-seatcode-gold

resource "aws_s3_bucket_versioning" "silver" {
  bucket = aws_s3_bucket.silver.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_versioning" "gold" {
  bucket = aws_s3_bucket.gold.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "silver" {
  bucket = aws_s3_bucket.silver.id
  rule {
    id     = "expire-noncurrent-90d"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = 90
    }
    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "gold" {
  bucket = aws_s3_bucket.gold.id
  rule {
    id     = "expire-noncurrent-90d"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = 90
    }
    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}