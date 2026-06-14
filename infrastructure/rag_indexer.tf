# infrastructure/rag_indexer.tf
# ──────────────────────────────────────────────────────────────────────
# RAG indexer event-driven: cuando el gold-promoter escribe
# gold_ficha_vehiculo.parquet, EventBridge dispara una task ECS Fargate
# (tfm-rag-indexer) que regenera el índice FAISS con embeddings Titan y lo
# sube a S3 (s3://tfm-seatcode-gold/dasweltauto/seat/vector_store/). Cierra
# la automatización end-to-end de la capa de conocimiento en cloud, mismo
# patrón que silver/gold-promoter.
#
# Reutiliza: aws_ecs_cluster.tfm, data.aws_subnets.default, aws_s3_bucket.gold,
# aws_iam_role.ecs_execution (execution role genérico), aws_security_group.scraper
# (egress libre). La imagen es la del chatbot (tiene rag/ + Titan), con el
# entrypoint sobrescrito a docker_entrypoint_indexer.py.

locals {
  rag_indexer_image = "052124709434.dkr.ecr.eu-west-1.amazonaws.com/tfm-chatbot:latest"
  ficha_key         = "dasweltauto/seat/gold_ficha_vehiculo.parquet"
}

# ── Habilitar notificaciones EventBridge en el bucket gold ────────────
# (El bucket silver ya las tiene para el gold-promoter; el gold no, porque
# hasta ahora nadie escuchaba escrituras en gold.)
resource "aws_s3_bucket_notification" "gold_eventbridge" {
  bucket      = aws_s3_bucket.gold.id
  eventbridge = true
}

# ── CloudWatch — logs ─────────────────────────────────────────────────
resource "aws_cloudwatch_log_group" "rag_indexer" {
  name              = "/ecs/tfm-rag-indexer"
  retention_in_days = 30
  tags              = { Project = "TFM" }
}

# ── IAM — Task Role: invocar Titan + leer gold + escribir el índice ───
resource "aws_iam_role" "rag_indexer_task" {
  name = "tfm-rag-indexer-task-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
  tags = { Project = "TFM" }
}

resource "aws_iam_role_policy" "rag_indexer_perms" {
  name = "tfm-rag-indexer-perms"
  role = aws_iam_role.rag_indexer_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "TitanEmbeddings"
        Effect   = "Allow"
        Action   = ["bedrock:InvokeModel"]
        Resource = "arn:aws:bedrock:eu-west-1::foundation-model/amazon.titan-embed-text-v2:0"
      },
      {
        Sid      = "GoldReadWrite"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
        Resource = [
          aws_s3_bucket.gold.arn,
          "${aws_s3_bucket.gold.arn}/*",
        ]
      },
      {
        Sid      = "Metrics"
        Effect   = "Allow"
        Action   = ["cloudwatch:PutMetricData"]
        Resource = "*"
      },
    ]
  })
}

# ── ECS Task Definition (imagen del chatbot, entrypoint override) ─────
resource "aws_ecs_task_definition" "rag_indexer" {
  family                   = "tfm-rag-indexer"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "1024"  # 1 vCPU
  memory                   = "2048"  # 2 GB (Titan es API; FAISS de 3.5k vectores es ligero)

  execution_role_arn = aws_iam_role.ecs_execution.arn
  task_role_arn      = aws_iam_role.rag_indexer_task.arn

  container_definitions = jsonencode([{
    name       = "rag-indexer"
    image      = local.rag_indexer_image
    essential  = true
    entryPoint = ["python", "/app/docker_entrypoint_indexer.py"]

    environment = [
      { name = "EMBED_PROVIDER",      value = "bedrock" },
      { name = "BEDROCK_REGION",      value = "eu-west-1" },
      { name = "AWS_REGION",          value = "eu-west-1" },
      { name = "GOLD_BUCKET",         value = aws_s3_bucket.gold.bucket },
      { name = "GOLD_PREFIX",         value = "dasweltauto/seat" },
      { name = "VECTOR_STORE_PREFIX", value = "dasweltauto/seat/vector_store" },
    ]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.rag_indexer.name
        awslogs-region        = "eu-west-1"
        awslogs-stream-prefix = "rag-indexer"
      }
    }
  }])

  tags = { Project = "TFM" }
}

# ── EventBridge — IAM Role para lanzar la task ────────────────────────
resource "aws_iam_role" "rag_indexer_eventbridge" {
  name = "tfm-rag-indexer-eventbridge-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "events.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "rag_indexer_runtask" {
  name = "tfm-rag-indexer-runtask"
  role = aws_iam_role.rag_indexer_eventbridge.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "ecs:RunTask"
        Resource = aws_ecs_task_definition.rag_indexer.arn
      },
      {
        Effect   = "Allow"
        Action   = "iam:PassRole"
        Resource = [aws_iam_role.ecs_execution.arn, aws_iam_role.rag_indexer_task.arn]
      },
    ]
  })
}

# ── EventBridge — regla: PUT de gold_ficha_vehiculo.parquet en gold ───
resource "aws_cloudwatch_event_rule" "rag_indexer" {
  name        = "tfm-rag-indexer-on-gold"
  description = "Regenera el índice FAISS (Titan) cuando se actualiza gold_ficha_vehiculo.parquet"
  event_pattern = jsonencode({
    source        = ["aws.s3"]
    "detail-type" = ["Object Created"]
    detail = {
      bucket = { name = [aws_s3_bucket.gold.bucket] }
      object = { key = [local.ficha_key] }
    }
  })
  tags = { Project = "TFM" }
}

resource "aws_cloudwatch_event_target" "rag_indexer" {
  rule      = aws_cloudwatch_event_rule.rag_indexer.name
  target_id = "tfm-rag-indexer-fargate"
  arn       = aws_ecs_cluster.tfm.arn
  role_arn  = aws_iam_role.rag_indexer_eventbridge.arn

  ecs_target {
    task_definition_arn = aws_ecs_task_definition.rag_indexer.arn
    launch_type         = "FARGATE"

    network_configuration {
      subnets          = data.aws_subnets.default.ids
      security_groups  = [aws_security_group.scraper.id]
      assign_public_ip = true
    }
  }
}

# ── Alarma: fallo del indexer ─────────────────────────────────────────
resource "aws_cloudwatch_metric_alarm" "rag_indexer_failed" {
  alarm_name          = "tfm-rag-indexer-failed"
  comparison_operator = "GreaterThanOrEqualToThreshold"
  evaluation_periods  = 1
  metric_name         = "IndexerFailed"
  namespace           = "TFM/RAG"
  period              = 86400
  statistic           = "Sum"
  threshold           = 1
  treat_missing_data  = "notBreaching"
  alarm_description   = "El indexer RAG event-driven falló al regenerar el índice."
  tags                = { Project = "TFM" }
}

# ── Outputs ───────────────────────────────────────────────────────────
output "rag_indexer_task_family" {
  value = aws_ecs_task_definition.rag_indexer.family
}

output "rag_indexer_eventbridge_rule" {
  value = aws_cloudwatch_event_rule.rag_indexer.name
}
