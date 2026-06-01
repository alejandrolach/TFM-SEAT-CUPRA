# infrastructure/silver_pipeline.tf
# ──────────────────────────────────────────────────────────────────────
# Promoción bronze → silver automatizada con arquitectura event-driven.
#
#   tfm-seatcode-bronze (S3)
#         │  S3 ObjectCreated (cualquier .parquet bajo dasweltauto/seat/*)
#         ▼
#   EventBridge rule `tfm-silver-promoter-on-bronze`
#         │
#         ▼
#   ECS RunTask → tfm-silver-promoter (Fargate)
#         │  reutiliza la imagen `tfm-scraper` con entrypoint distinto
#         │  (docker_entrypoint_silver.py)
#         ▼
#   tfm-seatcode-silver (S3) actualizado
#         │
#         ▼
#   CloudWatch logs + métricas custom (TFM/Silver)
#
# Coste estimado adicional: ~0.05 USD/mes (4 promociones/mes × <1 min)
# ──────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════
# S3 → EventBridge: habilitar notificaciones del bucket bronze
# ══════════════════════════════════════════════════════════════════════
# Por defecto, S3 NO emite eventos a EventBridge. Hay que activarlo con
# este recurso. Una vez activo, cada PutObject/CompleteMultipartUpload en
# el bucket genera un evento `Object Created` en el default event bus.

resource "aws_s3_bucket_notification" "bronze_eventbridge" {
  bucket      = aws_s3_bucket.bronze.id
  eventbridge = true
}


# ══════════════════════════════════════════════════════════════════════
# CloudWatch — log group dedicado para la task silver-promoter
# ══════════════════════════════════════════════════════════════════════

resource "aws_cloudwatch_log_group" "silver_promoter" {
  name              = "/ecs/tfm-silver-promoter"
  retention_in_days = 30

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# IAM — Task Role del silver-promoter
# ══════════════════════════════════════════════════════════════════════
# Diferente al del scraper:
#   - LEE bronze
#   - LEE y ESCRIBE silver (las 6 tablas + particiones de oferta)
#   - ESCRIBE métricas custom en CloudWatch (PutMetricData)
#
# El Execution Role (pull de ECR + logs) se reutiliza del scraper.

resource "aws_iam_role" "silver_promoter_task" {
  name = "tfm-silver-promoter-task-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

# Política S3: read bronze, read+write silver
resource "aws_iam_role_policy" "silver_promoter_s3" {
  name = "tfm-silver-promoter-s3"
  role = aws_iam_role.silver_promoter_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "ReadBronze"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:ListBucket",
        ]
        Resource = [
          aws_s3_bucket.bronze.arn,
          "${aws_s3_bucket.bronze.arn}/*",
        ]
      },
      {
        Sid    = "ReadWriteSilver"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket",
        ]
        Resource = [
          aws_s3_bucket.silver.arn,
          "${aws_s3_bucket.silver.arn}/*",
        ]
      },
    ]
  })
}

# Política CloudWatch: emitir métricas custom (namespace TFM/Silver)
resource "aws_iam_role_policy" "silver_promoter_cloudwatch" {
  name = "tfm-silver-promoter-cloudwatch"
  role = aws_iam_role.silver_promoter_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "cloudwatch:PutMetricData"
      Resource = "*"
      Condition = {
        StringEquals = {
          "cloudwatch:namespace" = "TFM/Silver"
        }
      }
    }]
  })
}


# ══════════════════════════════════════════════════════════════════════
# Security Group para silver-promoter
# ══════════════════════════════════════════════════════════════════════
# Solo egress (necesita salir a internet para S3 y CloudWatch). No
# acepta conexiones entrantes.

resource "aws_security_group" "silver_promoter" {
  name        = "tfm-silver-promoter-sg"
  description = "Egress libre para silver-promoter (S3 + CloudWatch)"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# ECS Task Definition: tfm-silver-promoter
# ══════════════════════════════════════════════════════════════════════
# Reutiliza la imagen `tfm-scraper:latest`. La diferencia con la task
# del scraper es:
#   1. command override → ejecuta docker_entrypoint_silver.py
#   2. Task Role distinto (RW silver, no scrape de la web)
#   3. CPU/RAM mucho menores (4.500 filas no necesita 8 vCPU)
#   4. BRONZE_URI inyectado en runtime por EventBridge (no se setea aquí)

resource "aws_ecs_task_definition" "silver_promoter" {
  family                   = "tfm-silver-promoter"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "1024"  # 1 vCPU — más que suficiente para pandas/pyarrow sobre ~4.500 filas
  memory                   = "2048"  # 2 GB

  execution_role_arn = aws_iam_role.ecs_execution.arn          # reusado del scraper
  task_role_arn      = aws_iam_role.silver_promoter_task.arn   # nuevo, permisos silver

  container_definitions = jsonencode([{
    name      = "silver-promoter"
    image     = "${aws_ecr_repository.scraper.repository_url}:latest"
    essential = true

    # Override del ENTRYPOINT del Dockerfile: en vez de docker_entrypoint.py
    # (scraper), ejecutamos docker_entrypoint_silver.py (promoter).
    entryPoint = ["python", "/app/docker_entrypoint_silver.py"]

    environment = [
      { name = "SILVER_DIR",   value = "s3://${aws_s3_bucket.silver.bucket}/dasweltauto/seat" },
      { name = "CW_NAMESPACE", value = "TFM/Silver" },
      { name = "AWS_REGION",   value = "eu-west-1" },
      # BRONZE_URI lo inyecta EventBridge en cada invocación (containerOverrides)
    ]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.silver_promoter.name
        awslogs-region        = "eu-west-1"
        awslogs-stream-prefix = "promoter"
      }
    }
  }])

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# IAM — Role para que EventBridge pueda lanzar la task silver-promoter
# ══════════════════════════════════════════════════════════════════════

resource "aws_iam_role" "silver_eventbridge" {
  name = "tfm-silver-promoter-eventbridge-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "events.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "silver_eventbridge_runtask" {
  name = "tfm-silver-promoter-runtask"
  role = aws_iam_role.silver_eventbridge.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "ecs:RunTask"
        Resource = aws_ecs_task_definition.silver_promoter.arn
      },
      {
        Effect = "Allow"
        Action = "iam:PassRole"
        Resource = [
          aws_iam_role.ecs_execution.arn,
          aws_iam_role.silver_promoter_task.arn,
        ]
      },
    ]
  })
}


# ══════════════════════════════════════════════════════════════════════
# EventBridge — regla que escucha S3 ObjectCreated en bronze/dasweltauto/seat/*.parquet
# ══════════════════════════════════════════════════════════════════════
# El matcher `wildcard` permite filtrar por path completo. Solo
# disparamos para parquets bajo dasweltauto/seat/. Cualquier upload
# fuera de ese prefijo o con otra extensión es ignorado por
# EventBridge antes de invocar la task → ahorro de coste.

resource "aws_cloudwatch_event_rule" "silver_promoter" {
  name        = "tfm-silver-promoter-on-bronze"
  description = "Dispara silver-promoter cuando se sube un parquet a bronze/dasweltauto/seat/"

  event_pattern = jsonencode({
    source        = ["aws.s3"]
    "detail-type" = ["Object Created"]
    detail = {
      bucket = {
        name = [aws_s3_bucket.bronze.bucket]
      }
      object = {
        key = [{ wildcard = "dasweltauto/seat/*.parquet" }]
      }
    }
  })

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# EventBridge target → ECS RunTask, con BRONZE_URI inyectado
# ══════════════════════════════════════════════════════════════════════
# El input_transformer extrae bucket + key del evento S3 y construye un
# containerOverrides JSON que pasa BRONZE_URI=s3://<bucket>/<key> a la
# task. Se usa heredoc (no jsonencode) porque jsonencode escaparía los
# placeholders <bucket>/<key> y EventBridge no los sustituiría.

resource "aws_cloudwatch_event_target" "silver_promoter" {
  rule      = aws_cloudwatch_event_rule.silver_promoter.name
  target_id = "tfm-silver-promoter-fargate"
  arn       = aws_ecs_cluster.tfm.arn
  role_arn  = aws_iam_role.silver_eventbridge.arn

  ecs_target {
    task_definition_arn = aws_ecs_task_definition.silver_promoter.arn
    launch_type         = "FARGATE"

    network_configuration {
      subnets          = data.aws_subnets.default.ids
      security_groups  = [aws_security_group.silver_promoter.id]
      assign_public_ip = true
    }
  }

  input_transformer {
    input_paths = {
      bucket = "$.detail.bucket.name"
      key    = "$.detail.object.key"
    }

    input_template = <<EOF
{
  "containerOverrides": [
    {
      "name": "silver-promoter",
      "environment": [
        { "name": "BRONZE_URI", "value": "s3://<bucket>/<key>" }
      ]
    }
  ]
}
EOF
  }
}


# ══════════════════════════════════════════════════════════════════════
# CloudWatch Alarms — observabilidad de la cadena
# ══════════════════════════════════════════════════════════════════════
# Tres alarmas defensivas:
#   1. Si el silver-promoter falla → emitirá PromotionFailed=1 → alarma.
#   2. Si la cobertura de filas baja >20% semana a semana (scraper roto
#      o web cambiada) → BronzeFilasLimpias debe estar > 3000.
#   3. Si la duración supera 5 min (algo está mal) → alarma.
#
# Los targets de SNS los deja sin configurar — en producción se cablearían
# a un email o Slack. Para el TFM las alarmas en estado ALARM ya son
# defendibles desde la consola de CloudWatch.

resource "aws_cloudwatch_metric_alarm" "silver_promotion_failed" {
  alarm_name          = "tfm-silver-promotion-failed"
  alarm_description   = "El silver-promoter falló en al menos una promoción reciente"
  namespace           = "TFM/Silver"
  metric_name         = "PromotionFailed"
  statistic           = "Sum"
  period              = 86400  # 1 día
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"

  tags = { Project = "TFM" }
}

resource "aws_cloudwatch_metric_alarm" "silver_filas_bajas" {
  alarm_name          = "tfm-silver-filas-bajas"
  alarm_description   = "El bronze procesado tiene menos filas de lo esperado (scraper roto?)"
  namespace           = "TFM/Silver"
  metric_name         = "BronzeFilasLimpias"
  statistic           = "Average"
  period              = 86400
  evaluation_periods  = 1
  threshold           = 3000
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "notBreaching"

  tags = { Project = "TFM" }
}

resource "aws_cloudwatch_metric_alarm" "silver_duracion_alta" {
  alarm_name          = "tfm-silver-duracion-alta"
  alarm_description   = "Una promoción silver tardó más de 5 minutos"
  namespace           = "TFM/Silver"
  metric_name         = "PromotionDurationSeconds"
  statistic           = "Maximum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 300
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"

  tags = { Project = "TFM" }
}

# 4. Guardrail anti-scrape-parcial (añadido tras el incidente 01/06/2026).
#    El silver-promoter rechaza la promoción cuando el lote limpio es
#    < max(SILVER_MIN_FILAS_ABS, SILVER_MIN_FILAS_RATIO × activos previos)
#    y emite PromotionSkipped=1 en lugar de corromper el lifecycle. Esta
#    alarma avisa de que un scrape vino degradado (el estado bueno se
#    conservó; hay que revisar el scraper). Ver
#    docs/incidente_2026-06-01_scrape_parcial.md.
#
#    NOTA: este recurso se creó imperativamente con `aws cloudwatch
#    put-metric-alarm` (terraform local roto por el bug SSL KB5089549).
#    Antes del próximo `terraform apply` desde CloudShell, importarlo para
#    evitar un error de "ya existe":
#      terraform import aws_cloudwatch_metric_alarm.silver_promotion_skipped tfm-silver-promotion-skipped
resource "aws_cloudwatch_metric_alarm" "silver_promotion_skipped" {
  alarm_name          = "tfm-silver-promotion-skipped"
  alarm_description   = "El silver-promoter rechazó una promoción por lote anómalamente pequeño (guardrail anti-scrape-parcial). El estado bueno se conservó; revisar el scraper."
  namespace           = "TFM/Silver"
  metric_name         = "PromotionSkipped"
  statistic           = "Sum"
  period              = 86400
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# Outputs útiles
# ══════════════════════════════════════════════════════════════════════

output "silver_promoter_task_family" {
  value = aws_ecs_task_definition.silver_promoter.family
}

output "silver_promoter_log_group" {
  value = aws_cloudwatch_log_group.silver_promoter.name
}

output "silver_promoter_eventbridge_rule" {
  value = aws_cloudwatch_event_rule.silver_promoter.name
}
