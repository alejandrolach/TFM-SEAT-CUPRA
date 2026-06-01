# infrastructure/gold_pipeline.tf
# ──────────────────────────────────────────────────────────────────────
# Promoción silver → gold automatizada con arquitectura event-driven.
#
#   tfm-seatcode-silver (S3)
#         │  S3 ObjectCreated en vehiculo_lifecycle.parquet
#         │  (último archivo que escribe el silver-promoter → marker file
#         │   que garantiza que el silver está completo antes de regenerar gold)
#         ▼
#   EventBridge rule `tfm-gold-promoter-on-silver`
#         │
#         ▼
#   ECS RunTask → tfm-gold-promoter (Fargate)
#         │  reutiliza la imagen `tfm-scraper` con entrypoint distinto
#         │  (docker_entrypoint_gold.py)
#         ▼
#   tfm-seatcode-gold (S3) — 4 tablas actualizadas
#         │
#         ▼
#   CloudWatch logs + métricas custom (TFM/Gold)
#
# Filosofía: silver→gold es idempotente, regenera el gold entero a partir
# del silver completo. No es incremental como bronze→silver (SCD2). Por
# eso no necesita BRONZE_URI ni input_transformer en EventBridge.
#
# Coste estimado adicional: ~0.04 USD/mes (4 promociones/mes × <30 s).
# ──────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════
# S3 → EventBridge: habilitar notificaciones del bucket silver
# ══════════════════════════════════════════════════════════════════════
# El bucket bronze ya tiene notifications activado en silver_pipeline.tf.
# Para que silver pueda disparar event-driven hacia gold hay que activar
# notifications también en el bucket silver.

resource "aws_s3_bucket_notification" "silver_eventbridge" {
  bucket      = aws_s3_bucket.silver.id
  eventbridge = true
}


# ══════════════════════════════════════════════════════════════════════
# CloudWatch — log group dedicado para la task gold-promoter
# ══════════════════════════════════════════════════════════════════════

resource "aws_cloudwatch_log_group" "gold_promoter" {
  name              = "/ecs/tfm-gold-promoter"
  retention_in_days = 30

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# IAM — Task Role del gold-promoter
# ══════════════════════════════════════════════════════════════════════
# Permisos:
#   - LEE silver (las 6 tablas)
#   - LEE y ESCRIBE gold (4 tablas analíticas)
#   - ESCRIBE métricas custom en CloudWatch (namespace TFM/Gold)
#
# El Execution Role (pull de ECR + logs) se reutiliza del scraper.

resource "aws_iam_role" "gold_promoter_task" {
  name = "tfm-gold-promoter-task-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

# Política S3: read silver, read+write gold
resource "aws_iam_role_policy" "gold_promoter_s3" {
  name = "tfm-gold-promoter-s3"
  role = aws_iam_role.gold_promoter_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "ReadSilver"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:ListBucket",
        ]
        Resource = [
          aws_s3_bucket.silver.arn,
          "${aws_s3_bucket.silver.arn}/*",
        ]
      },
      {
        Sid    = "ReadWriteGold"
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket",
        ]
        Resource = [
          aws_s3_bucket.gold.arn,
          "${aws_s3_bucket.gold.arn}/*",
        ]
      },
    ]
  })
}

# Política CloudWatch: emitir métricas custom (namespace TFM/Gold)
resource "aws_iam_role_policy" "gold_promoter_cloudwatch" {
  name = "tfm-gold-promoter-cloudwatch"
  role = aws_iam_role.gold_promoter_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = "cloudwatch:PutMetricData"
      Resource = "*"
      Condition = {
        StringEquals = {
          "cloudwatch:namespace" = "TFM/Gold"
        }
      }
    }]
  })
}


# ══════════════════════════════════════════════════════════════════════
# Security Group para gold-promoter
# ══════════════════════════════════════════════════════════════════════

resource "aws_security_group" "gold_promoter" {
  name        = "tfm-gold-promoter-sg"
  description = "Egress libre para gold-promoter (S3 + CloudWatch)"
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
# ECS Task Definition: tfm-gold-promoter
# ══════════════════════════════════════════════════════════════════════
# Reutiliza la imagen `tfm-scraper:latest`. Entrypoint override.

resource "aws_ecs_task_definition" "gold_promoter" {
  family                   = "tfm-gold-promoter"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "1024" # 1 vCPU — pandas sobre ~3.700 filas, holgado
  memory                   = "2048" # 2 GB

  execution_role_arn = aws_iam_role.ecs_execution.arn # reusado del scraper
  task_role_arn      = aws_iam_role.gold_promoter_task.arn

  container_definitions = jsonencode([{
    name      = "gold-promoter"
    image     = "${aws_ecr_repository.scraper.repository_url}:latest"
    essential = true

    # Override del ENTRYPOINT del Dockerfile
    entryPoint = ["python", "/app/docker_entrypoint_gold.py"]

    environment = [
      { name = "SILVER_DIR", value = "s3://${aws_s3_bucket.silver.bucket}/dasweltauto/seat" },
      { name = "GOLD_DIR", value = "s3://${aws_s3_bucket.gold.bucket}/dasweltauto/seat" },
      { name = "CW_NAMESPACE", value = "TFM/Gold" },
      { name = "AWS_REGION", value = "eu-west-1" },
    ]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.gold_promoter.name
        awslogs-region        = "eu-west-1"
        awslogs-stream-prefix = "promoter"
      }
    }
  }])

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# IAM — Role para que EventBridge pueda lanzar la task gold-promoter
# ══════════════════════════════════════════════════════════════════════

resource "aws_iam_role" "gold_eventbridge" {
  name = "tfm-gold-promoter-eventbridge-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "events.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "gold_eventbridge_runtask" {
  name = "tfm-gold-promoter-runtask"
  role = aws_iam_role.gold_eventbridge.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "ecs:RunTask"
        Resource = aws_ecs_task_definition.gold_promoter.arn
      },
      {
        Effect = "Allow"
        Action = "iam:PassRole"
        Resource = [
          aws_iam_role.ecs_execution.arn,
          aws_iam_role.gold_promoter_task.arn,
        ]
      },
    ]
  })
}


# ══════════════════════════════════════════════════════════════════════
# EventBridge — regla que escucha S3 ObjectCreated en
# silver/dasweltauto/seat/vehiculo_lifecycle.parquet (marker file)
# ══════════════════════════════════════════════════════════════════════
# Patrón "marker file": el silver-promoter escribe `vehiculo_lifecycle.parquet`
# como ÚLTIMO paso del pipeline (paso [5/6]). Disparar gold sólo en ese
# archivo garantiza que el silver está completo y evita ejecutar gold 5
# veces seguidas (uno por cada archivo del silver-promoter).

resource "aws_cloudwatch_event_rule" "gold_promoter" {
  name        = "tfm-gold-promoter-on-silver"
  description = "Dispara gold-promoter cuando se actualiza vehiculo_lifecycle.parquet en silver"

  event_pattern = jsonencode({
    source        = ["aws.s3"]
    "detail-type" = ["Object Created"]
    detail = {
      bucket = {
        name = [aws_s3_bucket.silver.bucket]
      }
      object = {
        key = ["dasweltauto/seat/vehiculo_lifecycle.parquet"]
      }
    }
  })

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# EventBridge target → ECS RunTask
# ══════════════════════════════════════════════════════════════════════
# A diferencia del silver-promoter, no inyectamos nada del evento:
# el pipeline silver→gold no es incremental, regenera todo el gold.

resource "aws_cloudwatch_event_target" "gold_promoter" {
  rule      = aws_cloudwatch_event_rule.gold_promoter.name
  target_id = "tfm-gold-promoter-fargate"
  arn       = aws_ecs_cluster.tfm.arn
  role_arn  = aws_iam_role.gold_eventbridge.arn

  ecs_target {
    task_definition_arn = aws_ecs_task_definition.gold_promoter.arn
    launch_type         = "FARGATE"

    network_configuration {
      subnets          = data.aws_subnets.default.ids
      security_groups  = [aws_security_group.gold_promoter.id]
      assign_public_ip = true
    }
  }
}


# ══════════════════════════════════════════════════════════════════════
# CloudWatch Alarms — observabilidad de la cadena
# ══════════════════════════════════════════════════════════════════════

resource "aws_cloudwatch_metric_alarm" "gold_promotion_failed" {
  alarm_name          = "tfm-gold-promotion-failed"
  alarm_description   = "El gold-promoter falló en al menos una promoción reciente"
  namespace           = "TFM/Gold"
  metric_name         = "PromotionFailed"
  statistic           = "Sum"
  period              = 86400 # 1 día
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"

  tags = { Project = "TFM" }
}

resource "aws_cloudwatch_metric_alarm" "gold_catalogo_bajo" {
  alarm_name          = "tfm-gold-catalogo-bajo"
  alarm_description   = "El gold_catalogo tiene menos filas de lo esperado (filtro de negocio o silver roto)"
  namespace           = "TFM/Gold"
  metric_name         = "GoldCatalogoFilas"
  statistic           = "Average"
  period              = 86400
  evaluation_periods  = 1
  threshold           = 2000 # típico ~3.642 SEAT+CUPRA activos; bajo este umbral algo va mal
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "notBreaching"

  tags = { Project = "TFM" }
}

resource "aws_cloudwatch_metric_alarm" "gold_duracion_alta" {
  alarm_name          = "tfm-gold-duracion-alta"
  alarm_description   = "Una promoción gold tardó más de 5 minutos"
  namespace           = "TFM/Gold"
  metric_name         = "PromotionDurationSeconds"
  statistic           = "Maximum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 300
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"

  tags = { Project = "TFM" }
}


# ══════════════════════════════════════════════════════════════════════
# Outputs útiles
# ══════════════════════════════════════════════════════════════════════

output "gold_promoter_task_family" {
  value = aws_ecs_task_definition.gold_promoter.family
}

output "gold_promoter_log_group" {
  value = aws_cloudwatch_log_group.gold_promoter.name
}

output "gold_promoter_eventbridge_rule" {
  value = aws_cloudwatch_event_rule.gold_promoter.name
}
