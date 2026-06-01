# infrastructure/ecs.tf
# ──────────────────────────────────────────────────────────────────────
# Automatización del scraper: ECS Fargate disparado semanalmente por
# EventBridge. La task ejecuta el contenedor `tfm-scraper`, scrapea
# DasWeltAuto, y sube el parquet a tfm-seatcode-bronze.
#
# Coste estimado: ~0.25 USD/mes
#   - ECR storage (1.2 GB imagen):         ~0.12 USD/mes
#   - Fargate (1×/sem × 70 min × 1vCPU):   ~0.06 USD/mes
#   - CloudWatch logs:                      <0.10 USD/mes
#   - EventBridge:                          gratis (<14M eventos/mes)

# ── Data sources ──────────────────────────────────────────────────────
# Usamos la VPC default que viene con cada cuenta AWS (ahorra crear una).
data "aws_caller_identity" "current" {}

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

# ── ECR — repositorio para la imagen del scraper ──────────────────────
resource "aws_ecr_repository" "scraper" {
  name                 = "tfm-scraper"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = {
    Project = "TFM"
  }
}

# Mantener solo las últimas 5 imágenes (ahorra storage en ECR)
resource "aws_ecr_lifecycle_policy" "scraper" {
  repository = aws_ecr_repository.scraper.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep last 5 images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 5
      }
      action = { type = "expire" }
    }]
  })
}

# ── CloudWatch — log group para los logs del contenedor ───────────────
resource "aws_cloudwatch_log_group" "scraper" {
  name              = "/ecs/tfm-scraper"
  retention_in_days = 30

  tags = { Project = "TFM" }
}

# ── IAM — Execution Role ──────────────────────────────────────────────
# Permite a ECS arrancar el contenedor: descargar imagen de ECR +
# escribir logs en CloudWatch. NO da acceso a S3 (eso es el Task Role).
resource "aws_iam_role" "ecs_execution" {
  name = "tfm-scraper-execution-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ecs_execution" {
  role       = aws_iam_role.ecs_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

# ── IAM — Task Role ───────────────────────────────────────────────────
# Permisos que tiene EL CONTENEDOR una vez corriendo. Equivale a las
# credenciales que en local estaban en ~/.aws/credentials. AWS las
# inyecta automáticamente vía metadata service — el código no cambia.
resource "aws_iam_role" "ecs_task" {
  name = "tfm-scraper-task-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "ecs_task_s3" {
  name = "tfm-scraper-s3-bronze-write"
  role = aws_iam_role.ecs_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "s3:PutObject",
        "s3:PutObjectAcl",
        "s3:GetObject",
        "s3:ListBucket",
      ]
      Resource = [
        aws_s3_bucket.bronze.arn,
        "${aws_s3_bucket.bronze.arn}/*",
      ]
    }]
  })
}

# ── Security Group — egress libre, sin ingress ────────────────────────
# El contenedor necesita salir a internet (scraping + S3). No acepta
# conexiones entrantes (no es un servicio).
resource "aws_security_group" "scraper" {
  name        = "tfm-scraper-sg"
  description = "Egress libre para scraper Fargate (scraping + S3)"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Project = "TFM" }
}

# ── ECS Cluster (Fargate) ─────────────────────────────────────────────
resource "aws_ecs_cluster" "tfm" {
  name = "tfm-cluster"
  tags = { Project = "TFM" }
}

# ── ECS Task Definition ───────────────────────────────────────────────
# La "receta" de cómo correr el contenedor: imagen, CPU/RAM, env vars,
# roles IAM, logs. 1 vCPU + 2 GB es suficiente (probado en local con 8
# workers de Playwright).
resource "aws_ecs_task_definition" "scraper" {
  family                   = "tfm-scraper"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "8192"  # 8 vCPU (escalado el 22/05: 1 vCPU→15% cobertura, 2 vCPU→39%, 8 vCPU→ratio threads/worker ≈ 1 igual que en local i5-9600K)
  memory                   = "16384" # 16 GB

  execution_role_arn = aws_iam_role.ecs_execution.arn
  task_role_arn      = aws_iam_role.ecs_task.arn

  container_definitions = jsonencode([{
    name      = "scraper"
    image     = "${aws_ecr_repository.scraper.repository_url}:latest"
    essential = true

    environment = [
      { name = "SCRAPER_MODE", value = "full" },
      { name = "SCRAPER_WORKERS", value = "8" },
      { name = "AWS_BUCKET", value = aws_s3_bucket.bronze.bucket },
      { name = "AWS_PREFIX", value = "dasweltauto/seat" },
      { name = "AWS_REGION", value = "eu-west-1" },
      { name = "DRY_RUN", value = "false" },
      { name = "SKIP_UPLOAD", value = "false" },
    ]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.scraper.name
        awslogs-region        = "eu-west-1"
        awslogs-stream-prefix = "scraper"
      }
    }
  }])

  tags = { Project = "TFM" }
}

# ── EventBridge — IAM Role para invocar la task ───────────────────────
# EventBridge necesita un rol propio para poder lanzar la task ECS.
# Solo puede: ejecutar ESTA task definition + pasar los roles necesarios.
resource "aws_iam_role" "eventbridge" {
  name = "tfm-scraper-eventbridge-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "events.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "eventbridge_runtask" {
  name = "tfm-scraper-runtask"
  role = aws_iam_role.eventbridge.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = "ecs:RunTask"
        Resource = aws_ecs_task_definition.scraper.arn
      },
      {
        Effect = "Allow"
        Action = "iam:PassRole"
        Resource = [
          aws_iam_role.ecs_execution.arn,
          aws_iam_role.ecs_task.arn,
        ]
      },
    ]
  })
}

# ── EventBridge — regla cron (lunes y jueves 03:00 UTC) ───────────────
# AWS cron: minuto hora día-mes mes día-semana año
# (0 3 ? * MON,THU *) = lunes y jueves a las 03:00 UTC = 04:00 hora España (invierno) / 05:00 (verano)
# Cambiado el 01/06/2026 de solo-lunes a lunes+jueves (catálogo más fresco).
# Aplicado por CLI (aws events put-rule) por el bug SSL local de terraform;
# este .tf ya refleja el valor vigente (sin drift).
resource "aws_cloudwatch_event_rule" "scraper_weekly" {
  name                = "tfm-scraper-weekly"
  description         = "Dispara el scraper los lunes y jueves a las 03:00 UTC"
  schedule_expression = "cron(0 3 ? * MON,THU *)"

  tags = { Project = "TFM" }
}

resource "aws_cloudwatch_event_target" "scraper_weekly" {
  rule      = aws_cloudwatch_event_rule.scraper_weekly.name
  target_id = "tfm-scraper-fargate"
  arn       = aws_ecs_cluster.tfm.arn
  role_arn  = aws_iam_role.eventbridge.arn

  ecs_target {
    task_definition_arn = aws_ecs_task_definition.scraper.arn
    launch_type         = "FARGATE"

    network_configuration {
      subnets          = data.aws_subnets.default.ids
      security_groups  = [aws_security_group.scraper.id]
      assign_public_ip = true
    }
  }
}

# ── Outputs útiles ────────────────────────────────────────────────────
output "ecr_repository_url" {
  value       = aws_ecr_repository.scraper.repository_url
  description = "URL para docker tag / docker push"
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.tfm.name
}

output "ecs_task_definition_family" {
  value = aws_ecs_task_definition.scraper.family
}

output "ecs_subnets" {
  value       = data.aws_subnets.default.ids
  description = "Subnets de la VPC default usadas por Fargate"
}

output "ecs_security_group" {
  value = aws_security_group.scraper.id
}
