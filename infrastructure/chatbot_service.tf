# infrastructure/chatbot_service.tf
# ──────────────────────────────────────────────────────────────────────
# Despliegue del CHATBOT (agentes + Streamlit) como ECS Fargate Service.
#
# A diferencia del scraper/promoters (tasks batch que corren y mueren), el
# chatbot es un SERVICIO web que vive mientras esté levantado. Para la DEMO:
#   - 1 sola task (desired_count = 1), IP pública directa (sin ALB).
#   - Embeddings con Amazon Titan (Bedrock); LLM con Ollama Cloud.
#   - Se levanta para enseñarlo y se apaga después (poner desired_count = 0
#     o `terraform destroy -target=aws_ecs_service.chatbot`). El coste real es
#     el servicio 24/7; Titan en sí cuesta céntimos. Por eso NO se deja fijo.
#
# Reutiliza del ecs.tf: data.aws_vpc.default, data.aws_subnets.default,
# aws_ecs_cluster.tfm. El repo ECR (tfm-chatbot) se creó por CLI (no se
# gestiona aquí); la task lo referencia por URL.
#
# La OLLAMA_API_KEY se guarda en SSM Parameter Store (SecureString) — NO en
# este fichero (que va a git). Crear antes del apply:
#   aws ssm put-parameter --name /tfm/chatbot/OLLAMA_API_KEY \
#     --type SecureString --value <key> --overwrite --region eu-west-1

locals {
  chatbot_image = "052124709434.dkr.ecr.eu-west-1.amazonaws.com/tfm-chatbot:latest"
  ollama_key_ssm = "/tfm/chatbot/OLLAMA_API_KEY"
}

# ── CloudWatch — logs del chatbot ─────────────────────────────────────
resource "aws_cloudwatch_log_group" "chatbot" {
  name              = "/ecs/tfm-chatbot"
  retention_in_days = 30
  tags              = { Project = "TFM" }
}

# ── IAM — Execution Role propio (pull ECR + logs + leer el secret SSM) ─
resource "aws_iam_role" "chatbot_execution" {
  name = "tfm-chatbot-execution-role"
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

resource "aws_iam_role_policy_attachment" "chatbot_execution" {
  role       = aws_iam_role.chatbot_execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

# Permitir al execution role leer la API key de Ollama desde SSM (para inyectarla
# como secret en el contenedor al arrancar).
resource "aws_iam_role_policy" "chatbot_execution_ssm" {
  name = "tfm-chatbot-read-ssm"
  role = aws_iam_role.chatbot_execution.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["ssm:GetParameters"]
      Resource = "arn:aws:ssm:eu-west-1:${data.aws_caller_identity.current.account_id}:parameter${local.ollama_key_ssm}"
    }]
  })
}

# ── IAM — Task Role: el contenedor solo necesita invocar Titan en Bedrock ─
resource "aws_iam_role" "chatbot_task" {
  name = "tfm-chatbot-task-role"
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

resource "aws_iam_role_policy" "chatbot_bedrock" {
  name = "tfm-chatbot-bedrock-invoke"
  role = aws_iam_role.chatbot_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["bedrock:InvokeModel"]
      Resource = "arn:aws:bedrock:eu-west-1::foundation-model/amazon.titan-embed-text-v2:0"
    }]
  })
}

# Lectura del gold + índice de S3 al arrancar (entrypoint docker_entrypoint_chatbot.py).
resource "aws_iam_role_policy" "chatbot_s3_gold" {
  name = "tfm-chatbot-read-gold"
  role = aws_iam_role.chatbot_task.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["s3:GetObject", "s3:ListBucket"]
      Resource = [
        aws_s3_bucket.gold.arn,
        "${aws_s3_bucket.gold.arn}/*",
      ]
    }]
  })
}

# ── Security Group — abre el 8501 (Streamlit) a internet para la demo ──
resource "aws_security_group" "chatbot" {
  name        = "tfm-chatbot-sg"
  description = "Chatbot Streamlit: ingress 8501 (demo), egress libre"
  vpc_id      = data.aws_vpc.default.id

  ingress {
    description = "Streamlit (demo). Restringir a tu IP si se quiere mas privado."
    from_port   = 8501
    to_port     = 8501
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Project = "TFM" }
}

# ── ECS Task Definition ───────────────────────────────────────────────
resource "aws_ecs_task_definition" "chatbot" {
  family                   = "tfm-chatbot"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "1024"  # 1 vCPU
  memory                   = "2048"  # 2 GB (catálogo + índice FAISS + Streamlit)

  execution_role_arn = aws_iam_role.chatbot_execution.arn
  task_role_arn      = aws_iam_role.chatbot_task.arn

  container_definitions = jsonencode([{
    name      = "chatbot"
    image     = local.chatbot_image
    essential = true

    portMappings = [{ containerPort = 8501, protocol = "tcp" }]

    environment = [
      { name = "EMBED_PROVIDER",      value = "bedrock" },
      { name = "BEDROCK_REGION",      value = "eu-west-1" },
      { name = "AWS_REGION",          value = "eu-west-1" },
      { name = "LLM_PROVIDER",        value = "ollama" },
      { name = "OLLAMA_BASE_URL",     value = "https://ollama.com" },
      { name = "OLLAMA_LLM_MODEL",    value = "gpt-oss:120b-cloud" },
      { name = "OLLAMA_VERIFY_SSL",   value = "true" },
      # Sincronizar gold + índice desde S3 al arrancar (último índice del rag-indexer).
      { name = "SYNC_FROM_S3",        value = "true" },
      { name = "GOLD_BUCKET",         value = aws_s3_bucket.gold.bucket },
      { name = "GOLD_PREFIX",         value = "dasweltauto/seat" },
      { name = "VECTOR_STORE_PREFIX", value = "dasweltauto/seat/vector_store" },
    ]

    secrets = [
      { name = "OLLAMA_API_KEY", valueFrom = "arn:aws:ssm:eu-west-1:${data.aws_caller_identity.current.account_id}:parameter${local.ollama_key_ssm}" },
    ]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.chatbot.name
        awslogs-region        = "eu-west-1"
        awslogs-stream-prefix = "chatbot"
      }
    }
  }])

  tags = { Project = "TFM" }
}

# ── ECS Service ───────────────────────────────────────────────────────
# Apagado por defecto (desired_count = 0): es un servicio de DEMO, no se deja
# 24/7. Encender/apagar a mano:
#   aws ecs update-service --cluster tfm-cluster --service tfm-chatbot-svc \
#     --desired-count 1   (encender)  | 0 (apagar) --region eu-west-1
# El lifecycle ignore_changes evita que un `terraform apply` pise el
# desired_count que hayas puesto por CLI (no lo re-enciende ni lo apaga solo).
resource "aws_ecs_service" "chatbot" {
  name            = "tfm-chatbot-svc"
  cluster         = aws_ecs_cluster.tfm.id
  task_definition = aws_ecs_task_definition.chatbot.arn
  desired_count   = 0
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.chatbot.id]
    assign_public_ip = true
  }

  lifecycle {
    ignore_changes = [desired_count]
  }

  tags = { Project = "TFM" }
}

# ── Outputs ───────────────────────────────────────────────────────────
output "chatbot_service_name" {
  value = aws_ecs_service.chatbot.name
}

output "chatbot_sg_id" {
  value = aws_security_group.chatbot.id
}
