# TFM — Asistente Virtual para Venta de Vehículos de Ocasión (SEAT/CUPRA)

Trabajo Final de Máster del **Máster Universitario en Ingeniería de Datos Masivos** (La Salle — Universidad Ramon Llull), en colaboración con **SEAT Code**.

Sistema end-to-end que permite buscar y recomendar vehículos de ocasión SEAT y CUPRA mediante consultas en lenguaje natural, usando RAG + LLM multiagente sobre datos curados de [dasweltauto.es](https://www.dasweltauto.es/esp/seat).

## Arquitectura en una mirada

```
Scraping (Playwright, ECS Fargate cron)
    → Bronze (S3, parquet histórico)
    → Silver (S3, 6 tablas SCD2 + event-log + lifecycle)
    → Gold (S3, 4 tablas curadas SEAT+CUPRA)
    → FAISS (vector store local con bge-m3)
    → 5 agentes LangGraph (Interpretador, Buscador, Recomendador, Conversador, Validador)
    → Streamlit (chat conversacional)
```

Las tres primeras capas están **automatizadas en AWS** (event-driven, ~1,62 USD/mes). El chatbot vive **en local** (decisión deliberada para defender el TFM sin coste de despliegue).

## Arrancar el chatbot

Requisitos: Python 3.13, Ollama instalado y daemon en `localhost:11434`, modelo `bge-m3` descargado.

```powershell
cd D:\TFM\TFM
venv\Scripts\activate
$env:PYTHONIOENCODING="utf-8"
venv\Scripts\streamlit.exe run frontend/app.py
# → http://localhost:8501
```

## Evaluación cuantitativa

Comparación de 3 modos de retrieval (Buscador estructural, FAISS semántico, Híbrido) sobre 65 consultas anotadas:

```powershell
$env:PYTHONIOENCODING="utf-8"
venv\Scripts\python.exe -m scripts.evaluar_recomendador
```

Resultados y discusión: [`docs/evaluacion_recomendador.md`](docs/evaluacion_recomendador.md).

## Documentación

- **[`.md`](.md)** — documento de referencia principal del proyecto. Estado actual, arquitectura, comandos, decisiones, pendientes.
- **[`docs/bitacora_sesiones.md`](docs/bitacora_sesiones.md)** — índice cronológico de sesiones de trabajo, con enlaces a bitácoras detalladas.
- **[`docs/evaluacion_recomendador.md`](docs/evaluacion_recomendador.md)** — evaluación cuantitativa con tablas y discusión (citable directo en la memoria del TFM).
- **[`docs/TFM_Documentacion.docx`](docs/TFM_Documentacion.docx)** — documentación exhaustiva del scraping.
- **[`docs/Silver_2.0_y_Automatizacion_Event_Driven.md`](docs/Silver_2.0_y_Automatizacion_Event_Driven.md)** — pipeline silver y su automatización.

## Estructura del proyecto (vista rápida)

```
TFM/
├── scraping/         Playwright + upload S3
├── processing/       bronze→silver y silver→gold
├── rag/              indexer FAISS + retriever bge-m3
├── agents/           5 agentes + grafo LangGraph
├── frontend/         Streamlit
├── evaluation/       golden set + script de métricas
├── data/             raw, silver, gold, faiss_index (local)
├── docs/             documentación citable
├── infrastructure/   Terraform (3 .tf, 48 recursos en AWS)
├── scripts/          QA, evaluación, utilidades
└── .md         ← empezar aquí
```

## Mentores

- **Jonathan Del Campo** — Senior Data Scientist, SEAT Code
- **Dr. Marc Rocas Alonso** — Technical Director of Data & Analytics, SEAT Code
