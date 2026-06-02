# TFM — Asistente Virtual para Venta de Vehículos de Ocasión (SEAT/CUPRA)

Trabajo Final de Máster del **Máster Universitario en Ingeniería de Datos Masivos** (La Salle — Universidad Ramon Llull), en colaboración con **SEAT Code**.

Sistema end-to-end que permite buscar y recomendar vehículos de ocasión SEAT y CUPRA mediante consultas en lenguaje natural, usando RAG + LLM multiagente sobre datos curados de [dasweltauto.es](https://www.dasweltauto.es/esp/seat).

## Arquitectura en una mirada

```
Scraping (Playwright, ECS Fargate cron lunes y jueves)
    → Bronze (S3, parquet histórico)
    → Silver (S3, 6 tablas SCD2 + event-log + lifecycle)
    → Gold (S3, 4 tablas curadas SEAT+CUPRA)
    → FAISS (vector store local con bge-m3)
    → 5 agentes LangGraph (Interpretador, Buscador, Recomendador, Conversador, Validador)
    → Streamlit (chat conversacional)
```

La cadena de datos (scraping → bronze → silver → gold) está **automatizada en AWS** (event-driven). El índice FAISS local se refresca solo (tarea programada). El chatbot vive **en local** (decisión deliberada para defender el TFM sin coste de despliegue; el despliegue cloud está documentado como arquitectura de producción).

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

Comparación de **7 estrategias de retrieval (A–G)** —Buscador estructural, FAISS semántico, híbrido secuencial, *late fusion* (RRF simétrico y ponderado) y enrutado condicional (duro y suave)— sobre un *golden set* de **100 consultas** anotadas (P@1/3/5, MRR):

```powershell
$env:PYTHONIOENCODING="utf-8"
venv\Scripts\python.exe -m scripts.evaluar_recomendador
```

**Hallazgo clave:** ninguna intervención del lado del retrieval supera al Buscador estructural → el cuello de botella es el **Interpretador (NLU)**. Resultados y discusión: [`docs/evaluacion_recomendador.md`](docs/evaluacion_recomendador.md).

## Tests

```powershell
venv\Scripts\python.exe -m pytest tests/ -q
```

20 tests de las piezas deterministas (guardrail anti-scrape, fusión RRF, Buscador, Validador).

## Documentación

- **[`.md`](.md)** — documento de referencia principal del proyecto. Estado actual, arquitectura, comandos, decisiones, pendientes.
- **[`docs/bitacora_sesiones.md`](docs/bitacora_sesiones.md)** — índice cronológico de sesiones de trabajo, con enlaces a bitácoras detalladas.
- **[`docs/evaluacion_recomendador.md`](docs/evaluacion_recomendador.md)** — evaluación cuantitativa con tablas y discusión (citable directo en la memoria del TFM).
- **[`docs/TFM_Documentacion.docx`](docs/TFM_Documentacion.docx)** — documentación exhaustiva del scraping.
- **[`docs/Silver_2.0_y_Automatizacion_Event_Driven.md`](docs/Silver_2.0_y_Automatizacion_Event_Driven.md)** — pipeline silver y su automatización.
- **[`docs/escalabilidad_y_arquitectura_produccion.md`](docs/escalabilidad_y_arquitectura_produccion.md)** — qué escala y qué no, y camino a "big data" (pandas→Spark, FAISS→vector store gestionado, Titan, Fargate Service).
- **[`docs/decision_embeddings.md`](docs/decision_embeddings.md)** — bge-m3 vs Titan vs Gemini (decisión y trade-offs).
- **[`docs/frontend_streamlit_buenas_practicas.md`](docs/frontend_streamlit_buenas_practicas.md)** — buenas prácticas, limitaciones y escalado de la capa Streamlit.
- **[`docs/incidente_2026-06-01_scrape_parcial.md`](docs/incidente_2026-06-01_scrape_parcial.md)** — incidente anti-bot, guardrail y resiliencia del pipeline.

## Estructura del proyecto (vista rápida)

```
TFM/
├── scraping/         Playwright + upload S3
├── processing/       bronze→silver y silver→gold
├── rag/              indexer FAISS + retriever bge-m3
├── agents/           5 agentes + grafo LangGraph
├── frontend/         Streamlit
├── evaluation/       golden set (100 consultas) + script de métricas
├── tests/            suite pytest (piezas deterministas)
├── data/             raw, silver, gold, faiss_index (local)
├── docs/             documentación citable
├── infrastructure/   Terraform (3 .tf) + recursos AWS
├── scripts/          QA, evaluación, refresh_chatbot, utilidades
└── .md         ← empezar aquí
```

## Mentores

- **Jonathan Del Campo** — Senior Data Scientist, SEAT Code
- **Dr. Marc Rocas Alonso** — Technical Director of Data & Analytics, SEAT Code
