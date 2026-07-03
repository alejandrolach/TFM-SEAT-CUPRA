# Asistente conversacional para la búsqueda de coches de ocasión (SEAT y CUPRA)

Trabajo Final de Máster del Máster Universitario en Ingeniería de Datos Masivos de La Salle (Universidad Ramon Llull), realizado en colaboración con SEAT Code.

El proyecto es un asistente conversacional que ayuda a buscar y recomendar coches de segunda mano de las marcas SEAT y CUPRA. La idea de partida es sencilla: que una persona pueda explicar lo que busca con sus propias palabras, por ejemplo «busco un coche familiar diésel por menos de 20.000 euros», y que el sistema entienda esa petición y le devuelva opciones que encajen, sin tener que configurar a mano filtros técnicos.

## Resumen

Buscar un coche de segunda mano por internet no siempre es una experiencia sencilla. En portales como DasWeltAuto el usuario se encuentra con muchos vehículos disponibles y con filtros que a menudo requieren ciertos conocimientos técnicos, como la potencia, el tipo de cambio, la etiqueta medioambiental o las condiciones de financiación. Esto puede volver la búsqueda confusa, sobre todo para quien no tiene claro qué características necesita. Muchos usuarios terminan saturados por el exceso de opciones y abandonan antes de reservar una cita, lo que afecta a la conversión del concesionario.

A partir de esa necesidad, este trabajo plantea un asistente conversacional para las marcas SEAT y CUPRA. El objetivo es que el usuario explique lo que quiere en lenguaje natural y que el sistema interprete la petición para ofrecerle vehículos adecuados. Por debajo hay un proceso completo y automatizado: primero se extrae la información de los coches disponibles en la web mediante web scraping, después esos datos se limpian, se estructuran y se almacenan en la nube de AWS, y finalmente esa base de datos alimenta un modelo multiagente conectado a un chatbot que entiende la consulta, busca los coches que mejor encajan y devuelve una recomendación.

La evaluación, hecha sobre 100 consultas, apunta a que el principal reto no está tanto en encontrar vehículos dentro del catálogo como en interpretar correctamente lo que el usuario quiere decir. Aun así, el proyecto muestra que el lenguaje natural puede cambiar la forma de buscar coches de ocasión online, reduciendo la dependencia de los filtros técnicos y acercando la búsqueda a una conversación.

## De dónde salen los datos

El catálogo se obtiene de la web de DasWeltAuto (<https://www.dasweltauto.es/esp/seat>) mediante web scraping. A partir de ahí, los datos pasan por una arquitectura medallion en AWS con tres niveles: `bronze` guarda la captura en bruto, `silver` la normaliza y la versiona, y `gold` deja unas tablas curadas y listas para consultar, limitadas a SEAT y CUPRA. Sobre el nivel gold se construye el índice vectorial que usa el asistente para las búsquedas semánticas.

## Estructura del proyecto

```
.
├── scraping/         Extracción de los datos de la web (Playwright) y subida a S3
├── processing/       Transformaciones bronze → silver → gold
├── rag/              Índice vectorial (FAISS) y recuperación de vehículos
├── agents/           Los agentes del asistente y su orquestación con LangGraph
├── frontend/         Interfaz de chat en Streamlit
├── infrastructure/   Infraestructura en AWS descrita con Terraform
├── evaluation/       Conjunto de consultas y resultados de la evaluación
├── tests/            Pruebas automáticas de las partes deterministas
└── scripts/          Utilidades de apoyo y control de calidad
```

El asistente se apoya en cinco agentes que se reparten el trabajo: uno conversa con el usuario y va perfilando lo que necesita, otro traduce esa conversación a filtros, otro busca en el catálogo, otro recomienda y un último comprueba que lo recomendado sea coherente con los datos reales.

## Tecnologías

- **Lenguaje:** Python
- **Scraping:** Playwright y BeautifulSoup
- **Datos y nube:** pandas, PyArrow y AWS (S3, ECS Fargate, EventBridge, CloudWatch), con la infraestructura gestionada mediante Terraform
- **Inteligencia artificial:** un sistema multiagente con LangGraph, recuperación aumentada (RAG) sobre FAISS, embeddings con bge-m3 o Amazon Titan y un modelo de lenguaje servido a través de Ollama
- **Interfaz:** Streamlit

## Mentores

- Jonathan Del Campo, Senior Data Scientist en SEAT Code
- Dr. Marc Rocas Alonso, Technical Director of Data & Analytics en SEAT Code
