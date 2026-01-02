# RAG Local – Historia de España (LangChain + Ollama)

Este proyecto implementa un **sistema RAG (Retrieval-Augmented Generation) 100 % local**, sin uso de APIs externas ni cuotas, utilizando textos históricos en español como fuente de conocimiento.

El objetivo es **consultar documentos históricos largos sobre la historia de España** (por ejemplo, Historia de España) y obtener respuestas precisas basadas **exclusivamente en el contenido recuperado**.

---

## 🧠 Arquitectura del proyecto

El sistema está compuesto por:

- **LLM local**: Ollama (`llama3`)
- **Embeddings locales**: HuggingFace (`all-MiniLM-L6-v2`)
- **Vector Store**: FAISS
- **Framework RAG**: LangChain
- **Datos**: Archivos `.txt` (Proyecto Gutenberg, dominio público)

Todo el procesamiento se realiza **en local**, sin conexión a servicios cloud.

---

## 📂 Estructura del proyecto

```text
.
├── Ragprueba.py              # Script principal del RAG
├── data/
│   └── historia_espana.txt   # Texto histórico (ej. Proyecto Gutenberg)
├── README.md
└── requirements.txt
