# CT Corpus Collector

Recolector robusto de artículos sobre TC (Tomografía Computarizada) para
el sistema de fact-checking RAG del proyecto NLP — Master ML for Health, UC3M.

## Estructura del proyecto

```
corpus_collector/
├── config.py                  # ← Todos los parámetros configurables
├── utils.py                   # ← Logging, HTTP robusto, dataclass Article
├── scraper_medlineplus.py     # ← Scraper web con BFS
├── scraper_openi.py           # ← Colector API JSON
├── collector.py               # ← Orquestador + estadísticas
├── requirements.txt
└── output/
    ├── corpus_ct.jsonl        # ← Corpus final (1 artículo por línea)
    └── collector.log          # ← Log completo
```

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

```bash
# Recolectar todo (MedlinePlus + Open-i)
python collector.py

# Solo MedlinePlus
python collector.py --source medline

# Solo Open-i
python collector.py --source openi

# Cambiar límites (ej: 100 MedlinePlus + 400 Open-i)
python collector.py --max-medline 100 --max-openi 400

# Ver estadísticas del corpus ya recolectado
python collector.py --stats

# Validar integridad del JSONL
python collector.py --validate
```

## Formato del corpus (JSONL)

Cada línea es un JSON con esta estructura:

```json
{
  "uid":        "pmc_PMC1234567",
  "source":     "openi_pmc",
  "url":        "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1234567/",
  "title":      "CT findings in pulmonary embolism",
  "abstract":   "Background: ... Methods: ... Results: ...",
  "sections":   [],
  "modality":   "ct",
  "pmid":       "12345678",
  "pmc_id":     "PMC1234567",
  "mesh_terms": ["Tomography, X-Ray Computed", "Pulmonary Embolism"],
  "figures":    [{"url": "...", "caption": "..."}],
  "query_used": "CT scan chest pulmonary"
}
```

Para artículos de MedlinePlus, `sections` está poblado y `abstract` está vacío:

```json
{
  "uid":      "mpl_a1b2c3d4e5f6",
  "source":   "medlineplus",
  "url":      "https://medlineplus.gov/ency/article/003330.htm",
  "title":    "CT scan",
  "abstract": "",
  "sections": [
    {"heading": "How the test is performed", "text": "You will be asked to..."},
    {"heading": "Risks",                     "text": "CT scans do use radiation..."}
  ],
  "modality": "ct",
  "pmid":     "",
  "pmc_id":   ""
}
```

## Cómo se integra con el pipeline RAG

```python
import json

# Cargar corpus
articles = []
with open("output/corpus_ct.jsonl") as f:
    for line in f:
        articles.append(json.loads(line))

# El campo full_text() del dataclass Article combina todas las secciones
# en un texto continuo listo para chunking y embeddings.

# Metadatos disponibles por chunk (para trazabilidad de fuentes):
#   source, url, title, modality, mesh_terms, pmid, pmc_id
```

## Objetivos de recolección

| Fuente       | Artículos objetivo | Chunks estimados |
|---|---|---|
| MedlinePlus  | ~150–200          | ~600–900         |
| Open-i / PMC | ~400–600          | ~400–600         |
| **Total**    | **~550–800**      | **~1.000–1.500** |

Rango dentro del objetivo del proyecto (200–1.000 artículos).
