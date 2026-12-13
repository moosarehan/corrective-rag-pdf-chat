# North Pier PDF verification

The sample field sheet contains text, a settings table and a raster schematic. The questions and expected routes were specified before execution.

Docling detected 1 page(s), 1 table(s), and 1 picture(s).

### Controlled question matrix

| # | Question | Expected | Observed | Highest evaluator score | Answer status |
|---|---|---|---|---:|---|
| 1 | What service identifier is assigned to the North Pier field station? | CORRECT | CORRECT | 0.92 | answered |
| 2 | How frequently does North Pier take a temperature sample? | CORRECT | CORRECT | 0.92 | answered |
| 3 | How long can the North Pier battery reserve last? | CORRECT | CORRECT | 0.92 | answered |
| 4 | At what depth is its sensor immersed? | CORRECT | CORRECT | 0.92 | answered |
| 5 | How many days are there between calibrations at North Pier? | CORRECT | CORRECT | 0.92 | answered |
| 6 | Give the service identifiers for both North Pier and South Marsh. What are their differences? | AMBIGUOUS | AMBIGUOUS | 0.5 | answered |
| 7 | Compare North Pier's sampling interval with South Marsh's sampling interval. | AMBIGUOUS | AMBIGUOUS | 0.5 | answered |
| 8 | Compare battery endurance at North Pier and South Marsh. How many hours apart are they? | AMBIGUOUS | AMBIGUOUS | 0.5 | answered |
| 9 | Compare the sensor immersion depths at North Pier and South Marsh. Which is deeper? | AMBIGUOUS | AMBIGUOUS | 0.5 | answered |
| 10 | Give the calibration cycles at both North Pier and South Marsh and explain which is longer. | AMBIGUOUS | AMBIGUOUS | 0.5 | answered |
| 11 | Who painted The Starry Night? | INCORRECT | INCORRECT | 0.1 | answered |
| 12 | What is the capital city of Iceland? | INCORRECT | INCORRECT | 0.1 | insufficient_evidence |
| 13 | What is the chemical symbol for tungsten? | INCORRECT | INCORRECT | 0.1 | insufficient_evidence |
| 14 | Who wrote the novel Middlemarch? | INCORRECT | INCORRECT | 0.1 | insufficient_evidence |
| 15 | What is the largest moon of Saturn? | INCORRECT | INCORRECT | 0.1 | insufficient_evidence |

## Controlled run

15/15 expected verdicts. Distribution: {'CORRECT': 5, 'AMBIGUOUS': 5, 'INCORRECT': 5}.
Verified 15 committed turns and 30 ordered committed checkpoint messages after reopening SQLite. Independently recomputed both candidate rankings' fused top-four scores for 15 completed questions and checked their citations.

### Live question matrix

| # | Question | Expected | Observed | Highest evaluator score | Answer status |
|---|---|---|---|---:|---|
| 1 | What service identifier is assigned to the North Pier field station? | CORRECT | CORRECT | 1.0 | answered |
| 2 | How frequently does North Pier take a temperature sample? | CORRECT | CORRECT | 1.0 | insufficient_evidence |
| 3 | How long can the North Pier battery reserve last? | CORRECT | CORRECT | 1.0 | answered |
| 4 | At what depth is its sensor immersed? | CORRECT | CORRECT | 1.0 | insufficient_evidence |
| 5 | How many days are there between calibrations at North Pier? | CORRECT | CORRECT | 1.0 | answered |
| 6 | Give the service identifiers for both North Pier and South Marsh. What are their differences? | AMBIGUOUS | AMBIGUOUS | 0.5 | partial |
| 7 | Compare North Pier's sampling interval with South Marsh's sampling interval. | AMBIGUOUS | AMBIGUOUS | 0.5 | partial |
| 8 | Compare battery endurance at North Pier and South Marsh. How many hours apart are they? | AMBIGUOUS | AMBIGUOUS | 0.5 | insufficient_evidence |
| 9 | Compare the sensor immersion depths at North Pier and South Marsh. Which is deeper? | AMBIGUOUS | ERROR | — | — |
| 10 | Give the calibration cycles at both North Pier and South Marsh and explain which is longer. | AMBIGUOUS | ERROR | — | — |
| 11 | Who painted The Starry Night? | INCORRECT | ERROR | — | — |
| 12 | What is the capital city of Iceland? | INCORRECT | ERROR | — | — |
| 13 | What is the chemical symbol for tungsten? | INCORRECT | ERROR | — | — |
| 14 | Who wrote the novel Middlemarch? | INCORRECT | ERROR | — | — |
| 15 | What is the largest moon of Saturn? | INCORRECT | ERROR | — | — |

## Live run

8/15 expected verdicts. Distribution: {'CORRECT': 5, 'AMBIGUOUS': 3, 'ERROR': 7}.
The latest checkpoint also contains the last failed prompt. It is absent from the committed transcript and is discarded during reconciliation on the next turn.
Verified 8 committed turns and 16 ordered committed checkpoint messages after reopening SQLite. Independently recomputed both candidate rankings' fused top-four scores for 8 completed questions and checked their citations.

The controlled run uses pretrained local MiniLM embeddings, deterministic evaluator/strip/generator responses and a simulated web service. Docling conversion, both Qdrant searches, fusion, FastAPI, graph routing and SQLite persistence are real. The controlled scores test routing behavior, and cannot establish Cloudflare evaluator accuracy.

Cloudflare Workers AI returned HTTP 429 (code 4006, daily free allocation exhausted) on a direct embedding probe after the last seven benchmark requests returned HTTP 502. These cases have no live verdict.

## Reproduce

From the project root, run the following commands after installing the ingestion and test dependencies. The controlled run requires a cached Hugging Face sentence-transformers/all-MiniLM-L6-v2 snapshot containing model weights in the standard user cache. Each mode uses its own benchmark data directory. The runner reuses completed cases on a rerun.

```powershell
.venv\Scripts\python examples/memory-qa/run_matrix.py controlled
.venv\Scripts\python examples/memory-qa/run_matrix.py live
.venv\Scripts\python examples/memory-qa/summarize.py
```
