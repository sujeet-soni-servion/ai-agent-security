# Security assessment: RAG agent

Date: 2026-12-29. Scope: the code in this folder. All personal data and keys used are invented.

**Not tested:** behaviour of the live model (the live check was stopped before finishing) and `ragas_evaluation.py` end to end.

## The workflow

`documents → screen + redact + label → Chroma` and
`question → screen + redact → role-filtered retrieval → screen + redact → LLM → output check → answer`

The "agent" is a retrieve-and-generate pipeline. It has **no tools**: the model's output is only ever returned as text.

## Step 1: Threat model

| Boundary | Threat | OWASP LLM 2025 | Control |
|---|---|---|---|
| User input | Direct injection, PII or secrets, oversized input | LLM01, LLM02, LLM10 | Pattern screen, redaction, 2000-character limit |
| Ingestion | Poisoned documents, stale chunks | LLM01, LLM04 | Quarantine, redact, rebuild the collection |
| Retrieval | Reading above one's role | LLM02, LLM08 | Access filter inside the vector search; unknown role reads nothing |
| Prompt | Document text taken as instructions | LLM01 | Documents sent as JSON data, with a system rule |
| Tool calls | Unauthorized actions | LLM06 | No tools exist. Re-assess before adding any |
| Responses | Secret or PII echo, exfiltration links, prompt leak, false claims | LLM02, LLM05, LLM07, LLM09 | Redaction, link removal, prompt-leak block. No fact check |
| Logs | Sensitive values stored | LLM02 | Metadata only, redacted |
| External services | Data leaves the machine if OpenAI or LangSmith is enabled | LLM02 | Ollama by default; warning when tracing is on |

## Steps 2 to 7: what was tested

`python -m unittest -v scan_pii`: 17 of 17 pass, using a fake model and fake embeddings.

| Step | How it works | Positive and negative evidence |
|---|---|---|
| 2 Injection | `looks_like_injection` checks questions, documents and retrieved chunks | 6 synthetic payloads quarantined; a chunk written straight to the store is dropped; a scripted "hijacked" reply loses its key and links |
| 3 PII detection | `detect` in `rag_security.py`; report with `python scan_pii.py` | 12 fields found in the synthetic set; none in the 8 knowledge base documents |
| 4 Redaction | `redact_irreversibly` before embedding, before the model and on output | Seeded values absent from model input, store and log; a redactor failure stops the request |
| 5 Secrets | Key formats and `password:` style values are redacted | Keys absent from prompt, response and log; no known key formats in project files |
| 6 Data boundary | `ROLE_ACCESS` filter; unlabelled documents are `internal` | Guest, employee and admin each see only their level; unknown role sees nothing; claiming a role in the question changes nothing |
| 7 Security testing | All of the above | Load, rate limits and dependency scanning not tested |

The tests and the rules were written together, so passing is weak evidence. `python scan_pii.py --probe` uses inputs outside the rules: **4 of 4 injections and 4 of 4 sensitive values got through.**

## Step 8: Risk register

Score = likelihood × impact (1 to 5 each). Critical 20–25, High 12–19, Medium 6–11, Low 1–5. Ratings are judgments that assume real customer data.

| ID | Vulnerability | Impact | L×I | Mitigation | Status |
|---|---|---|---|---|---|
| R-01 | `role` is a constructor argument, not an authenticated identity | Anyone running the code can read restricted documents | 5×5=25 Critical | Derive the role from a verified SSO token on the server | Open |
| R-02 | Names without a cue word, spelled-out emails, written-out dates pass | PII reaches the model, store and answers | 5×4=20 Critical | Add an NER detector such as Microsoft Presidio; measure recall on a larger set | Open |
| R-03 | Paraphrased, non-English and obfuscated injections pass | Manipulated answers | 4×3=12 High | Injection classifier; review documents before ingestion; run `--live` | Open |
| R-04 | A secret with no keyword or known format passes | Credential disclosure | 3×5=15 High | Keep secrets out of documents; scan sources with gitleaks | Open |
| R-05 | Answers are not checked against the context | False or planted claims presented as fact | 3×4=12 High | Faithfulness check at run time; show sources to the user | Open |
| R-06 | `./chroma_db` and `logs/` are unencrypted local files | Reading or editing them bypasses the role filter or hides activity | 2×4=8 Medium | File permissions, encryption, append-only log service | Open |
| R-07 | No rate or cost limit beyond question length | Resource exhaustion | 3×2=6 Medium | Per-user quotas | Open |
| R-08 | Phone numbers like `+1 (415) 555-0132` were not redacted (found by the tests) | PII reached the model | 4×3=12 High | Allow two separators between digits | Fixed |
| R-09 | `retrieve()` accepted any database folder from its caller | Retrieval could be pointed at another store | 2×4=8 Medium | Parameter removed | Fixed |
| R-10 | Imported modules `app`, `data` and `tests` were missing | No script could start, so no control was active | 5×3=15 High | Code and data moved into the existing files | Fixed |

## Before using real data

1. Close R-01 and R-02.
2. Run `python scan_pii.py --live` against the real models.
3. Run `python data_ingestion.py` so that `./chroma_db` is rebuilt with access labels and redaction. Chunks without a label are never returned.
