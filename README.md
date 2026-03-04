# Work Field Correlation Matrix — danube.ai TASK-02/2026

## Quick Start

```bash
pip install scikit-learn numpy
python3 generate_matrix.py
# → writes correlation_matrix.json  (~2 seconds)
```

---

## Problem Statement

180 occupational work fields. Each has a short German label and an English label. We need a pairwise similarity matrix where the score reflects genuine occupational relatedness — useful enough to surface `w_sadm` (System Administration) as a bonus match when a job ad mentions `w_nwa` (Network Administration), and smart enough not to conflate `w_book` (Buchhaltung) with `w_bibl` (Bibliothekswesen) just because they share the substring "b".

The matrix serves two purposes in the Romagnolo platform:
1. **Candidate matching** — correlated fields compensate for incomplete job ads.
2. **Smart search** — searching one field surfaces related ones as suggestions.

Both use cases require cross-field *comparability*: value 8 should mean the same thing whether it's attached to an IT pair or a medical pair.

---

## Approach Considered

### Three-Signal Ensemble (chosen)

Three complementary signals combined into a single weighted score:

| Signal | Weight | What it captures |
|--------|--------|-----------------|
| ISCO-08-inspired hierarchy | **50%** | Structured occupational domain knowledge |
| Concept fingerprint (Jaccard) | **30%** | Cross-lingual semantic relatedness |
| Bilingual TF-IDF (word + char n-grams) | **20%** | Lexical surface similarity |

```
score(A, B) = 0.50 × hierarchy(A, B)
            + 0.30 × concept_jaccard(A, B)
            + 0.20 × tfidf_cosine(A, B)
```

Each signal covers the blind spots of the others. The result is fully offline, deterministic, fast (~2 s), and auditable.

---

## Signal Design

### Signal 1: ISCO-08-inspired Hierarchy (50%)

Each of the 180 fields is assigned to one or more nodes in a three-level tree modelled on ISCO-08:

```
MAJOR (1–9)  →  SUBMAJOR (1–3)  →  MINOR (1–4)
```

Nine MAJOR groups mirror the ISCO-08 structure: IT & Technology, Engineering, Science & Research, Business & Finance, Sales & Marketing, HR/Admin/Operations, Creative & Media, Trades & Crafts, Education & Social.

Similarity is the **maximum** tree-distance score across all cross-field node-pair combinations:

| Relationship | Score |
|---|---|
| Same MINOR node | 1.00 |
| Same SUBMAJOR | 0.60 |
| Same MAJOR | 0.25 |
| No shared ancestor | 0.00 |

Fields with cross-domain roles (e.g. `w_pm` / Project Management belongs to both IT Management and Business Management) are assigned to multiple nodes; the MAX ensures they find appropriate neighbours in both domains.

**Why 50%?** The hierarchy encodes the same kind of structured knowledge that ISCO-08 took decades to develop. For clearly co-domain pairs it produces score 1.0 and should dominate. For fields from different MAJORs it correctly produces 0, providing a strong prior against spurious matches.

---

### Signal 2: Concept Fingerprint (30%)

Each field is mapped to a set of ~80 semantic concept labels (e.g. `{"financial", "accounting", "risk"}`). Similarity = Jaccard coefficient:

```
concept_sim(A, B) = |concepts(A) ∩ concepts(B)| / |concepts(A) ∪ concepts(B)|
```

The concept vocabulary is language-agnostic. `w_acco` (Rechnungswesen / Accountancy) and `w_book` (Buchhaltung / Accounting) both map to `{"accounting", "financial", "administration"}` and score 1.0 despite sharing zero label tokens. `w_cont` (Controlling) and `w_audit` (Auditing) both map to `{"financial", "controlling", "risk", "analysis"}`.

This signal is especially important for niche fields whose labels give little TF-IDF signal (e.g. `w_bestatt` / Funeral → `{"funeral", "social_work"}`) and for fields named very differently in German and English.

**Why 30%?** It is the most semantically expressive signal for cross-lingual pairs, but also the most manually curated and therefore the most prone to gaps. Second-largest weight ensures it shapes results without overriding the structured hierarchy.

---

### Signal 3: Bilingual TF-IDF with Character N-grams (20%)

Two `TfidfVectorizer` matrices are blended equally:

- **Word (1,2)-grams** — direct lexical overlap and multi-word terms like "quality management"
- **Character (3,5)-grams** — handles German compound words: "Maschinenbau" and "Baustoff-Technik" share the trigram "bau"; "Softwareentwicklung" and "Softwarearchitektur" share "software"; "Personalwesen" and "Personalentwicklung" share "personal"

Both the German and English labels are concatenated per field, giving bilingual coverage without any translation step.

**Why 20%?** This signal has the weakest semantic reach for this dataset, but it is entirely data-driven, requires no manual curation, and acts as a reliable safety net for fields poorly covered by the hierarchy or concept map.

---

## Greedy Quota Algorithm (Top-10 Constraint)

All upper-triangle pairs with `score > 0.05` are sorted descending. A pair `(A, B)` is accepted only if **both** A and B still have fewer than 10 accepted neighbours. This guarantees the hard global cap of ≤ 10 neighbours per field while always preferring the highest-scoring pairs.

Sort key: `(ensemble_score, char_tfidf_score)` — the TF-IDF secondary key breaks ties between pairs with identical ensemble scores, ensuring fully deterministic output.

---

## Value Assignment: Global Percentile Rank

**Why not per-field rank?**

A per-field rank assigns `value=10` to every field's best neighbour regardless of actual score. This means `Funeral ↔ Religion` (score 0.30) and `Software Dev ↔ IT Architecture` (score 0.62) could both receive `value=10`. Cross-field comparability — essential for candidate matching — is destroyed.

**Global percentile rank** solves this:

1. All accepted pairs are collected; their scores form a unique sorted list.
2. Each unique score is assigned a rank position (0 = highest).
3. Rank position is linearly mapped to the integer range 1–10:
   ```python
   value = round(10 - (rank / (total_unique - 1)) * 9)
   ```
   clamped to [1, 10].

**Properties:**
- **Monotone**: higher score always yields higher or equal value (0 violations verified)
- **Symmetric**: one score per pair → one value per pair, no asymmetry
- **Comparable across fields**: `value=8` means the same thing everywhere in the matrix
- **Equal scores get equal values**: semantically correct

---

## Output Format

```json
[
  { "code1": "w_acco", "code2": "w_acco",  "value": 10, "score": 1.000000 },
  { "code1": "w_acco", "code2": "w_book",  "value":  9, "score": 0.725200 },
  { "code1": "w_acco", "code2": "w_audit", "value":  8, "score": 0.568600 },
  ...
]
```

| Field | Description |
|---|---|
| `code1`, `code2` | `correlationMatrixId` values; upper triangle (code1 appears before code2 in the original file) |
| `value` | Integer rank 1–10 via global percentile (10 = most similar / self; 1 = least similar among accepted pairs) |
| `score` | Raw ensemble score [0.0–1.0] for downstream re-ranking or threshold adjustment |

---

## Constraint Verification

| # | Constraint | Result |
|---|---|---|
| C1 | Symmetry — upper triangle, zero mirrored duplicates | ✅ |
| C2 | Sparsity — `score > 0.05`; every field has ≤ 10 neighbours | ✅ |
| C2 | Coverage — every field has ≥ 1 neighbour | ✅ |
| C3 | Diagonal — all 180 self-entries, `value=10`, `score=1.0` | ✅ |
| C4 | Value range — integers 1–10 | ✅ |
| — | Monotonicity — higher score → higher or equal value | ✅ 0 violations |

Score range of accepted pairs: `[0.074, 0.887]`

---

## Sanity Checks

| Pair | Score | Expected |
|---|---|---|
| Software Eng ↔ Software Dev (`w_seng` / `w_swe`) | 0.756 | HIGH ✅ |
| Accountancy ↔ Accounting (`w_acco` / `w_book`) | 0.725 | HIGH ✅ |
| Building Architecture ↔ Civil Engineering (`w_archi` / `w_civil`) | 0.703 | HIGH ✅ |
| Mathematics ↔ Physics (`w_math` / `w_phys`) | 0.654 | HIGH ✅ |
| Sales ↔ Sales Field Service (`w_sale` / `w_safo`) | 0.645 | HIGH ✅ |
| Medical Science ↔ Physicians (`w_doc` / `w_medic`) | 0.590 | HIGH ✅ |
| Software Dev ↔ Electrical Engineering | 0.0001 | LOW ✅ |
| Gastronomy ↔ Software Development | 0.000 | ZERO ✅ |

---

## Limitations & Future Work

**No ground truth.** Weights (50/30/20) were set by domain reasoning and validated via sanity checks, not by optimisation against labelled data. A/B testing on match rate and search completion CTR on the Romagnolo platform would be the natural feedback loop.

**Manual curation is a maintenance burden.** The hierarchy and concept map must be updated when new fields are added. A versioned YAML/JSON taxonomy file (rather than Python literals) would make this easier to maintain and review.

**Greedy quota can disadvantage hub fields.** A highly-connected field like `w_pm` (Project Management) fills its budget early; some valid lower-scoring pairs may be excluded. A multi-pass variant — running the quota at decreasing score thresholds — would mitigate this.

**Sentence embeddings remain the gold standard.** With network access and model storage, replacing Signals 1+2 with a multilingual SBERT model would likely outperform this ensemble on semantic precision while Signal 3 could be retained as a fast fallback.

---

## Files

| File | Description |
|---|---|
| `work_fields.json` | Original input (unmodified) |
| `generate_matrix.py` | Matrix generation — run to reproduce |
| `correlation_matrix.json` | Generated output |
| `README.md` | This document |

## Dependencies

```
scikit-learn >= 1.0
numpy        >= 1.21
```

Standard library only beyond that: `json`, `collections`.
