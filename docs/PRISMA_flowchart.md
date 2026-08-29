# PRISMA 2020 Flowchart — Screening and Eligibility Flow

This page reproduces the search, screening and inclusion flow of Figure 1 of the
manuscript. Every count here is taken from that figure; where the two ever disagree,
the manuscript is authoritative and this file is the error.

```mermaid
flowchart TD
    subgraph Identification
        A[Database search: IEEE, ACM, arXiv, Springer
N = 2,175]
        B[Grey-literature search
N = 28]
    end

    subgraph Screening
        C[Records after automated deduplication
N = 1,847]
        D[Manual screening of title and abstract
N = 1,847]
        E[Screening exclusions
N = 1,567
- Text safety only: 412
- Classical RL: 358
- Outside SCI: 489
- Non-English: 38
- Near-duplicates: 270]
    end

    subgraph Eligibility
        F[Full-text review for eligibility
N = 280]
        G[Full-text exclusions
N = 185
- No SCI relevance: 72
- FM without LLM: 58
- Classical RL: 31
- Scope mismatch: 24]
        H[Grey-literature exclusions
N = 16
- Superseded by a later version: 9
- No stated methodology: 4
- No SCI or agentic-AI relevance: 3]
    end

    subgraph Included
        I[Primary studies for qualitative synthesis
N = 95]
        K[Included grey-literature instruments
N = 12]
        J[Structured comparison, Table 9
N = 35
= 31 primary studies + 4 grey-literature instruments]
    end

    A --> C
    C --> D
    D -->|Excluded| E
    D -->|Retained| F
    F -->|Excluded| G
    F -->|Included| I
    I -->|31 primary studies| J

    B -->|Excluded| H
    B -->|Included| K
    K -->|4 instruments| J
```

## Flow notes

* Deduplication matches strictly by DOI and exact title. Grey literature bypasses
  automated deduplication because each instrument is unique by construction.
* Manual screening resolves preprint-to-peer-reviewed version pairs, identifying 270
  near-duplicates that the automated pass missed.
* The 95 primary studies are used in the qualitative loop synthesis and the failure
  taxonomy.
* **The structured comparison of Table 9 contains 35 works, and they are not all
  primary studies.** It draws 31 primary studies from the 95 and 4 grey-literature
  instruments from the 12. A regulation is not a primary study and the table does not
  treat it as one. An earlier version of this diagram drew all 35 from the 95, which
  contradicted both the manuscript and this repository's own coding sheet: the
  `Structured Comparison (Table 9)` column of
  [`data/qualitative_synthesis_coding_sheets.csv`](../data/qualitative_synthesis_coding_sheets.csv)
  carries exactly 31 `Yes` values.
* The grey-literature exclusion breakdown is 9 superseded by a later version of the
  same instrument, 4 lacking any stated methodology, and 3 without SCI or agentic-AI
  relevance. An earlier version of this diagram reported a different four-way split
  that did not match the manuscript.

## Known discrepancy, pending author confirmation

One row of the coding sheet, `syed2024vitdroid`, is coded as a primary study here but
is not cited in the manuscript narrative and does not appear in the manuscript
bibliography. The other 94 coded rows all do. This is the single point at which the
coded dataset and the manuscript's reference list do not correspond, and it is
recorded here rather than silently reconciled in either direction, because resolving
it requires the screening records rather than a judgement about the paper.
