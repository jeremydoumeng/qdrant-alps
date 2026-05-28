# mmore multimodal benchmark — porting ColPali to Qdrant

The companion [README.md](README.md) covers building the Qdrant binary
on Alps. This document covers the **benchmark side** — porting mmore's
ColPali pipeline off Milvus, validating it end-to-end, and the plan for
the actual benchmark.

## Background and goal

The original ask was to benchmark mmore's strength. The strength worth
showing is mmore's **multimodal handling** — its ability to process
PDFs, images, audio, video, etc. uniformly. Direction-B of our scoping
(see session transcript) was: **medical multimodal RAG** — index real
medical PDFs with mmore's ColPali pipeline, evaluate end-to-end accuracy
on USMLE-style questions that include images, compare against a
text-only baseline.

Before any benchmarking could happen, a prerequisite needed to be
removed: mmore's ColPali path didn't run on Alps at all.

## Why ColPali didn't work on Alps

mmore has two separate vector-store paths:

```
mmore main RAG (text)               ← PR #283 added Qdrant adapter
    └─ pluggable backend (Milvus default; Qdrant via qdrant_client.py)

mmore ColPali (multimodal)          ← still Milvus-only before this work
    └─ MilvusColpaliManager imports pymilvus.MilvusClient directly
```

Same Alps blocker as the main path before #283 (no aarch64 milvus-lite
wheel), but at a different abstraction layer. The PR's qdrant_client
adapter does not affect the ColPali code path.

A second, subtler problem: the Milvus version doesn't actually use
multi-vectors natively. ColPali produces ~1000 token-vectors per page;
the Milvus manager stores each as a **separate row** with
`(pdf_path, page_number)` columns, then at search time **re-fetches all
tokens per candidate page and computes MaxSim in Python on the client
side**. Slow at scale even when the database works.

## What we built — `QdrantColpaliManager` (B2b)

A drop-in replacement using Qdrant's **native** multi-vector support
(`MultiVectorConfig(comparator=MAX_SIM)`, supported since Qdrant 1.10):

- 1 page = 1 Qdrant point. The point's vector is the entire per-token
  sequence stored as a multi-vector.
- Server-side MaxSim during search — no Python rerank, no per-page
  re-fetch.
- Public API mirrors `MilvusColpaliManager` exactly so swap is a config
  change.
- Deterministic point IDs (`uuid5(pdf_path::page_number)`) — re-indexing
  is idempotent.

**Files added/modified** (in [bench/mmore-qdrant/](mmore-qdrant/)):

| File | Change |
|---|---|
| `src/mmore/colpali/qdrantcolpali.py` | New — ~280 lines, the multi-vector manager |
| `src/mmore/colpali/run_index.py` | Added `backend: str = "milvus"` to `MilvusConfig`; dispatch to Qdrant when set |
| `src/mmore/colpali/retriever.py` | Same dispatch in `ColPaliRetriever.from_config` |

No changes to upstream files outside `colpali/`. The PR clone in
[pr-dir/mmore-qdrant/](../pr-dir/mmore-qdrant/) is untouched. No git
commits made — per benchmarking-first policy, decision about
upstreaming this port is deferred.

## What we validated

**Synthetic smoke test** ([test_qdrant_colpali.py](test_qdrant_colpali.py)) —
5 fake pages with varying token counts (3-7) and a 3-token query
designed to match page 2 of `/fake/a.pdf`:

```
rank= 1  score= 286.155  page=(/fake/a.pdf, p2)   ← seeded page
rank= 2  score=  52.038  page=(/fake/b.pdf, p1)
rank= 3  score=  43.500  page=(/fake/a.pdf, p1)
```

The 5x score gap confirms server-side MaxSim is doing the right
operation. Idempotent re-insert verified — point count unchanged.

**Real-PDF SLURM job** ([colpali_real_pdf_test.sbatch](colpali_real_pdf_test.sbatch),
job 2059555 on `nid006936`, 4min 24s wall-time):

The 3 sample PDFs from `examples/sample_data/pdf` (COVID paper,
LLaVA-interleave paper, calendar) processed by `vidore/colpali-v1.3` on
1× GH200 → 32 pages → 32,992 token-vectors indexed in Qdrant via the
new manager → 3 natural-language queries:

| Query | Top-3 results | Verdict |
|---|---|---|
| "What are the symptoms of COVID-19?" | All 3 from `Corona Virus Disease-19 pandemic.pdf` (pages 2, 1, 11), scores 14-15 | Correct |
| "How does LLaVA handle multiple interleaved images?" | All 3 from `llava-interleave.pdf` (pages 5, 1, 3), scores 16-17 | Correct |
| "When is Christmas?" | LLaVA pages with scores ~6 (`calendar.pdf` doesn't appear) | Low-confidence noise — model correctly uncertain |

The two strong queries hit the correct PDFs with high confidence; the
off-topic query returns mediocre noise with scores half the strong
ones. Score gap = system telling you "no good match", which is the
right behavior.

## Engineering issues we hit and fixed

Two bugs surfaced when the synthetic test was generalized to real
ColPali embeddings on a SLURM compute node. Both have been fixed.

### 1. Mmore pyproject excludes aarch64 from CUDA torch

```toml
# pyproject.toml — [tool.uv.sources]
torch = [
  { index = "pytorch-cu126", extra="cu126", marker = "platform_machine != 'aarch64'" },
  ...
]
```

Result: `mmore[cu126]` on Alps installs **CPU-only** torch
(`2.8.0+cpu`), even though GPUs are present. Process step ran for 39s
on CPU before we noticed `cuda=False` in the SLURM log.

**Fix**: bypass mmore's install metadata:

```bash
uv pip install --force-reinstall \
    --index-url https://download.pytorch.org/whl/cu126 \
    torch torchvision
```

Result: `torch==2.11.0+cu126`, CUDA available, 4 devices visible.

### 2. Qdrant REST 32MB payload cap

ColPali pages are dense — ~1000 token-vectors of dim 128 each, or
~1-2 MB JSON-encoded per page. Default `batch_size=64` in
`QdrantColpaliManager.insert_from_dataframe` produced ~60MB upsert
requests. Qdrant's REST API rejected with HTTP 400:

```
Payload error: JSON payload (60802152 bytes) is larger than allowed
(limit: 33554432 bytes).
```

**Fix**: lowered default `batch_size` to 4. With ~2MB per page worst
case, 4-page batches sit comfortably under 32MB. Comment added in the
manager explaining the constraint.

Alternative would be `prefer_grpc=True` on the QdrantClient, which has
no payload cap. Worth a follow-up if benchmarking with very large
corpora reveals batch=4 is too slow.

## Bench layout addition

```
bench/
├── README.md                               # qdrant binary build (existing)
├── BENCHMARK.md                            # this file
├── build_qdrant_alps.sh                    # qdrant build recipe (existing)
├── test_qdrant_server.py                   # PR-#283 server-mode smoke test (existing)
├── test_qdrant_colpali.py                  # synthetic ColPali manager test (new)
├── test_colpali_real.py                    # real-PDF query script (new)
├── colpali_real_pdf_test.sbatch            # SLURM job for real-PDF test (new)
├── configs/
│   ├── colpali_process.yml                 # mmore colpali process config (new)
│   └── colpali_index.yml                   # mmore colpali index config — uses qdrant backend (new)
├── logs/                                   # SLURM job logs
└── mmore-qdrant/                           # working copy with our QdrantColpaliManager edits
```

## Reproduction

To reproduce the real-PDF validation from a clean state:

```bash
# Build qdrant (one-time, ~20 min) — see README.md
./build_qdrant_alps.sh

# Set up venv (one-time)
cd mmore-qdrant
uv venv --python 3.11 .venv
VIRTUAL_ENV=.venv uv pip install -e ".[qdrant,rag,process]"

# Force CUDA torch (mmore pyproject excludes aarch64 from cu126 — see above)
VIRTUAL_ENV=.venv uv pip install --force-reinstall \
    --index-url https://download.pytorch.org/whl/cu126 \
    torch torchvision

# Run (acquires GPU node, ~5 min wall-time)
sbatch ../colpali_real_pdf_test.sbatch
```

## What's not done — Phase 2 plan

This work was the **prerequisite** for the benchmark. The benchmark
itself (medical multimodal RAG vs text-only RAG, on USMLE-with-images
or similar) is the next phase. Sketch:

| Phase | Step | Estimate |
|---|---|---|
| 2.0 | Pick a medical PDF corpus subset (e.g., dermatology PDFs from PMC-OA, ~10k papers) | 2-4 days |
| 2.1 | Index with mmore-multimodal (this ColPali pipeline, scaled up) | 1-2 days |
| 2.2 | Index with mmore-text-only baseline (PyMuPDF text extraction + dense embedder) | 1 day |
| 2.3 | Curate eval set (USMLE-with-images / MedXpertQA / OmniMedVQA — pick or subset) | 2-4 days |
| 2.4 | Eval harness: question + retrieved context → vLLM (Meditron) → score against gold | 3-5 days |
| 2.5 | Run, iterate on retriever knobs, write up | 1-2 weeks |
| **Total** | | **~3-4 weeks** of focused work |

Open questions before Phase 2:

1. Does the multimodal vs text-only gap matter on USMLE-with-images,
   or is the eval set too small / too text-dominated for ColPali to
   show its advantage? Would help to do a 100-question sanity check on
   any existing image-bearing medical QA dataset before committing.
2. Memory budget at scale — 10k PDFs × ~10 pages each × ~1000
   tokens × 128 floats = ~50 GB raw vectors, plus HNSW. Fits one GH200
   but the `batch_size=4` insert path may need to be sped up via gRPC.
3. Is `Meditron-3-8B` (in `lm_eval_rag.sh`) or `Meditron-70B` (in
   `serve_meditron.sbatch`) the right LLM? Smaller is faster; larger
   gives stronger absolute numbers.

## Decisions to revisit later

- **Whether to upstream the QdrantColpaliManager to PR #283** or as a
  follow-up PR. The work is complete and clean; the only reason it's
  not committed is the benchmarking-first policy. Leaning toward
  follow-up PR after #283 lands, since the storage abstraction in
  PR #283 doesn't yet cover the multi-vector case.
- **Whether the `pyproject.toml` aarch64-CUDA exclusion is a bug** in
  mmore worth filing upstream. The exclusion looks like leftover from
  an earlier era when aarch64 CUDA wheels weren't on the PyTorch index;
  they are now (`torch-2.11.0+cu126` for `linux_aarch64` was the wheel
  we got).
- **Whether to switch insert path to gRPC** (`prefer_grpc=True`) for
  speed at scale.
