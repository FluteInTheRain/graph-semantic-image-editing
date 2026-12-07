# Graph-Enhanced Multimodal Retrieval with Faithful Explanations

Text-to-image retrieval that uses a graph neural network to **re-rank** the results of a frozen CLIP model, and **explains every ranking** with the graph edges that actually produced it.

Evaluated on Visual Genome (108K images) and Flickr30k, with a self-built, human-reviewed Vietnamese multimodal knowledge graph for a transfer test. Course project for *Machine Learning on Graph Data*.

`Python 3.11` · `PyTorch` · `PyTorch Geometric` · `OpenCLIP` · `FAISS` · `Gradio` · `uv`

> **Tóm tắt (VI):** Hệ thống tìm ảnh bằng câu chữ. CLIP đóng băng lấy 100 ứng viên, GraphSAGE trên đồ thị ảnh–khái niệm xếp hạng lại, và mỗi kết quả đi kèm lời giải thích lấy từ chính cơ chế xếp hạng (không bịa sau). Mọi số liệu dưới đây lấy từ `results/tables/`, chạy 3 seed trên một file split cố định.

![Gradio demo: query results](results/figures/query_result.png)

## Why a graph

CLIP matches text and images by vector similarity. It has two blind spots:

- **Indirect queries.** For "a child playing football", an image may show only a ball and a field. Vector similarity is weak, but a graph path `child → plays → football → ball ← image` connects them.
- **No reason for a result.** A cosine score cannot say *why* an image was returned. A path in a graph can.

## How it works

```mermaid
flowchart LR
    Q["Text query"] --> ENC["CLIP text encoder (frozen)"]
    ENC --> KNN["FAISS top-100 by cosine"]
    IMGF[("Pre-extracted CLIP image features")] --> KNN
    G[("Graph: images and concepts")] --> SAGE["GraphSAGE embeddings"]
    KNN --> FUSE["score = α · cosine + (1 − α) · graph score"]
    SAGE --> FUSE
    FUSE --> RR["Re-ranked results"]
    FUSE --> EXP["Explanation: edges that drove the score"]
```

1. **Retrieve.** Frozen OpenCLIP (ViT-B/32) encodes the query. FAISS returns the 100 nearest images. Image features are extracted once and cached.
2. **Graph.** Nodes are images and Visual Genome concepts (synsets). `contains` edges link an image to its concepts.
3. **Re-rank.** A one-layer GraphSAGE produces a graph score per candidate. The final score blends it with the CLIP cosine. `α` and all hyperparameters are chosen on the validation split only.
4. **Explain.** Attribution (Integrated Gradients, Occlusion) runs on the same model that produced the ranking, so each explanation is a real input to the score.

## Results

Test split: 5,000 images, 25,000 text queries, 3 seeds (mean ± std). Split file is pinned by SHA-256 in `results/tables/main.csv`.

| Model | R@1 | R@5 | R@10 | MRR@100 |
|---|---|---|---|---|
| CLIP (frozen) | 0.0584 | 0.1422 | 0.2018 | 0.1076 |
| **CLIP + GraphSAGE** | **0.0705 ± 0.0014** | **0.1765 ± 0.0037** | **0.2492 ± 0.0015** | **0.1284 ± 0.0006** |
| Same re-ranker, no graph (control) | 0.0689 ± 0.0006 | 0.1741 ± 0.0056 | 0.2457 ± 0.0043 | 0.1266 ± 0.0006 |
| Same graph, edges shuffled (control) | 0.0686 ± 0.0002 | 0.1759 ± 0.0004 | 0.2489 ± 0.0004 | 0.1272 ± 0.0003 |

Source: `results/tables/main.csv`. The graph row is `clip_graph_vg_lr1e4`.

**What the numbers say, without spin:**

- Re-ranking lifts R@10 from 0.2018 to 0.2492 (+23%) and MRR from 0.1076 to 0.1284 (+19%).
- The two controls reach nearly the same scores. On Visual Genome, the gain comes mostly from the learned re-ranking head, **not demonstrably from the edge structure**. The ablations exist to catch exactly this, and the result is reported as found.
- Absolute recall is a lower bound: each image is represented by only 5 sampled region descriptions.
- CLIP has std = 0 because it is frozen and FAISS Flat is deterministic. The three seeds are not independent measurements.

### Other datasets and methods

Same pipeline and protocol, 3 seeds. Sources: `results/tables/level1_flickr30k_test.csv`, `mmkg_transfer.csv`, `g_retriever_test.csv`.

| Setting | Model | R@10 | MRR@100 |
|---|---|---|---|
| Flickr30k test | CLIP (frozen) | 0.8250 | 0.6045 |
| | CLIP + GraphSAGE | 0.8553 | 0.6432 |
| | Same re-ranker, no graph | 0.8556 | 0.6447 |
| Vietnamese MMKG, models trained on Visual Genome and applied unchanged (318 queries) | CLIP (frozen) | 0.4686 | 0.2766 |
| | CLIP + GraphSAGE | 0.4696 | 0.2836 |
| | Same re-ranker, no graph | 0.4623 | 0.2861 |
| Visual Genome test, G-Retriever-style subgraph selection (PCST, reproduced) | PCST + GraphSAGE | 0.2474 | 0.1278 |
| | Same re-ranker, no graph | 0.2485 | 0.1277 |

The pattern repeats: the re-ranker beats frozen CLIP on Flickr30k, and the no-graph control matches the graph model everywhere, including on the MMKG and with the reproduced PCST method. The honest conclusion is that this work built a faithful, testable graph pipeline and showed where it does **not** yet help, rather than a graph advantage.

### Explanation quality

Integrated Gradients, top-10 edges, 20 test queries × 3 seeds (60 records), compared with randomly chosen edges. Source: `results/tables/xai_level3.csv`.

| Metric | Explained edges | Random edges |
|---|---|---|
| Fidelity+ (score drop when edges are removed) | 0.0225 | 0.0006 |
| Rank drop (positions lost when edges are removed) | 2.57 | 0.26 |
| Sparsity (share of the subgraph used) | 0.375 | n/a |

Removing the explained edges hurts the ranking about 37× more in score and 10× more in rank than removing random edges (one-sided Wilcoxon p = 9.5e-7 and 4.9e-4). This is the faithfulness check: an explanation that does not change the prediction when removed would be a post-hoc story.

The same check on the Vietnamese MMKG (954 records, `results/tables/xai_mmkg.csv`): rank drop 0.82 for explained edges versus 0.10 for random edges, and Fidelity+ 0.0094 versus 0.0001.

![Explanation path for one result](results/figures/query_path.png)

## Vietnamese heritage MMKG

A small multimodal knowledge graph built from scratch for Vietnamese cultural heritage (Wikidata + Wikimedia Commons), human-reviewed and documented in a data card.

| | Count |
|---|---|
| Entities | 119 (80 items + 39 concepts) |
| Triples | 303 |
| Images | 380 |
| Candidates screened | 848 entities, 3,581 triples, 5,093 images |

Images are filtered by licence and author attribution, deduplicated by SHA-1, and capped per entity. Every dropped row is counted in `mmkg/build_report.json`. Details: `data_cards/mmkg_vi.md`. It is used as a transfer test set (table above), not for training. One caveat is recorded in `results/tables/mmkg_transfer_query_spread.csv`: for Vietnamese queries, most top-1 results collapse onto a few images, so those scores should be read with care.

## Engineering practices

- **No test leakage.** A fixed split file, hyperparameters chosen on validation, statistical edges built from train only, test run once.
- **Reproducible.** Seeds, configs (`configs/*.yaml`), and run records in `results/records/` are committed; `results/tables/` is generated by `scripts/summarize_runs.py`, never edited by hand.
- **Decisions on record.** 38 Architecture Decision Records in `docs/decisions/` explain each data, model, and evaluation choice.
- **Tooling.** `uv` environments with light/heavy dependency groups, `ruff`, `pytest`, `pre-commit`.

## Quick start

Needs about 8 GB RAM and 10 GB disk, no GPU. Commands for every experiment level are in [`REPRODUCE.md`](REPRODUCE.md).

```bash
uv sync --group ml --group graph --group demo
# download Visual Genome metadata and the cached CLIP features first
uv run python scripts/build_graph.py --config configs/graph_vg_clip_topk.yaml
uv run python scripts/train_graph_rerank.py --config configs/clip_graph_vg_lr1e4.yaml --seeds 0
uv run python app/gradio_app.py --config configs/clip_graph_vg_lr1e4.yaml --seed 0 \
    --vg-data-dir data/visual_genome
```

Open <http://127.0.0.1:7860> and try `man riding a horse`. Full setup, data downloads and troubleshooting: [`app/README.md`](app/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/mmxai/` | Library: data, features, index, graph, models, rerank, explain, eval |
| `scripts/` | Command-line entry points for each pipeline step |
| `configs/` | YAML experiment configs |
| `app/` | Gradio demo: query, top-k results, explanation path |
| `mmkg/`, `data_cards/` | Vietnamese MMKG and data cards |
| `results/` | Summary tables, figures, per-run records |
| `reports/` | Technical report, slides, 5 success and 5 failure case studies |
| `docs/decisions/` | Architecture Decision Records |
| `REPRODUCE.md` | What to install and run for each level, and the demo |
| `docs/guides/` | Step-by-step guides; `de-bai-va-huong-dan.md` is the Vietnamese assignment walkthrough |

## Status

| Done | In progress / not done |
|---|---|
| Visual Genome baseline, GraphSAGE re-ranking, ablations | Showing a gain that comes from graph structure (controls match so far) |
| Second public dataset (Flickr30k) | Level-4 extension: a new algorithm, video, or a user study |
| Reproduced a 2024 method (G-Retriever PCST, ADR-0051) | Live demo and backup video for the oral defence |
| Quantitative explanation evaluation, on VG and the MMKG | |
| Vietnamese MMKG built, reviewed, used for transfer | |

## My contribution

Team project (course limit: 5 members). Mine, as recorded in the commit history and the report: repository scaffold (`uv`, `mmxai` package, ADRs), fixed Visual Genome split, CLIP baseline (FAISS, Recall@K, MRR), CLIP + Graph with the shuffled-graph ablation, Occlusion explanations, extended evaluation (nDCG, image-to-text, query groups), and the Vietnamese MMKG pipeline (Wikidata/Commons collection, build, image download, review).

## Data and licences

- **Visual Genome** v1.2, CC BY 4.0. See `data_cards/visual_genome.md`.
- **Vietnamese MMKG**: Wikidata (CC0) and Wikimedia Commons images, each under its own licence, recorded per image in `mmkg/images.csv`. See `data_cards/mmkg_vi.md`.
- AI tools were used during development; usage is logged in `docs/ai-usage-log.md`.

## References

CLIP (Radford et al., ICML 2021) · OpenCLIP · GraphSAGE (Hamilton et al., NeurIPS 2017) · Visual Genome (Krishna et al., IJCV 2017) · Integrated Gradients (Sundararajan et al., ICML 2017) · G-Retriever (He et al., NeurIPS 2024)
