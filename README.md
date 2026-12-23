# Metadata-Aware Historical Image–Text Retrieval with Parameter-Efficient CLIP Adaptation

**Author:** Adalet Zeynep Esirgen | **Course:** YZM5110 Practical Project | December 2026

A small-scale multimodal archive search system for historians, researchers and archivists who want to find photographs with free-form French descriptions without knowing the exact catalogue wording.

## Research question and contribution

Can a fixed CLIP image–text encoder be adapted to a niche historical photo collection using only low-rank updates to its two projection matrices, and does removing repeated catalogue metadata help or hurt? The contribution is a controlled, collection-specific experiment: original and title-only supervision, identical record groups and relevance rules, parameter-efficient adaptation, and a separate human-authored natural-language query evaluation. This is **not** a new foundation model, a claim of state-of-the-art retrieval, or a visually verified caption rewriting method.

At training time, image pixels and paired French catalogue text provide supervision; at retrieval time, an image gallery and a user text query are sufficient. TF-IDF instead searches catalogue text attached to image IDs. The frozen image–query CLIP is independent of the catalogue fields at inference and is evaluated once for free queries.

## Dataset and access conditions

The local dataset is a 163-image EyCon subset. Its original catalogue records contain French historical topics, physical descriptions and titles. The project did not add synthetic negatives or translations. Repeated physical/topic metadata is removed using a collection-specific delimiter, preserving 162 extracted titles and one raw-caption fallback.

| Split | Records | Corrected groups | Free-form queries |
|---|---:|---:|---:|
| Train | 119 | 34 | — |
| Validation | 20 | 7 | 14 |
| Test | 24 | 8 | 12 |

The historical images used in this project were obtained
from the publicly available EyCon dataset.

- EyCon source project:
  https://eycon.huma-num.fr/s/en/page/accueil
- Dataset paper: Giardinetti et al. (2024),
  [The EyCon Dataset: A Visual Corpus of Early Conflict Photography](https://doi.org/10.5334/johd.213).
- Dataset version: v3 (June 2024)
- Source file: `Eycon_dataset1.zip`
- Dataset DOI: https://doi.org/10.5281/zenodo.11449122
- Dataset URL: https://zenodo.org/records/11449122?preview_file=Eycon_dataset1.zip
- License: CC BY 4.0 (item-specific conditions may apply).
- `data/split_assignments.csv` contains the exact archive
  image IDs, partition/group assignments, and hashes of
  decoded RGB image pixels.
- `data/queries.csv` contains the 26 student-authored
  queries and annotated relevant image IDs.

**Access limitation:** the source URLs and rights fields for these 163 locally collected records were not populated in the local manifest. The precise item-level retrieval/accession mapping and original file versions have not been externally verified. Check archival reuse conditions and verify file identity with the hashes before use. The repository deliberately excludes archive images, original or extracted catalogue texts, private paths, and illustrative image montages. Do not treat the archive's online availability or the data paper's licence as proof of reuse permission for each scan. Sensitive colonial imagery, historical terminology and incomplete provenance warrant care. The labelled queries are an internal pilot, not expert-validated annotations.

## Files

- `notebooks/03_final_evaluation.ipynb`: definitive original vs title-only experiment, paired retrieval, blur, LoRA, TF-IDF, independent queries and optional local visual demonstration.
- `notebooks/01_exploratory_pilot.ipynb`, `02_group_correction_and_lora.ipynb`: development code, for transparency only. Their split/relevance rules differ; do not use their numbers as final baselines.
- `data/`: public record IDs, split, hash, query annotations, instructions for private data.
- `results/`: saved numeric results from the student's final Colab run, including per-record paired ranks, histories, resource measurements, and configuration. Demo observations are transcribed from the two student-produced visual examples, not a new run.
- `figures/`: aggregate report charts.
- `scripts/`: integrity checks, table/figure reproduction, standalone synthetic example and private-manifest recovery.

## Quick start (no private dataset needed)

Use Python 3.10+ with a compatible PyTorch installation. Install the dependencies and regenerate the quantitative evidence:

```bash
python -m pip install -r requirements.txt
python scripts/verify_results.py
python scripts/report_tables.py --results results --output local_runs/tables
python scripts/generate_figures.py results --output local_runs/figures
```

The following small runnable example performs real CLIP retrieval on three generated images in memory. It is an **illustration**, not a historical benchmark. First execution requires downloading the OpenAI checkpoint; a CPU is supported.

```bash
python scripts/synthetic_demo.py --query "a red circle on a white background"
```

## Full evaluation in Google Colab

1. Open `notebooks/03_final_evaluation.ipynb` in Colab (File → Open notebook → GitHub or Upload). Select a GPU runtime if available.
2. Obtain the rights-reviewed matching photographs and the private `corrected_frozen_manifest.csv` from the original project. Place the manifest in `MyDrive/YZM5110_Practical_Project/data/original/`. Copy the repository's exact `data/queries.csv` into `MyDrive/YZM5110_Practical_Project/data/metadata_cleaning/queries.csv`.
3. Original image paths are relative to MyDrive in the private manifest. If the files have moved, set `IMAGE_ROOT` to a flat directory containing the exact filenames. The notebook checks each decoded pixel hash and the manifest SHA-256. See [data instructions](data/README.md). Do not silently regenerate a split.
4. Run all cells in order, with `RUN_FINAL_TEST=True` (fixed reproduction, not tuning). The first cell installs OpenCLIP 2.32.0; the second mounts Drive. No query-creation cells are rerun. The final query-file SHA is checked before evaluation.
5. Outputs go to a unique run directory under `MyDrive/YZM5110_Practical_Project/results/stage3_metadata_cleaning/`. Projection adapters are saved under `models/metadata_cleaning/`. The last cell uses the existing original-caption adapter to visualize rank-1 and worst-ranked independent queries without additional training. Do not upload archive images unless cleared.

A reviewer without the original private manifest and exact photos can reproduce result verification, tables, aggregate figures and the synthetic example, but cannot independently reproduce the complete historical evaluation from the public files alone. For a reviewer with authorised access, use the frozen manifest, exact queries and pixel hashes. The manifest checksum was independently reconstructed from the original private result export; instructions for doing so are in `data/README.md`.

## Experimental controls

- ViT-B-32-quickgelu, OpenCLIP pretrained tag `openai`; normalized embeddings and cosine ranking.
- Frozen towers; rank 4 and alpha 8, trainable low-rank matrices in image and text projections only. AdamW, learning rate 0.001, weight decay 0.01, seed 42, five epochs, GPU batch parameter 16; CPU fallback 4.
- Same title-derived multi-positive relevance and corrected-group masking for both LoRA variants. Best checkpoint determined only by validation mean MRR (epoch 5 original, epoch 2 title-only). Same-page / earlier leakage-group / decoded pixel / exact caption controls are used, but full event-level or near-duplicate isolation is not guaranteed.
- Paired retrieval: two directions (I2T/T2I); shared normalized catalogue title is proxy relevance, strict record-ID is a sensitivity check. Gaussian blur radius 3 tests degraded pixels on the paired task. Independent retrieval: same free-form French queries for all models, manually annotated relevant images; one TF-IDF unigram/bigram index per text variant on the gallery only.
- R@k is the fraction of queries for which an annotated relevant item occurs at rank ≤ k; MRR is the mean reciprocal of the first relevant rank. Neither measures completeness of all relevant results.

## Main results

**Independent French queries, final test: 12 queries / 24 candidate images.**

| Method | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| TF-IDF original | .0833 | .2500 | .4167 | .1785 |
| TF-IDF title-only | .0833 | .3333 | .4167 | .1822 |
| Frozen CLIP | .5000 | .7500 | 1.0000 | .6300 |
| Projection LoRA original | .5833 | .7500 | .9167 | .6714 |
| Projection LoRA title-only | .4167 | .8333 | 1.0000 | .5611 |

![Independent query MRR](figures/01_independent_mrr.png)

Both CLIP variants and frozen CLIP outperform the text-only baselines in observed test MRR. Original-caption LoRA is best on this test MRR, but frozen CLIP is best on independent validation MRR. Paired clean shared-title mean MRR is 0.2722 frozen original and 0.2788 LoRA original; strict-record clean mean MRR is nearly equal (0.2414 vs 0.2419). Title-only extraction does not uniformly improve retrieval. Blur changes are mixed and limited to the paired task. These observations do not demonstrate statistical significance or generalisation to other collections.

The original-caption adapter has 9,216 trainable parameters out of 151,286,529 total (0.00609%). On the recorded CUDA run, its training/validation loop took 5.56 s, title-only 5.66 s; both reported peak allocated GPU memory 644.23 MiB. This excludes model loading, whole-notebook runtime and end-to-end request latency. Encode timings in `paired_comparison.csv` are not equivalent to deployment latency.

A representative illustrative success query retrieves an annotated relevant image at rank 1; a broad failure query first retrieves one at rank 14. Because some returned images may also be visually relevant despite missing annotation, these are examples of rank under the fixed labels, not proof that every unlabelled result is wrong.

## Reproducibility limitations

The recorded final config is saved verbatim in `results/config.json`: PyTorch 2.14.1+cu130, OpenCLIP 2.32.0, CUDA, seed 42. Other exact dependency versions, external checkpoint checksum, and full environment lock were not recorded; `requirements.txt` is an installation list, not an exact lockfile. CUDA kernels, runtime or dependency versions may change results. CPU fallback alters batch size. Only one seed was used; repeating across seeds was not feasible within the project. The archive was studied during earlier development and this is an internal held-out group split, not a pristine external test corpus. Saved metrics are authentic Colab outputs; the release was checked for syntax and numeric consistency, not re-trained in this packaging environment. No external performance or licensing claim is implied.

## References

- Radford et al. (2021), [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html).
- Hu et al. (2022), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Giardinetti et al. (2024), [The EyCon Dataset: A Visual Corpus of Early Conflict Photography](https://doi.org/10.5334/johd.213).
- OpenCLIP implementation: https://github.com/mlfoundations/open_clip

**AI assistance:** ChatGPT was used to assist notebook development, debugging, result interpretation, figures and documentation. Experiments and query labelling were executed in the student's Colab workflow. The author is responsible for checking the implementation and report.

**Code/data licensing:** no repository-wide licence is asserted at this stage. Third-party models and data are subject to their respective terms.
