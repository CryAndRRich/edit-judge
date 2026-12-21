# EditJudge

**Learning to judge photo edits from the crowd.** EditJudge turns community photo-editing requests and their edits
into a dataset of ranked edits, learns a scorer that predicts which of two edits people prefer, ranks 23 open
editing models with it, and serves the best ones in a web assistant (Introduction to Data Science, IT4142E).

The final report and the slides are in `assets/`. The web app, its GPU server and the ranking app are documented in
`apps/STUDIO.md`.

| Step | What | Code |
|---|---|---|
| 1. Crawl | requests and edits from 9 sources (33 sites checked) | `src/crawl` |
| 2. Normalize | build the samples, JPEG at most 1,024 px, no metadata | `src/process` |
| 3. Filter images | NSFW and watermark detectors chosen on public benchmarks | `src/filters` |
| 4. Rank edits | 9 annotators, 3 per sample, merged into soft pairwise labels | `src/rank`, `apps/ranking` |
| 5. Analyze requests | simplified instruction and categories with Qwen2.5-VL-7B | `src/instructions` |
| 6. Train scorer | frozen encoders and a small head, against reward-model baselines | `src/scorer` |
| 7. Rank editors | every editing model on 7 edit types, scored by the scorer | `src/editors` |
| 8. Assistant | EditJudge Studio, the live web app | `apps/web` |

## Layout

```
edit-judge/
├── src/                      # Python package, run as `python -m src.<stage>`
│   ├── paths.py              # every data location (EJ_DATA_DIR, EJ_WORK_DIR, EJ_OUTPUT_DIR override them)
│   ├── common/               # JSONL, dataset images and texts, device guard, per-model venvs, multi-GPU runs
│   ├── crawl/                # crawler framework, one module per source in sites/
│   ├── process/              # dataset build, image normalization, Kaggle packing
│   ├── rank/                 # ranking chunks, merging, final rankings, export of data/, review/ (second round)
│   ├── filters/              # nsfw/ and watermark/ detectors, benchmark sets, voting, evaluation
│   ├── instructions/         # request analysis: label sets, prompts/, VLM clients/
│   ├── scorer/               # pairs and splits, encoders, heads, training, evaluation, rewards/ (baselines)
│   └── editors/              # samples, VLM plans, grounding masks, models/ (one wrapper per model), scores
├── apps/
│   ├── ranking/              # Gradio app the annotators ran on their own computers
│   ├── web/                  # EditJudge Studio (FastAPI)
│   └── STUDIO.md             # how to run both apps and the GPU server
├── assets/
│   ├── report/               # the two progress reports and the final report (PDF)
│   └── slide/                # the final presentation (PDF)
├── configs/                  # filters.toml, scorer.toml
├── notebooks/                # Kaggle notebooks, named by stage
├── requirements/             # dependencies, one file per use
├── weights/                  # mlp-siglip.pt, the scorer head the web app uses (4.4 MB)
├── .env.example              # settings and secrets, copied to .env
├── LICENSE
└── README.md
```

## Data

`data/pairs.jsonl` has one line per pair of edits of a ranked request:

```json
{"a": "000123368347/01", "b": "000123368347/02", "p": 0.6915,
 "request": "Would someone be kind enough to fix our screw up of not cleaning the table up first?",
 "instruction": "Clean the table in this image.", "categories": ["Enhance Background"]}
```

| Field | Meaning |
|---|---|
| `a`, `b` | image ids `<sample id>/<key>` of two edits of the same request (the original is `<sample id>/original`) |
| `p` | probability that `a` is better, at least 0.5, so `a` is the preferred edit |
| `request` | the request as written |
| `instruction`, `categories` | the simplified instruction and the "operation subject" categories of step 5 |

| Dataset | Count |
|---|---|
| Built samples (RealEdit 16,422, GIER 1,264, forums 69) | 17,755 |
| Ranked samples (v1 6,996, v2 9,114) | 16,110 |
| Final samples, after the image filters | 13,899 |
| Final images (originals and 34,327 edits) | 48,226 |
| Labelled pairs (train 20,588, dev 4,477, test 4,519) | 29,584 |

`data/` and `work/` are not in git. The inputs and outputs of the data stage are kept on Hugging Face:

| Data | Where |
|---|---|
| Raw crawl data | [IntroDS/CrawlData](https://huggingface.co/datasets/IntroDS/CrawlData) |
| Team ranking results (`work/ranking/`) | [IntroDS/RankingResults](https://huggingface.co/datasets/IntroDS/RankingResults) |

## Setup

Python 3.10 or newer, run every command from the repo root.

```bash
python3 -m venv .venv                                # local environment
.venv/bin/pip install -r requirements/base.txt       # crawl, dataset and ranking packages
cp .env.example .env                                 # fill in the keys you need, never commit .env
```

| Requirements file | Use |
|---|---|
| `base.txt` | crawl, dataset, ranking (a laptop) |
| `ml.txt` | model libraries of the later stages (base.txt +) |
| `filters.txt` | detector packages, installed one model at a time on Kaggle |
| `scorer.txt` | reward-model baselines, one environment per model |
| `editors.txt` | editing-model packages (ml.txt +) |
| `web.txt` | the web app with simulated models |
| `ranking.txt` | the ranking app (shipped in its zip as `requirements.txt`) |
| `server.txt` | the GPU server of the live demo: the web app and every live model |

Model runs belong on Kaggle or a GPU server: without a GPU, model runners refuse more than 20 items (`--allow-cpu`
overrides it).

## Crawl

One framework for every source: polite HTTP (pacing, robots.txt, refusal handling), a resumable SQLite store, an
image downloader and a JSONL export. A source module only discovers request threads and parses them.

```bash
.venv/bin/python -m src.crawl probe                                  # check access to every source
.venv/bin/python -m src.crawl status                                 # progress of every source
.venv/bin/python -m src.crawl dprevived discover                     # find request threads
.venv/bin/python -m src.crawl dprevived threads                      # fetch and parse them
.venv/bin/python -m src.crawl dprevived images --min-edit-images 2   # download the images
.venv/bin/python -m src.crawl dprevived export                       # posts.jsonl and edits.jsonl
```

## Build and normalize

```bash
.venv/bin/python -m src.process build --dry-run      # filter the candidates and print statistics
.venv/bin/python -m src.process normalize            # rewrite every image of data/images/ to the common format
.venv/bin/python -m src.process pack                 # work/exports/editjudge-data.zip for Kaggle
```

A candidate is kept when its request is not empty, its single original is readable, every image is at least
256 px on its shorter side, and at least 2 distinct edits remain. `normalize` keeps the first frame, applies the EXIF
rotation, converts to sRGB 8-bit RGB, resizes to at most 1,024 px and writes JPEG quality 92 without metadata.
`build` refuses to overwrite the final dataset.

## Rank edits

Each sample is ranked by 3 of the 9 annotators, best to worst, with no ties: v1 holds the first 7,621 samples and v2
the other 10,134, in 39 chunks each.

```bash
.venv/bin/python -m src.rank plan --version v1       # chunks and assignments -> work/ranking/v1/
.venv/bin/python -m src.rank zip --version v1        # chunk zips for the annotators -> work/ranking/dist/
.venv/bin/python -m src.rank app                     # ranking app zip -> work/ranking/dist/
.venv/bin/python -m src.rank merge --version v1      # check results, agreement -> work/ranking/v1/labels/
.venv/bin/python -m src.rank finalize --version v1 --stand-in upvote --min-accuracy 0.6 --hard-margin 0.1
.venv/bin/python -m src.rank export                  # data/pairs.jsonl and data/images/, filters applied
```

`finalize` fits a one-coin model of each annotator's accuracy from pairwise agreement, weights the votes by
log(p / (1 - p)), adds the RealEdit upvote order as a half-weight vote, and takes the order with the highest sum of
log P over all pairs. In RealEdit samples, annotators below 0.6 accuracy, missing annotators and pairs between 0.4
and 0.6 fall back to the upvote order. The `review-*` commands run a second review round
(`notebooks/ranking_review.ipynb`).

## Filter images

```bash
.venv/bin/python -m src.filters list                                                # detectors and their packages
.venv/bin/python -m src.filters prepare --task nsfw                                 # public benchmark sets
.venv/bin/python -m src.filters multirun --task nsfw --on benchmark --latency 100   # every detector, both GPUs
.venv/bin/python -m src.filters evaluate --task nsfw --on benchmark                 # metrics and votes of every subset
.venv/bin/python -m src.filters run --task nsfw --model nemo                        # one detector on the dataset
.venv/bin/python -m src.filters vote --task nsfw --models nemo,falconsai            # -> work/filters/nsfw/decisions.jsonl
```

| Task | Detectors | Used on the dataset (2026-11-07) |
|---|---|---|
| `nsfw` | `falconsai`, `owen`, `nudenet`, `opennsfw2`, `mobilenet`, `nemo`, `clip` | `nemo` + `falconsai`: 48 images flagged |
| `watermark` | `convnext`, `efficientnet`, `yolo`, `laion`, `clip`, `ocr` | `convnext` at 0.7: 5,096 images flagged |

A detector subclasses `Detector` (`load`, `score`) and is registered in its folder's `DETECTORS`.

## Analyze requests

One call to Qwen2.5-VL-7B per request, with RealEdit's prompts, gives a simplified instruction and one or more
"operation subject" categories. RealEdit samples keep their published instruction and only get categories
(`prompts/categorize_v1.txt`), the others get both (`prompts/analyze_v2.txt`).

```bash
.venv/bin/python -m src.instructions complete --client qwen2.5-vl-7b --max-hours 10   # Kaggle: every request, resumable
.venv/bin/python -m src.instructions merge --client qwen2.5-vl-7b                     # -> work/instructions/<client>/final.jsonl
.venv/bin/python -m src.instructions reparse --run qwen2.5-vl-7b:analyze_v2           # parse stored answers again
```

## Train the scorer

Five frozen encoders (CLIP ViT-L/14, PickScore, SigLIP, HPSv2.1, DINOv2) embed every image and text once. A small
head gives one score per edit and is trained on pairs of edits of the same request with the soft labels, 5 seeds
per configuration.

```bash
python -m src.scorer embed --gpus 2              # Kaggle: embeddings -> work/scorer/embeddings/
python -m src.scorer baselines                   # similarity baselines and the human ceiling
python -m src.scorer train                       # every run of configs/scorer.toml -> work/scorer/runs/
python -m src.scorer latency                     # Kaggle: time of one request per scorer
python -m src.scorer rewards --max-hours 10      # Kaggle: reward models and VLM judges, resumable
python -m src.scorer report                      # -> work/scorer/report.md
```

| Test split (2026-11-07) | Result |
|---|---|
| `mlp-siglip` pairwise accuracy | 56.7% (human ceiling 67.3%) |
| Gain over CLIP-score, PickScore, SigLIP, HPSv2.1 | +4.9 to +8.5 points |
| Compared with 7B editing reward models | similar accuracy, 23 to 100 times faster |
| Time of one request (2 edits) on a T4 | 0.2 s |

## Rank editors

| Task | Specialists |
|---|---|
| remove | `lama`, `migan`, `rorem`, `objectclear`, `osor` |
| add_replace | `sdxl-inpaint`, `paint-by-inpaint`, `erasedraw` |
| enhance | `realesrgan`, `hvi-cidnet`, `instructir`, `vosr` |
| restore | `vosr`, `codeformer`, `gfpgan` |
| change_color | `ddcolor`, `sdxl-inpaint` |
| formatting | `ben2`, `birefnet`, `plain-code`, `sdxl-outpaint`, `realesrgan` |
| open_ended | the generalists only |

The generalists `instruct-pix2pix`, `magicbrush`, `realedit` and `flux2-klein-4b` run on every task. For region
edits Qwen2.5-VL-7B writes an edit plan and Grounding DINO + SAM 2.1 make the mask. Outputs are resized back and
pasted over the mask, then scored next to the human edits.

```bash
python -m src.editors samples --task remove --size 80   # dev samples of the task -> work/editors/samples/
python -m src.editors plan --task remove                # Kaggle: Qwen2.5-VL-7B edit plans
python -m src.editors masks --task remove               # Kaggle: Grounding DINO + SAM 2.1 masks
python -m src.editors runall --task remove              # Kaggle: every model of the task, one process each
python -m src.editors score --task remove               # Kaggle: the scorer on every output
python -m src.editors report --task remove              # report.md and contact sheets
python -m src.editors summary                           # -> work/editors/summary.md, every task and model
```

An editor subclasses `Editor` (`load`, `edit`, `uses_mask`, `ops` or `applies`, `keep_size`, `settings_version`)
in `models/` and is registered in `EDITORS`. On the scored run of 2026-11-26 (80 requests per task, T4), FLUX.2
klein 4B ranks first on every task but needs about 18 s per image, against 0.1 to 9 s for most other models.

## Kaggle notebooks

Each notebook clones branch `main`, reads the private dataset through `EJ_DATA_DIR`, writes to
`/kaggle/working/out` (`EJ_OUTPUT_DIR`) and zips it at the end. Long runs stop after `HOURS` and resume when the
previous output is attached as input. Settings: GPU T4 x2, internet on.

| Notebook | Runs |
|---|---|
| `filters_nsfw_benchmark`, `filters_watermark_benchmark` | every detector on the public benchmark sets |
| `filters_apply` | the chosen detectors on the dataset |
| `instructions_complete` | instruction and categories of every request |
| `scorer_train` | embeddings, similarity baselines, heads, report |
| `scorer_baselines` | reward-model and VLM-judge baselines |
| `editors_run` | every editing model on every task, scored |
| `ranking_review` | the second review round (built by `python -m src.rank.review.notebook`) |
