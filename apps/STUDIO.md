# EditJudge apps

**EditJudge Studio** (`apps/web/`) is the live photo-editing assistant: it reads a request in English or Vietnamese,
runs the best-ranked editing models of its edit type, scores every edit with our scorer and shows them in rank order.
The **ranking app** (`apps/ranking/`) is the Gradio app the annotators used to rank the dataset's edits.

## Layout

```
apps/
├── web/
│   ├── run.py                    # starts uvicorn, also --check and --precompute on the GPU server
│   ├── download.py               # GPU server: downloads the live demo's models
│   ├── fetch_dev_split.py        # downloads the 5 sample photos again (they are committed)
│   ├── backdrop.py               # builds the blurred background photos (needs data/)
│   ├── dev_split/                # 5 sample photos, manifest.json, their kept edits in outputs/
│   └── studio/
│       ├── main.py               # FastAPI routes
│       ├── schemas.py            # request and response models
│       ├── pipeline.py           # uploads, samples, jobs (run, score, rank)
│       ├── catalog.py            # the live models, rankings.json, dataset.json
│       ├── result_cache.py       # answered requests kept on disk
│       ├── request/
│       │   ├── router.py         # keyword intents of a request (EN and VI)
│       │   └── assistant.py      # reads the request, picks the models, the Rankings view
│       ├── models/
│       │   ├── model_runner.py   # runs one model: the real one on the GPU server, else a handler
│       │   ├── editing_model.py  # the handlers' interface
│       │   ├── mock_models.py    # laptop handlers: mocks, plain code, Lanczos stand-in of Real-ESRGAN
│       │   ├── mock_recipes.py   # what the mocks do, intent by intent
│       │   ├── imageops.py       # numpy / PIL operations of the mocks
│       │   └── local_esrgan.py   # Real-ESRGAN x4plus on the laptop (spandrel)
│       ├── scoring/
│       │   ├── scorer.py         # the scorer of a job, retries and fallback
│       │   ├── model_scorers.py  # mlp-siglip, ImageReward and EditReward wrappers
│       │   ├── proxy_scorer.py   # the laptop's proxy score
│       │   └── image_features.py # image measurements of the proxy
│       ├── live/
│       │   ├── backend.py        # GPU server: Qwen2.5-VL-7B, Grounding DINO + SAM 2.1, the editors
│       │   ├── env.py            # backend choice, server settings, free GPU memory
│       │   ├── gpu_cache.py      # editors on the GPU and in RAM, their measured times
│       │   └── editor_check.py   # run.py --check: every live editor once
│       ├── templates/index.html  # the page: tabs Assistant, Rankings, Dataset
│       ├── static/               # css/, js/ (ES modules, no build step), backdrop/ (photos without people)
│       └── data/                 # rankings.json, editor_times.json, dataset.json
├── ranking/
│   ├── app.py                    # handlers and layout
│   ├── store.py                  # chunks and results
│   ├── display.py, render.py     # the sample view
│   ├── assets.py                 # guide text, colours, CSS and JS
│   └── run_mac.command, run_windows.bat
└── STUDIO.md
```

Not in git: `studio/uploads/`, `studio/outputs/` and `studio/.cache/` (written by the running app). On the GPU
server the models, caches, measurements and result cache in the clone's `work/` (`work/hf_cache/`, `work/models/`,
`work/web/`), downloaded by `download.py` and written by `run.py`. Also the ranking app's `chunks/` and `results/`.

## EditJudge Studio

| Part | Laptop (mock backend) | GPU server (real backend, `studio/live/`) |
|---|---|---|
| Edit type and models | `request/router.py` and `request/assistant.py`, from `studio/data/rankings.json` | the same |
| Instruction | the request as written | Qwen2.5-VL-7B rewrites it in English (`src/editors/prompts/request_v1.txt`) |
| Region | none | Qwen's edit plan and Grounding DINO + SAM 2.1 masks, as in the benchmark |
| Editing models | plain code and Real-ESRGAN run, the others are mocks that wait about as long as the real model | the `src/editors` wrappers |
| Score | proxy heuristic (`scoring/proxy_scorer.py`) | mlp-siglip (`weights/mlp-siglip.pt`) |

One request:

| Step | Code | What happens |
|---|---|---|
| 1. Read | `request/assistant.py` `understand` | edit type (one of 7), operations, English instruction, target (at most 100 characters) |
| 2. Pick | `request/assistant.py` `pick_models` | models of the type, best benchmark score first, without FLUX.2 klein 4B and InstructPix2Pix (too slow live), single-operation models only on their operation, 6 models when 6 apply, else 3, or all when fewer |
| 3. Run | `pipeline.py` `Jobs` | one after another, shortest expected time first, one job at a time while others wait |
| 4. Score | `scoring/scorer.py` | every output as soon as it is ready, the best is marked |
| 5. Show | `static/js/results.js` | cards in rank order, a before / after slider on the best edit |

The score shown is `32 * ln(1 + s^4)`, where `s` is the benchmark's score (`exp` of the head's output): the order of
`s` is kept and the values spread out (s = 1 gives 22.18, s = 2.5 gives 118.09). A model's progress bar fills over
its expected time: load plus one edit as measured on the GPU server (`work/web/editors.json`), else as measured on
server A on 2026-11-28 (`studio/data/editor_times.json`), else its T4 seconds times `EJ_WEB_SPEEDUP`.

The 5 sample photos (`dev_split/`: Picsum/Unsplash, COCO, Wikimedia Commons, no people except a public-domain
portrait of about 1875-1885) have one request each: `cats` (remove), `walrus` (add), `fjord` (change colour),
`lioness` (enhance), `portrait` (restore). Their edits made on the GPU server are kept in
`dev_split/outputs/<id>/<model>.jpg`, so these requests replay without running a model, on the laptop too.

### Run on a laptop

Python 3.10 or newer, run from the repo root.

```bash
python3 -m venv .venv                                # local environment
.venv/bin/pip install -r requirements/web.txt        # FastAPI, Pillow, numpy, torch, spandrel
.venv/bin/python apps/web/run.py                     # http://127.0.0.1:8000, API docs at /docs
.venv/bin/python apps/web/run.py --port 8010 --reload   # another port, restart on code changes
```

| Variable | Default | Meaning |
|---|---|---|
| `EJ_WEB_BACKEND` | `auto` | `real` on CUDA, `mock` elsewhere |
| `EJ_WEB_SCORER` | `auto` | `mlp-siglip` on CUDA, else the proxy, also `imagereward`, `editreward` |
| `EJ_WEB_SPEEDUP` | measured | T4 seconds times this = edit seconds of a model never measured |
| `EJ_WEB_MOCK_DELAY` | `1` | `0`: mocks return at once |
| `EJ_WEB_REAL_MODELS` | `1` | `0`: a Lanczos mock replaces Real-ESRGAN (no torch needed) |
| `EJ_WEB_ESRGAN_MAX_SIDE` | `512` | Real-ESRGAN input size on the laptop |
| `EJ_WEB_KEEP_RUNS` | `40` | job folders kept in `studio/outputs/` |
| `EJ_WEB_UPLOADS`, `EJ_WEB_OUTPUTS`, `EJ_WEB_CACHE` | under `studio/` | storage folders |
| `EJ_WEB_EDITORS_GB` | `24` | GPU server: GPU memory the editors may hold |
| `EJ_WEB_RAM_GB` | `40` | GPU server: RAM for editors moved off the GPU |
| `EJ_WEB_CACHE_RESULTS` | `1` | GPU server: `0` runs every request again |

### API

| Method | Path | Body / result |
|---|---|---|
| GET | `/` | the app (`#rankings` and `#dataset` open those tabs) |
| GET | `/api/health` | status, device, model count, scorer, backend |
| GET | `/api/samples` | sample photos with request, source, author, licence |
| POST | `/api/upload` | multipart `file` -> `{image_id, url, width, height, filename, bytes}` |
| POST | `/api/jobs` | `{image_id` or `sample_id, instruction, task?}` -> `202` and the job |
| GET | `/api/jobs/{job_id}` | the job, polled by the page |
| GET | `/api/rankings` | per edit type: every benchmarked model, score, seconds, whether it runs live |
| GET | `/api/backdrop` | the background photos |
| GET | `/api/dataset` | the figures of the Dataset tab |

Uploads: JPEG, PNG, WebP, BMP, TIFF or GIF, up to 25 MB and 60 MP, stored with the EXIF rotation applied, in RGB, at
most 2048 px. Errors return `{"detail": "..."}` with 400 (empty file), 404 (unknown image, sample or job), 413 (too
large), 415 (not an image) or 422 (invalid body).

## GPU server

The demo runs the web app and every model in one process and one conda environment on one GPU, set up on an NVIDIA
RTX PRO 5000 Blackwell (48 GB, compute capability 12.0, so torch for CUDA 12.8 or newer).

| Measured on the demo server | Value |
|---|---|
| Editors that pass `--check` (2026-11-28) | 20 / 20 |
| Disk: models / environment | about 71 GB / 10 GB |
| One edit of a 640 x 480 photo, model loaded | under 2 s for most models |
| Load from disk | 0.3 to 29 s |
| Add request, 3 models: loaded / from disk | 5.4 s / about 22 s |
| Remove request, 6 models: loaded / from disk | 11 s / 73 s |

Python 3.11 (basicsr needs distutils). Commands run under `nohup` with `python -u`, so the SSH session can close and
the log is written line by line. Set the three paths first, then run from the repo root:

```bash
PY=<conda env>/bin/python                            # the environment's Python, no conda activate needed
LOGS=<log folder> && mkdir -p $LOGS                  # where the logs go
cd <clone of edit-judge>                             # the repo root on the server
```

Set up once (about 85 GB free disk, install 10-15 min, download about 30 min, check 15-30 min):

```bash
git clone -b main https://github.com/CryAndRRich/edit-judge.git   # the code
conda create -n imageedit python=3.11 -y             # a fresh environment
nohup bash -c "
$PY -m pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130 &&
$PY -m pip install -r requirements/server.txt &&
$PY -m pip install --no-deps gfpgan==1.3.8 facexlib==0.3.0 &&
$PY -c 'import torch; print(torch.__version__, torch.cuda.is_available())' &&
$PY -u apps/web/download.py
" > $LOGS/setup_$(date +%m%d_%H%M).log 2>&1 &        # torch, packages, the torch check, the models
nohup bash -c "$PY -u apps/web/run.py --check && $PY -u apps/web/run.py --precompute" \
  > $LOGS/check_$(date +%m%d_%H%M).log 2>&1 &        # measure every editor, fill the result cache, ends "20/20 ok"
```

| Command | Does |
|---|---|
| `download.py` | downloads only the models the assistant can pick (`--dry-run` lists them, a second run resumes) |
| `run.py --check` | loads every editor, edits a sample, moves it to RAM and back, edits again, writes load and edit times to `work/web/editors.json` (`--models lama,osor` checks only some) |
| `run.py --precompute` | runs the sample requests on the real models into the result cache |

Run the demo, and stop it:

```bash
git pull                                             # latest code, run --check again if models changed
pkill -f "[a]pps/web/run.py"; sleep 2                # stop the old app ([a] keeps pkill from matching itself)
nohup $PY -u apps/web/run.py > $LOGS/serve_$(date +%m%d_%H%M).log 2>&1 &   # start the app
curl -s 127.0.0.1:8000/api/health                    # ready when "backend": "real", "reader": true, "loading": null
ssh -N -L 8000:127.0.0.1:8000 <server>               # on the laptop: tunnel, then open http://127.0.0.1:8000
pkill -f "[a]pps/web/run.py"                         # on the server: stop the demo and free the GPU
```

How it stays fast (`studio/live/`):

| Mechanism | Effect |
|---|---|
| Qwen2.5-VL-7B (bfloat16, about 16 GB), Grounding DINO, SAM 2.1 and SigLIP load at start-up | no reader or scorer load per request |
| Editors in three tiers: GPU (`EJ_WEB_EDITORS_GB`, least recently used leaves first), RAM (`EJ_WEB_RAM_GB`), disk | a load is paid on first use only |
| Result cache in `work/web/results/` | the same photo and request run once, later the saved edits replay |
| Editors checked before they load (applies, has a region) | nothing loads for an edit that cannot run |

## Ranking app

Python 3.10 or newer, run from the repo root.

```bash
.venv/bin/python -m src.rank app                     # app zip with RANKING_APP_FILES -> work/ranking/dist/
.venv/bin/python -m src.rank zip --version v1        # one zip per chunk -> work/ranking/dist/
```

An annotator unzips the app, puts the chunk zips into `chunks/` and double-clicks `run_windows.bat` or
`run_mac.command` (the first start installs Gradio into `.venv/`). Clicking an edit gives it the next rank, clicking
it again removes it. A sample that cannot be ranked fairly is skipped with a reason. Work is saved after every
sample to `results/<chunk>__<name>.json`:

```json
{"app_version": "1.4", "version": "v1", "chunk": "v1_c07", "annotator": "<name>", "updated_at": "...",
 "n_samples": 195, "n_ranked": 180, "n_skipped": 15,
 "records": {"<sample id>": {"ranking": ["02", "01", "03"], "skipped": false, "skip_reason": null,
                             "seconds": 21.4, "saved_at": "..."}}}
```

Every `*.py` file of `apps/ranking/` must be listed in `RANKING_APP_FILES` (`src/rank/chunks.py`), or the zip build
stops.
