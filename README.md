# pneumonia_pneumothorax_ai

A local-GPU, Docker-deployable **clinical decision-support research prototype**
for chest X-ray (CXR) analysis. It combines object detection (pneumonia / lung
opacity), segmentation (pneumothorax), multi-label disease classification,
a transparent severity estimate, biomedical embeddings, similar-case retrieval
(RAG), and grounded preliminary report generation behind a FastAPI backend and
a two-tab Streamlit frontend, coordinated by a modular agentic pipeline.

> ## ⚠️ Safety notice — read first
> This is a **RESEARCH PROTOTYPE and NOT a medical device**. It is not FDA/CE
> cleared and must not be used for real clinical diagnosis, triage, or treatment
> decisions. Every output is preliminary, may be incomplete or wrong, and
> **must be reviewed and confirmed by a qualified clinician / radiologist**.
> The system is designed to *never* emit treatment instructions, and to avoid
> over-confident or fabricated findings — when a model is unavailable it runs in
> a clearly-labelled placeholder mode that produces no confident findings rather
> than inventing them.

---

## Architecture

```
                          ┌──────────────────────────┐
                          │   Streamlit frontend      │
                          │  (2 tabs, HTTP client)    │
                          └────────────┬──────────────┘
                                       │ REST
                          ┌────────────▼──────────────┐
                          │      FastAPI backend       │
                          │  /inference /report /...   │
                          └────────────┬──────────────┘
                                       │
                          ┌────────────▼──────────────┐
                          │       Orchestrator         │
                          │  (owns shared agents)      │
                          └────┬───────────────┬───────┘
        ┌──────────────┬───────┴───┬───────────┴─────┬───────────────┐
        ▼              ▼           ▼                 ▼               ▼
  Preprocessing   Detection   Pneumothorax     Classifier       Severity
     Agent          Agent        Agent            Agent           Agent
        │              │           │                 │               │
        └──────────────┴─────┬─────┴─────────────────┴───────┬───────┘
                             ▼                                ▼
                     Embedding + RAG Agents            Report Agent
                             │                                │
                             ▼                                ▼
                        VectorStore                    Validator Agent
                    (FAISS / NumPy)                (safety guardrails)
                             │
        ┌────────────────────┴───────────────────────────────────────┐
        ▼                                                             ▼
  Model wrappers (fine-tuned → pretrained → placeholder):
  detector · segmenter · classifier · BiomedCLIP · PubMedBERT · BioGPT
```

Each agent has a single typed `run(**inputs) -> dict` contract (documented in
its module docstring), so stages are loosely coupled and independently testable.
Model wrappers share one loading lifecycle: **fine-tuned weights → pretrained
base → clearly-labelled placeholder mode** (the last only when `PPX_ALLOW_MOCK=1`).

### Directory layout

```
pneumonia_pneumothorax_ai/
├── config/            # env-var settings + model_config.yaml (fine-tune defaults)
├── app/
│   ├── main.py        # FastAPI backend (all endpoints)
│   ├── schemas.py     # Pydantic request/response contracts
│   ├── agents/        # 10 agents + orchestrator
│   ├── models/        # modular model wrappers (swap weights freely)
│   ├── utils/         # image I/O (DICOM/PNG/JPG), bbox, mask/RLE, viz
│   └── vectorstore/   # local FAISS index with NumPy fallback
├── frontend/          # Streamlit app (2 tabs)
├── datasets/          # prepare_*.py (validate/convert only) + build_index.py
├── training/          # fine-tune_*.py (5) — FINE-TUNING ONLY, never from scratch
├── tests/             # pytest unit tests (pure-Python core genuinely passes)
├── docker/            # Dockerfile.gpu
├── docker-compose.yml # backend + frontend services
├── model_weights/     # put fine-tuned .pt files here
└── scripts/run_local.sh
```

---

## Quick start (Docker, GPU)

Prerequisites: an NVIDIA GPU, recent driver, Docker, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
cp .env.example .env          # adjust paths if you like
docker compose up --build     # backend :8000, frontend :8501
```

Then open the Streamlit UI at <http://localhost:8501>. With no fine-tuned
weights present, the app runs in placeholder mode end-to-end (clearly labelled),
so you can exercise the full pipeline before training anything.

## Quick start (local, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # see torch note below
cp .env.example .env
./scripts/run_local.sh                    # starts backend + frontend
```

**torch note:** install the CUDA build matching your driver, e.g.
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`.

### Local GPU requirements

* NVIDIA GPU with ≥ 8 GB VRAM recommended for fine-tuning (inference is lighter).
* CUDA 12.x-compatible driver.
* The app falls back to CPU automatically if no GPU is found (`PPX_DEVICE=auto`),
  which is fine for inference/demo but slow for training.

---

## The two frontend tabs

1. **Chest X-Ray Analyzer** — upload a DICOM/PNG/JPG, see detection boxes, the
   pneumothorax overlay/boxes, a multi-label probability chart, the colour-coded
   severity level, aggregate confidence and uncertainty, an urgent-review flag,
   and the safety warning.
2. **Agentic Embedding & Report Generator** — image/text embedding summaries,
   similar-case retrieval, the grounded 8-section preliminary report, its
   evidence table, and JSON/TXT/PDF export.

---

## API endpoints

| Method | Path                | Purpose                                           |
|--------|---------------------|---------------------------------------------------|
| GET    | `/health`           | Liveness + resolved device.                       |
| GET    | `/models/status`    | Each model's weight presence and running mode.    |
| POST   | `/upload`           | Store an uploaded image, return a token.          |
| POST   | `/inference`        | Full analysis (detection/ptx/classification/severity). |
| POST   | `/severity`         | Severity from precomputed agent outputs.          |
| POST   | `/report`           | Grounded preliminary report (+ validation).       |
| POST   | `/embedding`        | Image/text embeddings + similar-case retrieval.   |
| POST   | `/datasets/prepare` | Validate local dataset availability.              |

Inference and report results are also written as JSON under `PPX_OUTPUT_DIR`.

---

## Datasets

You must obtain each dataset yourself from its official source and comply with
its licence. The scripts in `datasets/` **validate and convert local copies
only — they never download data.** Place each dataset under `PPX_DATA_DIR/<name>`.

| Dataset | Task | Folder | Get it from |
|---------|------|--------|-------------|
| RSNA Pneumonia | detection | `rsna_pneumonia/` | Kaggle: RSNA Pneumonia Detection Challenge |
| VinDr-CXR | multi-disease detection | `vindr_cxr/` | PhysioNet (credentialed) |
| SIIM-ACR | pneumothorax segmentation | `siim_acr_pneumothorax/` | Kaggle: SIIM-ACR Pneumothorax |
| CheXpert | multi-label classification | `chexpert/` | Stanford ML Group (registration) |
| MIMIC-CXR | image + report pairs | `mimic_cxr/` | PhysioNet (credentialed + CITI training) |

Prepare them, e.g.:

```bash
python -m datasets.prepare_rsna --out-format yolo
python -m datasets.prepare_siim_acr --mask-size 1024
python -m datasets.prepare_chexpert --uncertain zero
python -m datasets.prepare_vindr
python -m datasets.prepare_mimic_cxr
```

Populate the retrieval index (enables the "similar cases" panel):

```bash
python -m datasets.build_index --images-dir /path/to/pngs --limit 500
```

---

## Fine-tuning (never from scratch)

All training scripts fine-tune a **pretrained** backbone, using GPU when
available, mixed precision (AMP), early stopping, and best-checkpoint saving into
`PPX_WEIGHTS_DIR`. Defaults live in `config/model_config.yaml` and can be
overridden on the command line.

```bash
# Detector (Ultralytics YOLO from a pretrained checkpoint)
python -m training.fine_tune_pneumonia_detector --data-yaml data/rsna.yaml

# Pneumothorax segmenter (U-Net, pretrained encoder)
python -m training.fine_tune_pneumothorax_segmenter \
    --images-dir data/siim_acr_pneumothorax/png-images \
    --masks-dir  data/siim_acr_pneumothorax/masks

# Multi-label classifier (DenseNet121/ConvNeXt/Swin/ViT)
python -m training.fine_tune_multilabel_classifier \
    --labels-csv data/chexpert/processed/train_labels.csv \
    --images-root data/chexpert

# Text classifier (PubMedBERT head)
python -m training.fine_tune_text_classifier --labels-csv data/reports_labels.csv
```

Evaluate:

```bash
python -m training.evaluate_models classifier --labels-csv data/val.csv --images-root data/
python -m training.evaluate_models segmenter --images-dir data/val_imgs --masks-dir data/val_masks
```

### Adding / swapping weights

Drop a `.pt` file into `model_weights/` using the expected filename
(`pneumonia_detector.pt`, `pneumothorax_segmenter.pt`,
`multilabel_classifier.pt`, `text_classifier.pt`). The matching wrapper picks it
up automatically on next load and reports `running_mode = "fine_tuned"` via
`/models/status`. Remove the file to fall back to placeholder mode. You can point
at different backbones/model ids through `config/model_config.yaml` and the
`PPX_*_MODEL` environment variables.

---

## Running the tests

```bash
pip install -r requirements.txt
pytest -q
```

The pure-Python core (bbox conversions, RLE/mask handling, severity scoring,
report validation, preprocessing, vector store) is covered by unit tests that
pass without any model weights or GPU. The FastAPI health test runs when FastAPI
is installed.

---

## Configuration

Everything is environment-driven (see `.env.example`): dataset/weights/output
paths, device, log level, API host/port, backend URL, image size, model ids, and
`PPX_ALLOW_MOCK`. Nothing is hard-coded to a particular machine.

---

## How safety is enforced

* **Grounded reports.** Report text is composed from actual model outputs; a
  generative model, if enabled, only smooths phrasing and cannot add findings.
* **Validator agent.** Rule-based checks reject treatment/prescription language,
  over-confident phrasing, and missing required sections or disclaimer.
* **No fabrication under degradation.** Missing weights → placeholder mode with
  empty/neutral outputs and explicit uncertainty flags, never invented findings.
* **Conservative urgency.** Pneumothorax presence, a Critical score, or
  concerning note keywords set an urgent-human-review flag.
* **Ubiquitous disclaimer.** Every API response and report carries the
  research-prototype / clinician-review disclaimer.

---

## Troubleshooting

* **"Backend not reachable" in the UI** — ensure the backend is up
  (`uvicorn app.main:app`) and `PPX_BACKEND_URL` points at it.
* **CUDA not used** — check `nvidia-smi`, the NVIDIA Container Toolkit, and that
  torch was installed with a CUDA build; `GET /health` reports the device.
* **DICOM won't load** — install `pydicom` (`pip install pydicom`).
* **Empty "similar cases"** — the vector store is empty until you run
  `datasets.build_index`.
* **Model shows `mock`/placeholder in `/models/status`** — no fine-tuned weights
  found; add the `.pt` file or fine-tune first.

---

## Future improvements

* Calibrated, task-specific confidence and abstention thresholds.
* Report-vs-image consistency checking with the text model.
* Model cards, dataset datasheets, and bias/subgroup evaluation.
* DICOM-native viewer with windowing controls in the frontend.
* Swappable Chroma/pgvector backend for larger retrieval corpora.
* Prospective clinical validation before any non-research use.

---

## Licence & intended use

Research and educational use only. You are responsible for complying with the
licences of all datasets and pretrained models you use, and with applicable
medical-device and data-privacy regulations in your jurisdiction.
