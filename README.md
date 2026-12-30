<p align="center">
  <img src="frontend/public/brain-slug.svg" width="80" alt="MidLens logo" />
</p>

<h1 align="center">MidLens</h1>

<p align="center">
  <strong>Brain tumor classification from MRI scans using deep learning</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-3.0+-000?style=flat-square&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=black" />
  <img src="https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square&logo=typescript&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" />
</p>

---

## What is MidLens?

MidLens is a full-stack application that classifies brain MRI scans into four categories — **glioma**, **meningioma**, **pituitary tumor**, and **no tumor** — using a weighted ensemble of three convolutional neural networks. The system provides multi-method explainability, an agentic RAG chatbot for medical Q&A, and a modern React frontend.

---

## Screenshots

<p align="center">
  <img src="screenshots/home.png" alt="Home Page — Hero section with model stats" width="100%" />
</p>
<p align="center"><em>Home — Brain Tumor Classification hero with live ensemble stats</em></p>

<br />

<p align="center">
  <img src="screenshots/xai-analysis.png" alt="XAI Analysis — Grad-CAM attention heatmap and overlay" width="100%" />
</p>
<p align="center"><em>Analyze — Grad-CAM attention heatmap with regional importance breakdown</em></p>

<br />

<p align="center">
  <img src="screenshots/models.png" alt="Models Page — Ensemble model cards with accuracy and F1 scores" width="100%" />
</p>
<p align="center"><em>Models — EfficientNet-B3, ResNet-50, and DenseNet-121 ensemble details</em></p>

---

## Features

| Feature | Description |
|---|---|
| **3-Model Ensemble** | EfficientNet-B3, ResNet-50, and DenseNet-121 combined with F1-optimized weights |
| **Test-Time Augmentation** | 7 augmentations per model (flips, rotations, center crop) for robust predictions |
| **Temperature Scaling** | Per-model calibration for reliable confidence scores |
| **Multi-Method XAI** | Grad-CAM/Grad-CAM++, Integrated Gradients, Saliency Maps, LIME |
| **Agentic RAG Chatbot** | Sentence-transformer embeddings with FAISS search, multi-LLM fallback (Gemini/Groq) |
| **CLAHE Preprocessing** | Contrast-limited adaptive histogram equalization for enhanced MRI input |
| **Accessibility** | WCAG 2.1 AA — keyboard navigation, screen-reader support, high-contrast mode |

---

## Model Performance

What exists in this repository is the validation accuracy the training loop wrote
into each checkpoint. It is not a held-out test result, and nothing in the repo
can currently reproduce it.

| Model | Epoch | `val_acc` stored in checkpoint | Ensemble weight | Parameters |
|---|---|---|---|---|
| EfficientNet-B3 | 16 | 99.96% | 40% | 12M |
| ResNet-50 | 26 | 99.87% | 35% | 25.6M |
| DenseNet-121 | 3 | 98.10% | 25% | 8M |

An earlier version of this README quoted 95.4% / 93.8% / 92.5% with F1 scores.
Those figures are not reproducible from anything here and have been removed.

Read the table as "what the training run reported on its own validation split
during model selection". There is no evaluation script, no committed test split
and no seed in the repository, so no number here is evidence of generalisation to
unseen images. Re-deriving a defensible number is tracked as the next piece of
work; until then this project should not be quoted with an accuracy figure.

Ensemble weights (0.40 / 0.35 / 0.25) and temperature scales (1.15 / 1.22 /
1.28) are constants in `server/config.py`. The scripts that derived them are not
committed, so treat them as unverified settings rather than measured calibration.

### Why a higher number is not the fix

The public brain-tumour MRI corpora that this class of project trains on do not
support the scores published on them. Vangala et al., *Scores That Hold,
Benchmarks That Leak* ([arXiv:2610.00421](https://arxiv.org/abs/2610.00421)),
audit the three widely used corpora and find 28.8% of the dominant corpus's
official test split has a near-twin in its own training split, 95.5% of
traceable test images share a patient with training, and file headers alone
separate tumour from no-tumour at 0.959 balanced accuracy. Removing every leaked
test image moves balanced accuracy by -0.009 on average, so a stable score does
not certify a sound benchmark.

That is the reason this README states a validation number and no claim. The plan
is a split that is disjoint at the patient level, a committed evaluation script,
and a header-only baseline reported next to the model.

---

## Project Structure

```
MidLens/
├── run.py                         # Entry point (waitress / Flask dev server)
├── server/                        # Backend Python package
│   ├── __init__.py
│   ├── app.py                     #   Flask app factory & API routes
│   ├── config.py                  #   Class metadata, ensemble weights, settings
│   ├── classifier.py              #   TumorClassifier, ImagePreprocessor, TTA
│   ├── explainability.py          #   XAI engine (Grad-CAM, IG, Saliency, LIME)
│   └── chatbot/                   #   AI chatbot package
│       ├── __init__.py
│       ├── agent.py               #     Agentic RAG (primary)
│       ├── fallback.py            #     Multi-LLM fallback
│       ├── llm_client.py          #     Gemini / Groq API client
│       └── rate_limiter.py        #     Rolling-window rate limiter
├── models/                        # Trained weights (.pth)
│   ├── best_efficientnet_b3.pth
│   ├── best_resnet50.pth
│   └── best_densenet121.pth
├── knowledge_base/
│   └── medical_knowledge.json     # RAG knowledge base
├── frontend/                      # React 18 + TypeScript + Vite + Tailwind
│   ├── src/
│   │   ├── pages/                 #   Home, Analyze, Models, About
│   │   ├── components/
│   │   │   ├── ui/                #   Reusable UI primitives
│   │   │   ├── layout/            #   Header, Footer
│   │   │   └── features/          #   Chatbot, ModelCard, FeatureGrid, etc.
│   │   ├── context/               #   React context providers
│   │   ├── hooks/                 #   Custom hooks
│   │   ├── services/              #   API service layer
│   │   ├── types/                 #   TypeScript type definitions
│   │   └── utils/                 #   Constants, helpers
│   ├── vite.config.ts
│   └── package.json
├── data/                          # Dataset (git-ignored)
├── pyproject.toml                 # Project metadata & Ruff config
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── LICENSE                        # MIT License
└── README.md
```

---

## Quick Start

### Prerequisites

- Python ≥ 3.10
- Node.js ≥ 18 & npm
- CUDA GPU recommended (CPU fallback supported)

### 1 — Install dependencies

```bash
git clone https://github.com/TheManishCode/brain-tumor-xAI.git
cd brain-tumor-xAI

# Weights are stored with Git LFS (~525 MB). Without this step the three .pth
# files are 134-byte pointers and the API answers 503: it will not predict
# without a checkpoint.
git lfs install
git lfs pull

# Python
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

# Frontend
cd frontend && npm install && cd ..
```

### 2 — Configure environment

```bash
copy .env.example .env            # Windows
# cp .env.example .env            # macOS / Linux
```

Add your API keys in `.env` (optional — the chatbot degrades gracefully without them).
The chatbot calls NVIDIA NIM first, then Gemini, then Groq, then its local templates:

```
NVIDIA_API_KEY=your_key_here
# NVIDIA_MODEL=minimaxai/minimax-m3.1-flash   # optional override

GEMINI_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
```

NVIDIA NIM is an OpenAI-compatible endpoint; a free key is issued at build.nvidia.com.
Some catalogue models are reasoning models that return their answer in a separate
field and can come back with no content, so the default is a plain instruct model.

### 3 — Run

**Backend** (Terminal 1):

```bash
python run.py                     # production (waitress, 4 threads)
python run.py --debug             # development (Flask hot-reload)
```

**Frontend** (Terminal 2):

```bash
cd frontend
npm run dev
```

| Service | URL |
|---|---|
| Backend API | http://localhost:5000 |
| Frontend | http://localhost:5173 |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check — loaded models, device info |
| `POST` | `/api/predict` | Classify an MRI image (multipart `file`) |
| `POST` | `/api/explain` | Quick Grad-CAM explanation |
| `POST` | `/api/analyze` | Full analysis with multi-method XAI |
| `POST` | `/api/chat` | AI chatbot — `{"message": "..."}` |
| `POST` | `/api/chat/suggestions` | Context-aware suggested questions |
| `POST` | `/api/chat/clear` | Clear chat session |
| `GET` | `/api/chat/status` | Chatbot & LLM provider status |

Uploads are checked before any model sees them: a file that is not a readable image is a `400 unreadable_image`, a
format a scanner would not produce (anything outside PNG, JPEG, BMP, TIFF and WEBP) is a `415
unsupported_image_format`, and an image that decodes past the pixel limit (40 million by default, set by
`AppSettings.max_image_pixels`) is a `413 image_too_large`, because a small file can decode into a very large buffer. A
model failure returns `500` with a fixed message; the decoder's or the model's own error text stays in the server log.

An explanation that fails inside `/api/analyze` returns `explainability_error` with a fixed sentence and the traceback
goes to the log, so a partially successful analysis is still usable without handing out model paths.

Every refusal carries three keys: `success: false`, `error`, a code a client can branch on, and `detail`, one sentence
a person can read. A successful answer already carried `success: true`, so a client can branch on that one key instead of
guessing whether a body is a result or a refusal.
That includes the refusals no route sees: a request with no `file` field is `400 file_required`, an upload with no
filename is `400 file_empty`, a body over `MAX_CONTENT_LENGTH` is `413 upload_too_large`, an unknown path is `404
not_found`, a wrong method is `405 method_not_allowed`, and a server with no assistant configured answers `503
chatbot_unavailable`. Flask answers those itself unless it is told otherwise, and its own pages are HTML, which a client
parsing JSON cannot read.

`/api/health` reports `max_concurrent_inferences` and `max_waiting_inferences` alongside the model state, because those
limits decide whether a burst of scans is queued or refused.

One loaded model serves one forward pass at a time: a scan holds an inference slot while it is being classified, and a
request that arrives when the slot is taken waits only if the queue has room (`max_waiting_inferences`, four by default)
and is otherwise refused with `503 server_busy` and a `Retry-After` header. A scan does not get faster by being queued,
and a caller told to retry can decide what to do while one left waiting cannot.

The form flags on `/api/predict`, `/api/explain` and `/api/analyze` (`use_tta`, `include_gradcam`, `include_explainability`) accept
`true`/`false`, `1`/`0`, `yes`/`no` or `on`/`off`, in any case; anything else is `400 invalid_flag` naming the field. They
used to be read as `value == "true"`, which turned a typo into a feature silently switching itself off.

`analysis` on `/api/chat` and `/api/chat/suggestions` must be the analysis result object when it is sent at all; a
string or a list is `400 invalid_analysis`, because passing it through means the assistant answers a different question
than the caller thinks it asked. It is also bounded: more than 20,000 characters of JSON is `400 analysis_too_large`,
since the analysis is copied into the assistant's context and an unbounded one is an unbounded prompt.

`/api/chat` checks its input the same way: a message that is not a non-empty string is `400 invalid_message`, one longer
than 4000 characters is `400 message_too_long`, and a `session_id` longer than 128 characters is `400
invalid_session_id`.

---

## How the Ensemble Works

1. **Preprocessing** — Input MRI is resized to 224×224, enhanced with CLAHE, converted to 3-channel RGB, and normalized with ImageNet statistics.
2. **Test-Time Augmentation** — Each model runs 7 views of the same scan: as acquired, a 256→224 centre crop, a left-right mirror, ±8° rotation, a 5% shift and zoom, and slight brightness/contrast jitter. Views stay inside the anatomy a scanner can produce; there are no vertical flips or 90°/270° rotations, because an axial MRI cannot arrive that way. Predictions are averaged.
3. **Weighted Voting** — Model outputs are combined using F1-derived weights (40/35/25%).
4. **Temperature Scaling** — Per-model temperature values (1.15, 1.22, 1.28) calibrate raw logits into reliable confidence scores.
5. **Explainability** — Grad-CAM heatmaps highlight which regions influenced the decision.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite covers the two failure modes that matter for a service like this: it
must refuse to predict when no checkpoint loaded (503, never a placeholder
label), and it must never execute code out of a `.pth` file.

---

## Known limitations

- **No held-out evaluation.** See *Model Performance* above.
- **The service fails closed.** With no checkpoint in `models/`, `/api/predict`,
  `/api/explain` and `/api/analyze` return 503 and `/api/health` reports
  `degraded`. That is deliberate: an unreachable model must not look like a
  confident diagnosis.
- **Ensemble weights and temperatures are unverified constants** with no
  derivation script and no calibration report.
- **Grad-CAM can describe a different decision than the reported one.** The
  heatmap comes from a single forward pass of one model, while the reported
  prediction is the temperature-scaled TTA ensemble.
- **The chatbot falls back silently.** Without `sentence-transformers` it uses a
  hand-written TF-IDF retriever with no warning.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **ML / Backend** | PyTorch, torchvision, Flask, OpenCV, scikit-learn, sentence-transformers |
| **Explainability** | Grad-CAM++, Integrated Gradients, Saliency Maps, LIME |
| **Chatbot** | Agentic RAG, sentence-transformers, NVIDIA NIM / Gemini / Groq LLM, PubMed & web search |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, Framer Motion |

---

## Dataset

The models were trained on the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset):

| Property | Value |
|---|---|
| Total images | 7,023 |
| Classes | Glioma, Meningioma, Pituitary, No Tumor |
| Input size | 224 × 224 px |
| Color mode | RGB (converted from grayscale via CLAHE) |
| Split | 80 / 10 / 10 (train / val / test) |

---

## Disclaimer

> **This application is for research and educational purposes only.** It is not intended for clinical diagnosis or medical decision-making. Always consult qualified healthcare professionals for medical advice.

---

## License

[MIT](LICENSE)
