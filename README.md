# AutoAssess AI — Car Damage Detection, Severity Assessment & Insurance Claim Estimation

An academic, production-style system that analyses vehicle photographs with a **YOLOv5** object detector,
marks damaged regions, estimates a **preliminary** severity and repair cost, and manages the resulting
insurance claim through a **human review** workflow with PDF reports and analytics.

> **Honesty first.** This repository ships **no trained damage-detection weights** and **no dataset**.
> Until you train a model (see [Training](#8-yolov5-training-instructions)), the app runs in a clearly
> labelled **Demo mode** that shows *simulated* boxes and never displays confidence scores. No accuracy
> figures appear anywhere unless they were produced by a real evaluation run.

---

## Contents
1. [Project overview](#1-project-overview) · 2. [Problem statement](#2-problem-statement) · 3. [Objectives](#3-objectives)
4. [System architecture](#4-system-architecture) · 5. [Features](#5-features) · 6. [Technology stack](#6-technology-stack)
7. [Dataset preparation](#7-dataset-preparation) · 8. [YOLOv5 training](#8-yolov5-training-instructions) · 9. [Model configuration](#9-model-configuration)
10. [Installation](#10-installation-steps) · 11. [Windows setup commands](#11-windows-setup-commands) · 12. [Running the app](#12-application-execution)
13. [Database structure](#13-database-structure) · 14. [Testing](#14-testing-instructions) · 15. [Screenshots](#15-screenshots)
16. [Limitations](#16-limitations) · 17. [Future enhancements](#17-future-enhancements) · [Project explanation for demos/interviews](docs/PROJECT_EXPLANATION.md)

---

## 1. Project overview
A surveyor-style inspection platform: an operator registers a claim, uploads one or more photos of the
vehicle, and the system

1. validates and stores the photos (originals are never modified),
2. detects damage regions with YOLOv5 (8 configurable classes),
3. infers the affected component and a rule-based **preliminary severity** with an explanation for every region,
4. builds a repair / replacement / labour **cost estimate** from an editable rate card (INR by default),
5. writes everything to SQLite with the claim in **Pending Review**,
6. lets an authenticated **human reviewer** move the claim through *Under Review → Approved / Rejected*,
7. produces a downloadable **PDF claim report** and portfolio **analytics**.

The AI never approves or rejects a claim.

## 2. Problem statement
Motor-insurance claims start with a manual photo inspection that is slow, inconsistent between assessors
and hard to audit. A computer-vision assistant can pre-screen photos, localise visible damage and produce a
consistent, explainable first estimate, so human assessors spend their time on verification and decisions
rather than data entry, while keeping every decision with a person.

## 3. Objectives
* Detect and localise visible exterior damage with a YOLOv5 detector trained on a YOLO-format dataset.
* Produce an **explainable** preliminary severity (MINOR / MODERATE / SEVERE) from documented rules.
* Estimate repair cost from a configurable rate card, clearly labelled as illustrative.
* Persist claims, detections, estimates and review history in a normalised database.
* Enforce human-in-the-loop decisions with authenticated reviewers and an audit trail.
* Deliver a professional dashboard, PDF reports and analytics suitable for a final-year demonstration.
* Be transparent: distinguish real predictions, demo simulations and estimates everywhere.

## 4. System architecture

```
                 ┌──────────────────────── Streamlit UI (app.py + app_pages/) ───────────────────────┐
                 │ Dashboard · New Inspection · Damage Analysis · Cost Estimation · Claims · Analytics │
                 └──────────────┬─────────────────────────────────────────────┬───────────────────────┘
                                │ ClaimForm + UploadedImage[]                 │ queries / review actions
                                ▼                                             ▼
┌───────────── src/claims/claim_service.py (orchestration) ─────────────┐   src/claims/auth.py
│ validate → store original → preprocess → detect → analyse → annotate  │   (PBKDF2 reviewer accounts)
│ → overall severity → cost estimate → AI summary → persist (1 txn)     │
└───┬───────────────┬─────────────────────┬──────────────────┬──────────┘
    ▼               ▼                     ▼                  ▼
src/utils/      src/detection/        src/assessment/     src/database/        src/reporting/
validators      preprocessing         damage_analysis     connection           pdf_generator
image_utils     detector (YOLOv5 /    severity            schema (SQLite)      report_templates
logger          demo mode)            cost_estimator      repository
                annotation                ▲                                        ▲
                training / evaluation     │ configs/severity_rules.yaml           │ outputs/reports/*.pdf
                     ▲                    │ configs/pricing.yaml
                     │ models/model_config.yaml, models/best.pt
```

**Detection modes**

| Mode | When | What the user sees |
|---|---|---|
| `model` | `models/best.pt` exists, loads, and its classes are damage classes | real boxes + real confidence % |
| `demo`  | weights missing, failed to load, `force_demo: true`, or the checkpoint looks like a **COCO** model | amber "Demo mode" banners, simulated boxes, *no* confidence, `DEMO` watermark on images and PDFs |

The detector **refuses** generic COCO checkpoints (classes like *person, car, truck*) so an unrelated
pretrained model can never be passed off as a damage detector.

## 5. Features
* **Detection** — YOLOv5 via `ultralytics` (YOLOv5u checkpoints) or classic YOLOv5 repo checkpoints via `torch.hub`; configurable
  confidence/IoU/image size; CUDA auto-detect with CPU fallback; FP16 on GPU; model cached across Streamlit reruns.
* **Image processing** — content-based validation (Pillow decode + verify, real format check, size/pixel limits),
  EXIF orientation, alpha flattening, bounded working resolution, annotated copies (originals untouched).
* **Severity** — per-region score from damage class, relative area band and safety-critical component, class minimum
  floors, low-confidence flag (confidence never changes severity), claim-level escalation; every step explained.
* **Component inference** — damage type + user-selected photo view + box position → component, with its basis recorded.
* **Cost estimation** — repair vs replace rules, labour hours × rate, paint/refinish, tax, de-duplication
  (replacement covers other damage on the same part; paint charged once per part); Indian digit grouping.
* **Claims** — unique IDs `CLM-YYYYMMDD-XXXXXX`, search by ID/registration/claimant, status + date filters, review
  history, delete with typed confirmation, PDF download.
* **Security** — parameterised SQL, path-traversal-safe storage, sanitised filenames, PBKDF2-SHA256 reviewer
  passwords, login attempt limit, localhost-only server, Streamlit telemetry off, Ultralytics analytics off, no external APIs.
* **Training tooling** — dataset validator, training wrapper, ultralytics validation + independent numpy metrics
  (precision, recall, mAP@0.5, mAP@0.5:0.95, confusion matrix), training-curve plots, CLI inference.

## 6. Technology stack
| Area | Technology |
|---|---|
| Language | Python 3.10+ (developed and tested on 3.13.2) |
| Detection | YOLOv5 (YOLOv5u via `ultralytics` 8.4; classic YOLOv5 repo via `torch.hub`), PyTorch 2.14 + CUDA 12.6 |
| Imaging | OpenCV, Pillow, NumPy |
| UI / charts | Streamlit 1.67, Plotly |
| Data | SQLite (stdlib `sqlite3`), Pandas |
| Reports | ReportLab |
| Config | PyYAML, python-dotenv |
| Tests | pytest, Streamlit `AppTest` |

## 7. Dataset preparation
Full guide: **[docs/DATASET.md](docs/DATASET.md)**. In short:

```
data/
  dataset.yaml            # class names (order = class ids)
  images/{train,val,test}/*.jpg
  labels/{train,val,test}/*.txt   # one line per box: class x_center y_center width height (normalised 0-1)
```

* Use only data you are **licensed** to use (e.g. datasets published under CC BY 4.0, research datasets whose
  terms you have accepted, or your own photos taken with the owner's consent). Check each licence yourself.
* Annotate with CVAT, Label Studio or Roboflow and export in **YOLO** format.
* Map third-party class names onto ours with `class_aliases` in `models/model_config.yaml`.
* Check the dataset before training (prints real image/instance counts per split and any label errors):

```powershell
.venv\Scripts\python scripts\train.py --check-only
```

## 8. YOLOv5 training instructions
Details and alternatives (classic YOLOv5 repository): **[docs/TRAINING.md](docs/TRAINING.md)**.

```powershell
# Transfer learning: start from COCO-pretrained YOLOv5s weights (downloaded once by ultralytics),
# fine-tune on YOUR damage dataset, then copy best.pt into models/ for the app
.venv\Scripts\python scripts\train.py --weights yolov5su.pt --epochs 100 --imgsz 640 --batch 16 --export

# Evaluate on the held-out test split (P, R, mAP@0.5, mAP@0.5:0.95, confusion matrix, PR curves)
.venv\Scripts\python scripts\validate.py --weights models\best.pt --split test

# Same metrics computed by this project's own implementation
.venv\Scripts\python scripts\validate.py --weights models\best.pt --split test --engine custom

# Command-line inference (JSON + annotated copies in outputs\predictions)
.venv\Scripts\python scripts\predict.py assets\sample_images --view "Left Side"
```

COCO-pretrained weights are only an *initialisation*; the model becomes a damage detector only after training on
damage data. Training writes `runs/train/<name>/` (weights, `results.csv`, `training_curves.png`,
`training_info.json`). With `--export`, `models/training_info.json` stores the metrics actually logged in the last
epoch and the *Reports & Analytics* page displays them.

RTX 4060 (8 GB) guidance: `yolov5su`/`yolov5mu` at 640 px with `--batch 16`; use `--batch 8` for `yolov5lu`.

## 9. Model configuration
`models/model_config.yaml` (no code changes needed):

| Key | Purpose |
|---|---|
| `weights` | path to trained weights (default `models/best.pt`) |
| `backend` | `auto` / `ultralytics` / `yolov5_hub` |
| `yolov5_repo_dir` | local clone of the classic YOLOv5 repo (for `yolov5_hub`) |
| `device` | `auto` (CUDA if available, else CPU), `cpu`, `cuda:0` |
| `confidence_threshold`, `iou_threshold`, `max_detections`, `image_size` | inference settings |
| `max_working_side` | uploads are downscaled to this before analysis (memory bound) |
| `force_demo` | always run demo mode |
| `classes`, `class_aliases`, `class_colors` | class list, name mapping, box colours |

Other configuration: `configs/severity_rules.yaml` (documented assumptions A1–A5), `configs/pricing.yaml`
(illustrative rate card), `.env` (see `.env.example`), `.streamlit/config.toml` (theme, upload limit, localhost binding).

## 10. Installation steps
1. Install Python 3.10–3.13 and (for GPU) a recent NVIDIA driver.
2. Create a virtual environment in the project folder.
3. Install PyTorch from the official index matching your hardware, then `requirements.txt`.
4. Generate the logo and synthetic sample images, initialise the database, create a reviewer account.
5. Start Streamlit.

## 11. Windows setup commands
Run in PowerShell from the project folder. (If `Activate.ps1` is blocked, skip activation and call
`.venv\Scripts\python` directly as shown.)

```powershell
cd "D:\Car Damage Analysis"
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
# NVIDIA GPU (CUDA 12.6 wheels):
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# ...or CPU only:
# .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
.venv\Scripts\python scripts\generate_sample_assets.py
.venv\Scripts\python scripts\initialize_db.py
.venv\Scripts\python scripts\create_reviewer.py --username reviewer1 --name "Your Name"
```

Optional demo content (12 claims flagged **SAMPLE**, produced in demo mode from synthetic illustrations):

```powershell
.venv\Scripts\python scripts\seed_sample_data.py
```

## 12. Application execution

```powershell
.venv\Scripts\python -m streamlit run app.py
```

Open <http://localhost:8501>. The server binds to `localhost` only (see `.streamlit/config.toml`).

Typical demo flow: **New Inspection** → fill vehicle details, upload photos, choose each photo's view → **Start AI
analysis** → **Damage Analysis** (side-by-side, "why?" explanations) → **Cost Estimation** → **Claim
Management** (sign in as reviewer → record decision → generate PDF) → **Reports & Analytics**.

## 13. Database structure
SQLite file `storage/claims.db` (created by `scripts/initialize_db.py` or on first run).

| Table | Key columns | Notes |
|---|---|---|
| `vehicles` | `vehicle_id` PK, registration_number, manufacturer, model, manufacture_year, color | |
| `claims` | `claim_id` PK, `vehicle_id` FK, claimant/policy/incident fields, `status` (CHECK), `detection_mode` (model/demo), overall_severity, severity_reasons (JSON), ai_summary, `is_sample`, created_at, updated_at | AI always inserts *Pending Review* |
| `inspections` | `inspection_id` PK, `claim_id` FK (cascade), image_index, original_filename, stored_path, annotated_path, photo_view, image_sha256, sizes, inference_mode, model_name, device, inference_ms | one row per photo |
| `damage_detections` | `detection_id` PK, `inspection_id` FK, class_name, confidence (NULL in demo), x1..y2, relative_area, source, component(+basis), severity, severity_score, severity_reasons (JSON), low_confidence | |
| `cost_estimates` | `estimate_id` PK, `claim_id` FK, `detection_id` FK, component, damage_type, severity, action, repair/replacement/labour/paint costs, line_total, notes | one line per detection |
| `cost_summaries` | `claim_id` PK/FK, currency, subtotal, tax_rate, tax_amount, total, pricing_version | rate-card version is frozen per claim |
| `review_history` | `review_id` PK, `claim_id` FK, old_status, new_status, reviewer, notes, changed_at | audit trail |
| `reviewers` | `reviewer_id` PK, username (unique), display_name, password_hash, salt, iterations, role, is_active | PBKDF2-SHA256 |

Status transitions (enforced in `ClaimService.update_status`): Pending Review → Under Review / Approved / Rejected;
Under Review → Pending Review / Approved / Rejected; Approved or Rejected → Under Review (re-open). Approve/Reject
require notes and an authenticated `Reviewer`.

## 14. Testing instructions

```powershell
.venv\Scripts\python -m pytest -v
```

55 tests cover image validation (corrupt, truncated, disguised, oversized, tiny files), filename/path safety,
detection output format with **mocked inference**, empty results, COCO-model refusal, CPU fallback, preprocessing,
annotation, severity rules and escalation, component inference, cost calculations/consolidation/tax, claim IDs,
database insert/retrieve/search/filter/SQL-injection text, status updates and permissions, deletion confirmation,
password hashing/authentication, PDF generation, evaluation metrics (IoU, AP, confusion matrix), dataset
validation, and headless rendering of every Streamlit page (empty and populated database).

## 15. Screenshots
Add your own captures to `docs/screenshots/` and reference them here, for example:

| Page | File |
|---|---|
| Dashboard | `docs/screenshots/dashboard.png` |
| New inspection | `docs/screenshots/new_inspection.png` |
| Damage analysis | `docs/screenshots/damage_analysis.png` |
| Cost estimation | `docs/screenshots/cost_estimation.png` |
| Claim management | `docs/screenshots/claim_management.png` |
| PDF report | `docs/screenshots/pdf_report.png` |

Screenshots taken before a model is trained will show the **Demo mode** banner. Keep it visible so viewers can tell.

## 16. Limitations
* **No trained model is included.** Detection quality depends entirely on the dataset you train with.
* The detector finds damage **types**; components are **inferred heuristically** from the photo view and box position.
* Severity uses visual proxies (class, relative area). Area depends on camera distance; it is not a physical measurement.
* The same damage photographed from several angles is counted more than once.
* Prices in `configs/pricing.yaml` are illustrative sample numbers, not market or insurer rates.
* Hidden, structural or mechanical damage cannot be seen in exterior photos.
* Single-machine Streamlit app: no HTTPS, SSO, multi-tenant access control or rate limiting beyond a per-session
  login attempt limit. SQLite suits a single site, not high concurrency.
* `ultralytics` (used for YOLOv5u training/inference) is licensed under **AGPL-3.0**; check the licence before
  any commercial use.
* YOLOv5u (anchor-free head, ultralytics) differs slightly from the original anchor-based YOLOv5; both checkpoint
  types are supported for inference.

## 17. Future enhancements
* Train and publish an evaluated damage model; add **instance segmentation** (YOLOv5-seg) for pixel-accurate area.
* A vehicle **part-segmentation** model to replace heuristic component inference.
* Multi-view **de-duplication** of the same damage across photos.
* Learned severity / cost models calibrated against real assessor outcomes.
* Role-based access, SSO and HTTPS deployment (FastAPI back end + PostgreSQL).
* Fraud signals (EXIF consistency, duplicate-photo hashing across claims), VIN/registration OCR.
* Mobile capture app with guided photo angles.

---

### Project structure
```
app.py                      Streamlit entry point (navigation, theme, sidebar status)
config.py                   paths, limits, statuses, YAML loading, env overrides
app_pages/                  1_Dashboard … 6_Reports_Analytics (Streamlit pages)
configs/                    severity_rules.yaml, pricing.yaml
models/                     model_config.yaml (+ best.pt after training)
data/                       dataset.yaml, images/{train,val,test}, labels/{train,val,test}
assets/                     logo/, sample_images/ (synthetic illustrations + demo_annotations.json)
src/detection/              detector, preprocessing, annotation, training, evaluation
src/assessment/             damage_analysis, severity, cost_estimator
src/claims/                 claim_service, claim_id, auth
src/database/               connection, schema, repository
src/reporting/              pdf_generator, report_templates
src/ui/                     theme, components, state (Streamlit helpers)
src/utils/                  validators, image_utils, logger
scripts/                    train, validate, predict, initialize_db, create_reviewer,
                            seed_sample_data, generate_sample_assets
tests/                      pytest suite
docs/                       DATASET.md, TRAINING.md, PROJECT_EXPLANATION.md
storage/ (runtime)          claims.db, uploads/<claim_id>/ (original photos)
outputs/ (runtime)          annotated/<claim_id>/, reports/*.pdf, evaluation/, predictions/
```
