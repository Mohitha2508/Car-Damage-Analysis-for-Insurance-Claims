# Project explanation — for demonstrations and technical interviews

## 30-second pitch
"AutoAssess AI is a vehicle-damage inspection assistant for motor-insurance claims. A surveyor uploads photos;
a YOLOv5 detector localises damage such as dents, scratches and broken glass; a rule engine turns each detection
into an explainable preliminary severity and a cost estimate from a configurable rate card; and the claim goes into
a human review queue with an audit trail and a PDF report. The AI never decides a claim; an authenticated reviewer does."

## How a request flows (walk-through for the demo)
1. **New Inspection** — form data is cleaned and validated (`validators.py`); each photo is decoded by Pillow to
   prove it is a real JPEG/PNG (not just a renamed file), size-limited and stored under a random name.
2. **Preprocessing** — EXIF rotation, RGB conversion, downscale to a working size (bounded memory).
3. **Detection** — `DamageDetector` (loaded once with `st.cache_resource`) runs YOLOv5 on GPU if
   `torch.cuda.is_available()`, otherwise CPU, under `torch.inference_mode()`. Output: class, box, confidence.
4. **Analysis** — component inferred from damage type + photo view + box position; severity from class base score +
   relative-area band + safety component, with class floors; confidence only raises a "verify" flag.
5. **Cost** — repair or replace per damage-type rules, labour hours × rate, paint once per component, tax.
6. **Persistence** — one SQLite transaction writes vehicle, claim, inspections, detections, cost lines, summary and
   the first review-history entry. Any failure rolls back and deletes the files written so far.
7. **Review** — reviewer signs in (PBKDF2 hash check), changes status with notes; every change is logged.
8. **Report** — ReportLab assembles a branded PDF with photos, tables, reasoning and disclaimers.

## Design decisions worth explaining
| Decision | Why |
|---|---|
| Demo mode instead of a generic model | A COCO model detects "car", not "dent". Using it would fabricate results, so the code refuses COCO-like checkpoints and simulates clearly labelled boxes instead. |
| Confidence ≠ severity | Confidence measures how sure the model is that damage exists, not how bad it is. Mixing them is a common conceptual error. |
| Rules in YAML | Assessors and business users can tune severity bands and prices without code changes; versions are stored with each claim. |
| Explanations everywhere | Every severity lists its contributing factors, which builds trust and makes review faster. |
| Human-in-the-loop enforced in the service layer | `update_status` requires a `Reviewer` object that only `authenticate()` produces; the UI cannot bypass it. |
| Normalised schema + JSON for reason lists | Relational integrity (FKs, CHECK constraints, cascades) for core data; JSON only for free-form explanation lists. |
| Originals never modified | Evidence integrity: annotated images are separate files; SHA-256 of each original is stored. |
| Localhost binding, no telemetry | Vehicle photos and registration numbers are personal data. |

## Likely interview questions
* **Why YOLOv5?** Mature, fast single-stage detector with good accuracy/speed trade-off, easy transfer learning, and it
  runs in real time on a laptop GPU. YOLOv5u (ultralytics) adds an anchor-free head; classic checkpoints are also supported.
* **How do you measure the model?** Precision, recall, mAP@0.5 and mAP@0.5:0.95 on a held-out test split that is
  split by vehicle to avoid leakage, plus a confusion matrix to see which damage types are confused.
* **What is IoU / NMS?** IoU = overlap ÷ union of two boxes; NMS removes lower-confidence boxes that overlap a
  higher-confidence box above the IoU threshold.
* **How would you get pixel-accurate severity?** Instance segmentation (YOLOv5-seg / Mask R-CNN) for damage area plus a
  part-segmentation model to know which panel, and calibrate against real assessor outcomes.
* **How is it secured?** Parameterised SQL, content-based upload validation, path-traversal guards, hashed passwords,
  login throttling, no external calls; production would add HTTPS, SSO, RBAC and a server database.
* **What are the limitations?** See README §16. Be upfront that the shipped system has no trained weights and that
  severity/cost are preliminary heuristics.

## What is real vs. illustrative in this repository
| Real, working code | Illustrative / requires your input |
|---|---|
| Detection integration, training/evaluation pipeline, metrics, severity & cost engines, database, auth, PDF, UI, tests | Model weights and dataset (you train them), rate-card prices, synthetic sample images and **SAMPLE** records (demo-mode) |
