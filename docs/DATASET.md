# Dataset preparation

This project ships the dataset **structure** only. No images, labels, dataset sizes or metrics are included or
claimed. Assemble a dataset you are legally allowed to use, then validate it with `scripts/train.py --check-only`.

## 1. Choose a legally usable source
Check the licence of **every** source yourself, because terms change and differ between datasets.

| Source type | What to check |
|---|---|
| Public datasets on Roboflow Universe, Kaggle, Hugging Face, Zenodo | The stated licence (e.g. CC BY 4.0 allows reuse with attribution; "research only" or unspecified licences may not suit your use). Keep attribution in your report. |
| Academic research datasets (e.g. CarDD, a published car-damage detection benchmark) | Usually require accepting terms or an application form, and are often **non-commercial / research-only**. Follow the authors' instructions. |
| Your own photographs | Take photos with the vehicle owner's consent; blur number plates and faces if you will publish them. |
| Web-scraped images | Generally **not** acceptable without permission; avoid. |

Record each source, its licence and the number of images you actually used in your project report.

## 2. Classes
The default class order (must match label ids) is defined in `data/dataset.yaml` and `models/model_config.yaml`:

| id | class | id | class |
|---|---|---|---|
| 0 | Scratch | 4 | Broken Glass |
| 1 | Dent | 5 | Bumper Damage |
| 2 | Crack | 6 | Paint Damage |
| 3 | Broken Headlight | 7 | Collision Damage |

If a source uses different names (e.g. `glass shatter`, `lamp broken`), either remap the ids when converting labels,
or keep the source's names and add them to `class_aliases` in `models/model_config.yaml`. Classes you cannot map
(e.g. `tire flat`) can be dropped, or added as a new class to **both** YAML files (and optionally to
`configs/severity_rules.yaml` and `configs/pricing.yaml`).

## 3. Annotation format (YOLO)
One `.txt` per image with the same stem, one line per box:

```
<class_id> <x_center> <y_center> <width> <height>
```
All four coordinates are normalised to 0–1 by the image width/height. Images with no damage get an **empty**
`.txt` file. These background images help reduce false positives.

Tools that export YOLO format: **CVAT**, **Label Studio**, **Roboflow**. Annotate tightly around the visible damage;
be consistent about whether many small scratches are one box or several.

## 4. Directory layout and split

```
data/
  dataset.yaml
  images/train/  images/val/  images/test/
  labels/train/  labels/val/  labels/test/
```

* A common split is ~70 % train / 20 % val / 10 % test. Split **by vehicle or incident**, not by photo, so near-identical
  photos of the same car never land in both train and test (otherwise test metrics are inflated).
* Keep the test split untouched until final evaluation.

## 5. Validate

```powershell
.venv\Scripts\python scripts\train.py --check-only
```
Prints, per split: image count, missing label files, background images, invalid label lines and instances per
class, all computed from your files. Fix every reported error before training.
