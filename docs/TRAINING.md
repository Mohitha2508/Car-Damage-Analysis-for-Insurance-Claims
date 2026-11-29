# Training and evaluating the damage detector

## Option A — ultralytics YOLOv5u (recommended, Windows-friendly)

```powershell
# 1. check the dataset
.venv\Scripts\python scripts\train.py --check-only

# 2. fine-tune from COCO-pretrained YOLOv5s (yolov5su.pt is downloaded once by ultralytics)
.venv\Scripts\python scripts\train.py --weights yolov5su.pt --epochs 100 --imgsz 640 --batch 16 --name damage_v1 --export

#    other sizes: yolov5nu.pt (fastest) … yolov5xu.pt (largest)
#    from scratch (no download, needs much more data):  --weights yolov5su.yaml --epochs 300
```

Outputs in `runs/train/damage_v1/`:
* `weights/best.pt`, `weights/last.pt`
* `results.csv` (per-epoch losses and validation metrics) and `training_curves.png` (loss/metric plots)
* ultralytics plots: `confusion_matrix.png`, `PR_curve.png`, `F1_curve.png`, label statistics
* `training_info.json`: dataset counts, settings and the **final metrics read from results.csv**

`--export` copies `best.pt` and `training_info.json` into `models/`; restart the app (or edit `model_config.yaml`)
and the sidebar switches from **Demo mode** to **Model loaded**.

### Evaluation

```powershell
.venv\Scripts\python scripts\validate.py --weights models\best.pt --split test
.venv\Scripts\python scripts\validate.py --weights models\best.pt --split test --engine custom --conf 0.25
```

| Metric | Meaning |
|---|---|
| Precision | fraction of predicted boxes that match a ground-truth box of the same class (IoU ≥ 0.5) |
| Recall | fraction of ground-truth boxes that were found |
| mAP@0.5 | mean over classes of average precision at IoU 0.5 |
| mAP@0.5:0.95 | AP averaged over IoU thresholds 0.50, 0.55 … 0.95 (COCO metric, stricter localisation) |
| Confusion matrix | predicted vs true class including a *background* row/column (missed boxes and false alarms) |

The `custom` engine uses `src/detection/evaluation.py` (COCO-style 101-point AP; P/R at the given confidence) and
saves `metrics.json` and `confusion_matrix.png` under `outputs/evaluation/`. Report the numbers you obtain on the
**test** split, together with the dataset size and source.

### Hardware notes (RTX 4060 Laptop, 8 GB)
* `--batch 16` at 640 px fits for `yolov5su`/`yolov5mu`; use `--batch 8` for `yolov5lu`.
* If you hit CUDA out-of-memory, lower `--batch` or `--imgsz`.
* `--workers 4` is a good default on Windows; set `--workers 0` if data-loader processes cause issues.
* Mixed precision (AMP) is on by default. Ultralytics' AMP self-check may try to download a small reference model;
  pass `--no-amp` if training must not touch the network.

## Option B — classic YOLOv5 repository (anchor-based)

```powershell
git clone https://github.com/ultralytics/yolov5 D:\yolov5
cd D:\yolov5
& "D:\Car Damage Analysis\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& "D:\Car Damage Analysis\.venv\Scripts\python.exe" train.py --img 640 --batch 16 --epochs 100 --data "D:\Car Damage Analysis\data\dataset.yaml" --weights yolov5s.pt
```

Copy `runs/train/exp/weights/best.pt` to `models/best.pt` and set in `models/model_config.yaml`:

```yaml
backend: yolov5_hub
yolov5_repo_dir: D:/yolov5     # local clone, so no code is fetched at runtime
```

(The classic repository resolves the relative `path:` in `dataset.yaml` differently; if it cannot find images, set
`path:` to the absolute dataset folder.)

## Pipeline verification performed during development
The training → weights → app-inference path was exercised end-to-end on the development machine (RTX 4060,
CUDA 12.6) with a **2-epoch run on 5 synthetic illustrations**, purely to confirm the code works. That run's
metrics were 0.0 (as expected for such a run). Its weights were discarded and are **not** included.
