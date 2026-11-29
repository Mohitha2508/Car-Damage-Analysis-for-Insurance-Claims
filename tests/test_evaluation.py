import numpy as np
import pytest

from src.detection.evaluation import box_iou, compute_ap, evaluate_detections, load_yolo_labels, plot_confusion_matrix
from src.detection.training import validate_dataset

NAMES = ["Scratch", "Dent"]


def test_box_iou():
    iou = box_iou(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]))
    assert iou[0, 0] == pytest.approx(1.0) and iou[0, 1] == pytest.approx(1 / 3) and iou[0, 2] == 0


def test_perfect_predictions_score_one():
    gt = [np.array([[0, 0, 0, 10, 10], [1, 50, 50, 80, 90]])]
    pred = [np.array([[0, 0, 10, 10, 0.9, 0], [50, 50, 80, 90, 0.8, 1]])]
    r = evaluate_detections(pred, gt, NAMES)
    assert r.precision == pytest.approx(1) and r.recall == pytest.approx(1)
    assert r.map50 == pytest.approx(1) and r.map50_95 == pytest.approx(1)
    assert r.confusion_matrix[0][0] == 1 and r.confusion_matrix[1][1] == 1


def test_false_positive_and_missed_detection():
    gt = [np.array([[0, 0, 0, 10, 10]]), np.zeros((0, 5))]
    pred = [np.zeros((0, 6)), np.array([[0, 0, 10, 10, 0.9, 1]])]
    r = evaluate_detections(pred, gt, NAMES)
    assert r.recall == 0 and r.map50 == 0
    cm = np.array(r.confusion_matrix)
    assert cm[2, 0] == 1  # missed scratch -> background row
    assert cm[1, 2] == 1  # dent predicted on background


def test_wrong_class_is_not_a_true_positive():
    gt = [np.array([[0, 0, 0, 10, 10]])]
    pred = [np.array([[0, 0, 10, 10, 0.9, 1]])]
    r = evaluate_detections(pred, gt, NAMES)
    assert r.map50 == 0 and r.confusion_matrix[1][0] == 1


def test_compute_ap_monotone():
    assert compute_ap(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(1.0)
    assert 0 < compute_ap(np.array([0.5]), np.array([1.0])) < 1


def test_label_loading_and_plot(tmp_path):
    lbl = tmp_path / "a.txt"
    lbl.write_text("1 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    arr = load_yolo_labels(lbl, 100, 200)
    assert arr.tolist() == [[1, 40, 60, 60, 140]]
    out = plot_confusion_matrix([[1, 0, 0], [0, 2, 1], [1, 0, 0]], NAMES, tmp_path / "cm.png")
    assert out.is_file() and out.stat().st_size > 1000


def test_dataset_validation_reports_real_counts(tmp_path):
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    from tests.conftest import make_image_bytes

    (tmp_path / "images/train/x.jpg").write_bytes(make_image_bytes())
    (tmp_path / "labels/train/x.txt").write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n9 0.5 0.5 0.1 0.1\n")
    (tmp_path / "images/val/y.jpg").write_bytes(make_image_bytes())
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("path: .\ntrain: images/train\nval: images/val\nnames: {0: Scratch, 1: Dent}\n")
    report = validate_dataset(yaml_path)
    assert report["splits"]["train"]["images"] == 1
    assert report["splits"]["train"]["instances_per_class"] == {"Scratch": 1, "Dent": 1}
    assert report["splits"]["train"]["invalid_label_lines"]  # class 9 out of range
    assert report["splits"]["val"]["missing_labels"] == 1
    assert not report["ok"]
