# Brain MRI Tumor Detection

This project applies an Ultralytics YOLO object-detection model to brain MRI
images. It draws bounding boxes around regions predicted to contain a tumor,
prints each detection's confidence and coordinates, saves annotated images, and
can evaluate the model on the validation split described by the dataset
manifest.

> **Research and educational use only.** This project is not a medical device
> and is not validated for clinical use. It must not be used to diagnose,
> exclude, or guide treatment for a brain tumor. Model outputs require
> independent review by qualified medical professionals.

## What the model does

- Loads the trained weights from [`mri_tumors.pt`](./mri_tumors.pt).
- Runs detection on supported images in `Imgs To Identify` with a confidence
  threshold of `0.25`.
- Predicts one class: `tumor`. Each detection includes a confidence score and a
  bounding box in image-pixel coordinates.
- Saves annotated prediction images under `runs/detect/predict/` (Ultralytics
  may create a numbered `predict*` directory on subsequent runs).
- Evaluates the weights on the `val` split from [`brain-tumor.ndjson`](./brain-tumor.ndjson)
  and prints precision, recall, mAP@0.50, and mAP@0.50–0.95.

The script's `SHOW_IMAGES` setting in
[`tumor_identification.py`](./tumor_identification.py) controls the optional
OpenCV display. It is `False` by default so evaluation can continue without
waiting for keypresses. Set it to `True` to open each annotated image and wait
for a keypress before continuing.

## Validation results

The repository includes validation plots in `runs/detect/val/`. The
precision–recall plot reports **99.2% mAP@0.50** for the tumor class. The
confidence plots report the following curve summaries:

| Metric | Saved validation plot summary | Interpretation |
|---|---:|---|
| mAP@0.50 | 99.2% | Average precision at an intersection-over-union threshold of 0.50. |
| Peak F1 | 96.4% at confidence 0.403 | The plotted confidence threshold where precision and recall have their best F1 balance. |
| Precision | 100.0% at confidence 0.802 | A high-threshold point on the precision-versus-confidence curve. |
| Recall | 99.5% at confidence 0.000 | A low-threshold point on the recall-versus-confidence curve. |
| mAP@0.50–0.95 | Not listed in the saved plots | The script prints this value when validation is run; no numeric value is reported here because it is not shown in the saved plot summaries. |

These are not all measurements at the same confidence threshold. In particular,
the inference script uses `conf=0.25`; do not interpret the separate curve
summaries as metrics measured at that threshold. The confidence plots help show
how changing the threshold trades off missed detections against false alarms.

For object detection, **precision** is the fraction of predicted boxes counted
as correct, and **recall** is the fraction of annotated boxes found by the
model. **F1** is their harmonic mean. **Average precision (AP)** summarizes
precision across recall levels; **mAP** averages AP across classes (there is
only one class here). The `@0.50` suffix means a predicted box is matched using
an intersection-over-union threshold of 0.50. The `@0.50–0.95` metric averages
over thresholds from 0.50 to 0.95 and is a stricter localization summary.

The dataset manifest contains **1,115 images**: **994 training** and **121
validation** images. The three images in `Imgs To Identify` are inference
examples, not an independent test set, and are not used to calculate the
validation metrics. The repository does not include a separate test split or
enough run metadata to establish broader clinical performance. The dataset
manifest also does not document whether images were split by patient, which is
important when interpreting validation results for medical images.

### Validation plots

<p align="center">
  <img src="./runs/detect/val/BoxPR_curve.svg" alt="Tumor-class precision-recall curve; reported mAP at 0.50 is 99.2%" width="440">
  <img src="./runs/detect/val/BoxF1_curve.svg" alt="Tumor-class F1 score versus confidence threshold; reported peak F1 is 96.4% at 0.403" width="440">
</p>

### Example predictions

The following is one saved model output. The rectangle and confidence label are
the detector's prediction, not a medical annotation or diagnosis.

<p align="center">
  <img src="./runs/detect/predict/bt_ex.jpg" alt="Example brain MRI with the model's predicted tumor bounding box" width="420">
</p>

Additional validation prediction examples are available in
[`runs/detect/val/`](./runs/detect/val/), including labeled and predicted
validation batches.

## Running the script

Run from the repository root so the relative paths to the weights and dataset
manifest resolve:

```bash
python tumor_identification.py
```

The runtime needs Python, `ultralytics`, and `opencv-python` (OpenCV is imported
by the script for the optional image display). Install missing packages in your
Python environment if needed:

```bash
python -m pip install ultralytics opencv-python
```

To run inference on other images, place them in `Imgs To Identify` or update
the input path in `tumor_identification.py`. The input must be an image or a
directory of images supported by Ultralytics.

## Project files

| Path | Purpose |
|---|---|
| `tumor_identification.py` | Inference, detection reporting, optional display, and validation. |
| `mri_tumors.pt` | Trained model weights. |
| `brain-tumor.ndjson` | Dataset metadata, annotations, and train/validation split labels. |
| `Imgs To Identify/` | Images used for the sample inference run. |
| `runs/detect/predict/` | Annotated inference outputs. |
| `runs/detect/val/` | Saved validation plots and visualizations. |

## Important limitations

- **Not suitable for clinical decisions.** A predicted box is not a diagnosis;
  false positives and false negatives are possible even when validation scores
  are high.
- **Limited evaluation evidence.** The available manifest has 121 validation
  images and no separate test split. A single validation result does not
  establish generalization to new patients, scanners, hospitals, or populations.
- **Positive-only annotations in the manifest.** The manifest's image entries
  contain tumor bounding boxes. The repository does not demonstrate evaluation
  on a representative set of normal/no-tumor scans, so false-alarm behavior on
  negative cases is not established.
- **Single-class localization only.** The model detects the `tumor` class; it
  does not classify tumor type, grade, malignancy, or clinical significance.
- **2D image input.** The script handles images individually. It does not
  process a full MRI volume or series, incorporate DICOM metadata, or combine
  information across slices.
- **Dataset and annotation limits.** Model performance depends on the training
  data and its bounding-box annotations. Dataset size, acquisition variety,
  annotation consistency, and possible train/validation overlap can affect
  reported scores; this repository does not provide an independent audit of
  those factors.
- **Threshold dependence.** Lower confidence thresholds tend to include more
  candidate detections, while higher thresholds can suppress real findings.
  The selected `0.25` threshold is an implementation setting, not a clinically
  validated operating point.
- **Incomplete reproducibility details.** The repository does not document the
  exact model architecture variant, training hyperparameters, software/hardware
  versions, or a full experiment log. Reproducing or comparing results requires
  recording those details alongside future runs.

## Dataset attribution

The manifest identifies the dataset as **Brain Tumor**, a brain MRI object
detection dataset created by Ultralytics. See the
[Ultralytics Brain Tumor dataset documentation](https://docs.ultralytics.com/datasets/detect/brain-tumor/)
for dataset context and usage information.