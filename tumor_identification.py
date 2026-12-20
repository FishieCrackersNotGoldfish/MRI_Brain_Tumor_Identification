from ultralytics import YOLO
import cv2

SHOW_IMAGES = False

# 1. Load the trained model
model = YOLO("mri_tumors.pt")

# 2. Run inference on every supported image in the folder
results = model.predict("Imgs To Identify", conf=0.25, save=True)  # save=True writes annotated images to runs/detect/predict*/

for r in results:
    print(f"\nDetections in {r.path}: {len(r.boxes)}")
    for box in r.boxes:
        cls_id = int(box.cls)
        label = model.names[cls_id]
        conf = float(box.conf)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        print(f"  {label}: conf={conf:.2f}, box=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")

    if SHOW_IMAGES:
        # Press any key to advance to the next annotated image.
        cv2.imshow("Prediction", r.plot())
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# 3. Evaluate the model on the dataset to get metrics
metrics = model.val(data="brain-tumor.ndjson", split="val")

print("\n=== Model metrics ===")
print(f"Precision:     {metrics.box.mp:.3f}")
print(f"Recall:        {metrics.box.mr:.3f}")
print(f"mAP@0.50:      {metrics.box.map50:.3f}")
print(f"mAP@0.50-0.95: {metrics.box.map:.3f}")

# Per-class breakdown
for i, name in model.names.items():
    if i < len(metrics.box.maps):
        print(f"  {name}: mAP@0.50-0.95 = {metrics.box.maps[i]:.3f}")