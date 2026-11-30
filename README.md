# Aerial Object Classification & Detection (Bird vs. Drone)

Deep learning computer vision solution that classifies aerial imagery into **Bird** or **Drone** using a Custom CNN and Transfer Learning (**MobileNetV2**, **EfficientNetB0**), performs real-time bounding-box localization with **YOLOv8n**, and deploys both capabilities in an interactive **Streamlit** web application.

## Business Use Cases
- **Airport Bird-Strike Prevention:** Monitor runway zones for avian activity.
- **Security & Defense Surveillance:** Detect unauthorized drones in restricted airspace.
- **Wildlife & Environmental Monitoring:** Track bird populations near wind farms without drone misclassification.

## Dataset Summary
- **Classification Dataset (`classification_dataset`):** RGB images split into Train (1,414 Bird / 1,248 Drone), Validation (217 Bird / 225 Drone), and Test (121 Bird / 94 Drone).
- **Object Detection Dataset (`object_detection_Dataset`):** 3,400 YOLOv8-annotated images split into Train (2,728), Validation (448), and Test (224).

## Model Comparison Report (Held-Out Test Set)

| Model | Task | Test Accuracy | Precision | Recall | F1-Score | Training Time | Model Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetB0 (Fine-Tuned)** | Classification | **98.14%** | 0.9787 | **0.9787** | **0.9787** | 13.30 min | 27.61 MB |
| **MobileNetV2 (Fine-Tuned)** | Classification | 97.67% | **1.0000** | 0.9468 | 0.9727 | 8.57 min | 20.74 MB |
| **Custom CNN** | Classification | 88.37% | 0.8966 | 0.8298 | 0.8619 | 38.65 min | 4.93 MB |

- **Object Detection (`YOLOv8n` at `416x416`):** **80.64% mAP@50** (84.5% Bird, 76.8% Drone) | **51.29% mAP@50-95** | **80.20% Precision** | **77.34% Recall**.

## Project Structure
```text
aerial-object-classification/
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ best_classifier.keras      # Fine-tuned EfficientNetB0 (98.14% accuracy)
â”‚   â”œâ”€â”€ efficientnetb0_best.keras
â”‚   â”œâ”€â”€ mobilenetv2_best.keras
â”‚   â”œâ”€â”€ custom_cnn_best.keras
â”‚   â””â”€â”€ yolov8_best.pt             # Fine-tuned YOLOv8n detection weights
â”œâ”€â”€ notebooks/
â”‚   â”œâ”€â”€ 01_eda_and_preprocessing.ipynb
â”‚   â”œâ”€â”€ 02_custom_cnn.ipynb
â”‚   â”œâ”€â”€ 03_transfer_learning.ipynb
â”‚   â””â”€â”€ 04_yolov8_detection.ipynb
â”œâ”€â”€ app.py                         # Streamlit web application
â”œâ”€â”€ data.yaml                      # YOLOv8 dataset configuration
â”œâ”€â”€ requirements.txt
â””â”€â”€ README.md

## Demo Video
- [Watch Project & Streamlit Demo Video](https://drive.google.com/file/d/1FT35rIlL57byWBVKDqbJKthoS392Vb7s/view?usp=sharing)

