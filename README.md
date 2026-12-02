# AI-Powered Bone Fracture Detection

A deep learning-based computer vision application for detecting and classifying potential bone fractures in X-ray and MRI images using YOLOv8s. The trained model is integrated into a Flask web application that visualizes predictions and generates downloadable analysis reports.

## Demo

![Bone fracture detection web interface](docs/demo.png)

## Features

- Detection and classification of multiple regions within a single image
- Bounding boxes and confidence scores for individual predictions
- Drag-and-drop image upload and image preview
- Interactive visualization of detection results
- Note entry, PDF report export and printing
- Command-line inference and a separate model training script

## Technologies

- Python 3.11
- YOLOv8s (Ultralytics)
- PyTorch and Torchvision
- OpenCV
- Flask
- HTML, CSS and JavaScript
- Bootstrap and html2pdf.js

## Dataset

The model was trained using the Human Bone Fractures Multi-modal Image Dataset (HBFMID), which is publicly available on Mendeley Data.

- **Dataset source:** [HBFMID — Shahnaj Parvin (2024), Mendeley Data, Version 1](https://doi.org/10.17632/xwfs6xbk47.1)
- **Dataset license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The dataset contains 641 original X-ray and MRI images. After augmentation of the training split, the dataset contains 1,539 images.

| Split | Original images | After augmentation |
|---|---:|---:|
| Training | 449 | 1,347 |
| Validation | 128 | 128 |
| Test | 64 | 64 |
| Total | 641 | 1,539 |

Images are annotated in YOLO object detection format, which specifies the class and normalized bounding box coordinates for each labeled region. The image and annotation files are not distributed with this repository.

The model supports the following ten classes:

| ID | Class |
|---:|---|
| 0 | Comminuted |
| 1 | Greenstick |
| 2 | Healthy |
| 3 | Linear |
| 4 | Oblique Displaced |
| 5 | Oblique |
| 6 | Segmental |
| 7 | Spiral |
| 8 | Transverse Displaced |
| 9 | Transverse |

## Model Training

Transfer learning was applied by fine-tuning a pretrained YOLOv8s model on the annotated dataset. The best-performing checkpoint on the validation set was saved as `best.pt` and is used for inference.

| Training setting | Value |
|---|---|
| Model | YOLOv8s |
| Task | Object detection |
| Epochs | 30 |
| Batch size | 8 |
| Image size | 640 × 640 |
| Early stopping patience | 10 |
| Optimizer | Automatic |
| Training device | GPU |
| Random seed | 0 |

## Model Evaluation

The following results were obtained on the validation split. Approximate values are read from the saved training plots.

| Metric | Result |
|---|---:|
| Precision | ~92% |
| Recall | ~88% |
| mAP@50 | 92.1% |
| mAP@50–95 | ~49% |
| Peak mean F1 score | 0.90 |

### Training Curves

![Training and validation metrics](docs/results.png)

### Precision–Recall Curve

![Precision–recall curve](docs/BoxPR_curve.png)

### Confusion Matrix

![Normalized confusion matrix](docs/confusion_matrix_normalized.png)

The model achieved promising validation results, but class imbalance, limited samples in certain categories, and lower performance under stricter localization criteria remain important limitations. These metrics do not establish clinical accuracy or independent test performance.

## Project Structure

```text
KemikKirikProjesi/
├── dataset/
│   └── data.yaml
├── docs/
│   ├── demo.png
│   ├── results.png
│   ├── BoxPR_curve.png
│   └── confusion_matrix_normalized.png
├── web_app/
│   ├── static/
│   │   └── logo.jpg
│   ├── templates/
│   │   └── index.html
│   └── app.py
├── best.pt
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## Installation

Open a terminal in the project root. Python 3.11 is recommended.

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```cmd
venv\Scripts\activate
```

Or on macOS/Linux:

```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a compatible PyTorch build for your hardware using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Usage

### Web Application

The trained `best.pt` file must be present in the project root. No dataset download or retraining is required for inference.

```bash
cd web_app
python app.py
```

Open `http://127.0.0.1:5000` in your browser, upload a JPG or PNG image and start the analysis. The application displays the annotated image and individual detections. The report can be printed or exported as a PDF.

### Command-Line Inference

From the project root, run:

```bash
python predict.py
```

Enter the path to an image when prompted. The annotated result will be displayed and saved as `test_sonucu.jpg`.

### Retraining

Obtain the dataset separately and place its images and corresponding YOLO labels in the `dataset/train`, `dataset/valid` and `dataset/test` directories. Check the paths and class definitions in `dataset/data.yaml`, then run from the project root:

```bash
python train.py
```

Training outputs are saved under `runs/detect/bone_fracture_v1/`. To use a newly trained model, copy its `weights/best.pt` checkpoint to the project root.

## Disclaimer

This project is an educational prototype. It is not clinically validated and must not be used as a substitute for professional medical diagnosis. Model confidence scores are not probabilities of clinical correctness, and an absence of detections does not rule out a fracture.

## Author

Hilal Şaman
