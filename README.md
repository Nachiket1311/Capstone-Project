# Face Recognition Attendance System (Capstone)
 
This repository compares three face-recognition pipelines for attendance:

1. mtcnn - waveatom
2. yunet
3. yunet+waveatom

The project includes:
- Automatic registration for all models
- Streamlit frontends for each model
- Unified evaluation scripts for performance metrics
- Dataset1 full-image evaluation reports

## Project Structure

- Codes/
  - auto_register_dataset1_all_models.py
  - evaluate_dataset1_all_images_metrics.py
  - evaluate_individual_model.py
  - test_all_models_metrics.py
  - test_all_models_metrics_fast.py
  - test_image_recognition.py
  - test_registered_images_details.py
  - test_unregistered_images.py
  - dataset1_all_images_metrics.csv
  - dataset1_all_images_metrics.json
  - mtcnn - waveatom/
  - yunet/
  - yunet+waveatom/

## Model Comparison (Current Results)

Source: Codes/dataset1_all_images_metrics.csv

| Model | Test Accuracy | Test F1 | EER (lower is better) | AU ROC | AU PR | CMC Rank-1 |
|---|---:|---:|---:|---:|---:|---:|
| mtcnn-waveatom | 0.4701 | 0.4917 | 0.5564 | 0.5153 | 0.7204 | 0.5157 |
| yunet | 0.8774 | 0.8807 | 0.1693 | 0.9358 | 0.9588 | 0.9403 |
| yunet+waveatom | 0.8836 | 0.8865 | 0.1677 | 0.9333 | 0.9573 | 0.9371 |

## Which Model Is Best?

Overall best for recognition quality: **yunet+waveatom**

Why:
- Highest testing accuracy
- Highest testing F1
- Lowest EER

Note:
- **yunet** is also very strong and slightly better in AU ROC / AU PR / Rank-1 in this run.
- For most attendance use-cases, **yunet+waveatom** is the recommended default because of better final classification accuracy and F1.

## Setup

Use Python 3.10+ (recommended).

```bash
pip install numpy opencv-python pandas matplotlib seaborn scikit-learn streamlit torch torchvision facenet-pytorch faiss-cpu
```

If you face issues with FAISS on Windows, try:

```bash
pip install faiss-cpu --no-cache-dir
```

## How To Run All Models (Registration)

From repository root:

```bash
cd Codes
python auto_register_dataset1_all_models.py
```

This runs:
- yunet/auto_register_dataset1.py
- mtcnn - waveatom/auto_register_dataset1.py
- yunet+waveatom/auto_register_dataset1.py

## How To Run Frontend (All Modes)

Each model has a Streamlit app with these modes in sidebar:
- Register User
- Delete User
- Modify User
- Live Camera
- Test Video

### 1) yunet frontend

```bash
cd Codes/yunet/frontend
streamlit run app.py --server.port 8501
```

### 2) mtcnn - waveatom frontend

```bash
cd "Codes/mtcnn - waveatom/frontend"
streamlit run app.py --server.port 8502
```

### 3) yunet+waveatom frontend

```bash
cd "Codes/yunet+waveatom/frontend"
streamlit run app.py --server.port 8503
```

Open in browser:
- http://localhost:8501
- http://localhost:8502
- http://localhost:8503

You can run one model at a time (simpler) or all three with different ports.

## How To Get Performance Metrics

### A) Full dataset1 metrics for all models (recommended)

```bash
cd Codes
python evaluate_dataset1_all_images_metrics.py --dataset dataset1 --models all
```

Outputs:
- dataset1_all_images_metrics.json
- dataset1_all_images_metrics.csv
- metrics_plots_dataset1/

### B) Comprehensive comparison report

```bash
cd Codes
python test_all_models_metrics.py
```

Outputs:
- model_metrics_comparison.csv
- model_metrics_detailed.json

### C) Fast comparison (sampled, quicker)

```bash
cd Codes
python test_all_models_metrics_fast.py
```

Outputs:
- model_metrics_comparison.csv
- model_metrics_detailed.json

### D) Interactive single-model detailed evaluation

```bash
cd Codes
python evaluate_individual_model.py
```

Then choose model and parameters from prompts.

## Validation / Utility Scripts

```bash
cd Codes
python test_image_recognition.py
python test_registered_images_details.py
python test_unregistered_images.py
```

## Upload To GitHub

From repository root:

```bash
git init
git add .
git commit -m "Initial commit: capstone face recognition comparison"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

## Notes

- Keep model folders and relative structure unchanged; scripts rely on those paths.
- If camera does not open in Streamlit, close other apps using webcam and retry.
- If torch/facenet downloads weights on first run, wait for completion.
