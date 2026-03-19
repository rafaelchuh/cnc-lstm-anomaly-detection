# CNC Tool Wear Detection with LSTM

Predicting CNC cutting tool condition (worn vs unworn) from multi-channel sensor time series using a PyTorch LSTM classifier.

Built as part of an MSc Artificial Intelligence thesis project at Częstochowa University of Technology, combining hands-on CNC machining experience with deep learning.

---

## Problem

In traditional CNC manufacturing, tool wear is detected visually or by sound — a reactive approach that risks part quality and unplanned downtime.

This project demonstrates how an LSTM network trained on sensor time series can predict tool condition *before* failure occurs, enabling predictive maintenance.

---

## Approach

```
Raw sensor data (vibration, temperature, current, rpm)
    └─ Sliding window (10 time steps)
    └─ Train/test split (time-ordered, no data leakage)
    └─ Standardisation (train statistics only)
    └─ LSTM classifier
    └─ Worn / Unworn prediction
```

---

## Results (simulated dataset)

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~95%   |
| Precision | ~95%   |
| Recall    | ~95%   |
| F1 Score  | ~95%   |

---

## Project structure

```
cnc-lstm-anomaly-detection/
├── notebooks/
│   ├── 01_pytorch_basics.ipynb        PyTorch tensors and autograd
│   ├── 02_neural_network_basics.ipynb nn.Module and training loop
│   ├── 03_timeseries_split.ipynb      Why time series cannot be randomly split
│   ├── 04_data_pipeline.ipynb         Normalisation and DataLoader
│   ├── 05_lstm_intro.ipynb            LSTM structure and first classifier
│   ├── 06_model_tuning.ipynb          Hyperparameter search and Early Stopping
│   └── 07_full_project.ipynb          End-to-end integration
├── src/
│   └── train.py                       Training script with CLI arguments
├── models/
│   └── best_model.pth                 Saved after training
├── README.md
└── requirements.txt
```

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Train with default settings
python src/train.py

# Custom hyperparameters
python src/train.py --hidden_size 64 --window_size 20 --epochs 100
```

---

## Key design decisions

**No random train/test split.**
Time series data has temporal dependencies. Random splitting causes data leakage — the model sees future data during training, producing inflated test scores that do not reflect real-world performance. All splits are strictly time-ordered.

**Standardisation uses training statistics only.**
The test set simulates unseen future data. Using its statistics during normalisation would leak information about the future distribution into training.

**Early Stopping saves the best checkpoint.**
Training stops automatically when validation loss stops improving, preventing overfitting and saving the best model weights.

---

## Tech stack

- Python 3.9
- PyTorch 2.x
- NumPy
- Matplotlib

---

## Background

The author worked as a CNC machine operator in Singapore before pursuing an MSc in Artificial Intelligence. This project bridges both backgrounds: the sensor channels and failure modes reflect real machining knowledge; the LSTM architecture and training pipeline reflect the AI curriculum.

---

## Next steps

- Replace simulated data with a public CNC sensor dataset (e.g. UC Berkeley CNC Machining Dataset)
- Add real-time inference pipeline
- Explore Transformer-based alternatives to LSTM

---

## Contact

Rafael — github.com/rafaelchuh
