
# Predicting Social Media’s Impact on Mental Health using Machine Learning

## Overview

This project aims to detect mental health risks associated with social media use by classifying users according to their **Addiction Level** and **Productivity Loss**. We implement and compare several machine learning models—including traditional methods (SVM, Decision Tree, KNN) and deep learning architectures (FCNet, LSTM)—on the **Time-Wasters on Social Media** dataset from Kaggle.

This work is motivated by the increasing impact of social media on mental health, and contributes to the development of AI-powered digital well-being tools.

---

## Project Structure

| File/Folder           | Description                                                                 |
|-----------------------|-----------------------------------------------------------------------------|
| `preprocess.py`       | Preprocesses and splits the dataset into train/test sets, for both PyTorch and sklearn. |
| `run_pytorch.py`      | Trains deep learning models (FCNet, LSTM, SVM) using PyTorch. Includes cross-validation. |
| `run_sklearn.py`      | Trains traditional ML models (SVM, Decision Tree, KNN) using scikit-learn.    |
| `plot.py`            | Utility functions for visualizing confusion matrix, loss curves, and AUC plots.     |
| `requirements.txt`    | All necessary Python packages (see below).                                 |

---

## How to Run

This project requires **Python 3.8+** and should be run in a **Linux environment**.

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run PyTorch Models (FCNet, LSTM, SVM)

```bash
python run_pytorch.py
```

### 3. Run Traditional Models (SVM, Decision Tree, KNN)

```bash
python run_sklearn.py
```

---

## Dataset

- **Source**: [Time-Wasters on Social Media - Kaggle](https://www.kaggle.com/datasets/stanleyguinn/time-wasters-on-social-media)
- **Labels**:
  - `Addiction Level` (0–7)
  - `Productivity Loss` (0–8, normalized from 1–9)
- **Format**: CSV with mixed numerical, categorical, and self-reported features
- **Preprocessing**: Normalization + One-hot Encoding

---

## Models Implemented

| Model Name     | Framework | Description |
|----------------|-----------|-------------|
| FCNet          | PyTorch   | Fully connected network with ReLU layers |
| LSTM           | PyTorch   | Sequence model for user behavior patterns |
| SVM-Torch      | PyTorch   | Linear classifier with hinge loss |
| SVM-Sklearn    | Sklearn   | C-Support Vector Machine |
| Decision Tree  | Sklearn   | Interpretable tree classifier |
| KNN            | Sklearn   | Memory-based neighbor classifier |

Each model uses 5-fold（or customized by users）cross-validation to select hyperparameters.

---

## Evaluation Metrics

- **Accuracy** and **F1-score** for classification performance
- **Testing time** for runtime efficiency
- **Confusion matrices** and optional **AUC plots**
- Best model: `LSTM on Addiction Level` → 91.00% accuracy, 0.8591 F1-score

---

## Notes

- This implementation was tested on Linux (Ubuntu 22.04).
- All models are lightweight and can run on CPU.
- The dataset is clean with no missing values.
- Code is modular and each script is independently executable.

---

## Authors

Zhanbo Tan, Dejia Zhu, Yikai Li, Shijian Tang, Zixin Ye  
University of Michigan – EECS 486: Information Retrieval & Web Search

---

## License

This project is for educational purposes only. Refer to dataset license on Kaggle.
