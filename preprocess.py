import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset

"""
preprocess.py

This module handles dataset preprocessing for machine learning.
It includes:
- CSV loading
- one-hot encoding for categorical features
- standardization of numeric values
- label shifting
- torch TensorDataset conversion
"""

def preprocess():
   """
    Load and preprocess the dataset from 'dataset.csv'.

    Steps:
    - Select features and target column
    - One-hot encode categorical variables
    - Normalize numerical features using StandardScaler
    - Split into 80% training and 20% testing data

    Returns:
        X_train (np.ndarray): Scaled and encoded training features
        X_test (np.ndarray): Scaled and encoded testing features
        y_train (np.ndarray): Training labels (int)
        y_test (np.ndarray): Testing labels (int)
    """
    # Load dataset from CSV
    df = pd.read_csv("dataset.csv")

    # Define input features
    x_columns = [
        "Age", "Gender", "Location", "Income", "Debt", "Owns Property", "Profession", "Demographics", 
        "Platform", "Total Time Spent", "Number of Sessions", "Video Category", "Video Length", "Engagement", 
        "Importance Score", "Time Spent On Video", "Number of Videos Watched", "Scroll Rate", "Frequency", 
        "Satisfaction", "Watch Reason", "DeviceType", "OS", "Watch Time", "Self Control", 
        "CurrentActivity", "ConnectionType"
    ]
    # Choose the target label (uncomment the one you need)
    y_column = "ProductivityLoss"
    # y_column = "Addiction Level"

    # Extract features (X) and labels (y)
    X = df[x_columns]
    if y_column == "ProductivityLoss":
        # Remap labels from [1–9] to [0–8]
        y = df[y_column].values - 1  # -1 to let y range from 0 to 8
    else:
        y = df[y_column].values

    # One-hot encode categorical features
    X = pd.get_dummies(X, drop_first=True)

    # Split into train/test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Normalize numerical values
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, y_column


def preprocess_torch(): 
    """
    Preprocess data and convert it to PyTorch TensorDatasets.

    Returns:
        train_set (TensorDataset): Training dataset with float32 features and int64 labels
        test_set (TensorDataset): Testing dataset with float32 features and int64 labels
    """   
    X_train, X_test, y_train, y_test, y_column = preprocess()
    
    train_set = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    test_set = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    
    return train_set, test_set, y_column
