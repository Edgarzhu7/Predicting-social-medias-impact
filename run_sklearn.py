"""
run_sklearn.py

This module implements traditional machine learning models using scikit-learn.
It includes:
- Cross-validation for hyperparameter tuning
- Training and evaluation of models: SVM, Decision Tree, KNN
- Metric reporting (Accuracy, F1-score, Timing)
"""
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plt
from itertools import product
import time

from preprocess import preprocess
from plot import plot_loss, plot_confusion_matrix, plot_AUC


def cross_validation_sklearn(X_train, y_train, model_func, param_grid, k_folds = 5):
    """
    Perform K-fold cross-validation to find best hyperparameters for a scikit-learn model.

    Args:
        X_train (np.ndarray): Training features
        y_train (np.ndarray): Training labels
        model_func (class): Scikit-learn model class (e.g. SVC)
        param_grid (dict): Dictionary of parameter lists to search (grid search)
        k_folds (int): Number of folds, by default we set it to be 5

    Returns:
        dict: Best hyperparameters selected based on mean accuracy
    """
    kf = KFold(n_splits=k_folds, shuffle=True)
    
    best_params = None
    best_score = 0
    fold_accuracies = []

    param_combinations = list(product(*param_grid.values()))
    param_names = list(param_grid.keys())
    
    for params in param_combinations:
        fold_scores = []
        hyperparams = dict(zip(param_names, params))
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
            X_train_sub, y_train_sub = X_train[train_idx], y_train[train_idx]
            X_val_sub, y_val_sub = X_train[val_idx], y_train[val_idx]
            
            model = model_func(**hyperparams)
            model.fit(X_train_sub, y_train_sub)
            
            preds = model.predict(X_val_sub)
            accuracy = accuracy_score(y_val_sub, preds)
            fold_scores.append(accuracy)
            # print(f"Fold {fold + 1}/{k_folds}, Hyperparameters: {hyperparams}, Validation Loss: {val_loss:.4f}")
        
        mean_accuracy = np.mean(fold_scores)
        fold_accuracies.append(mean_accuracy)
        print(f"Hyperparameters: {hyperparams}: Mean Validation Accuracy: {mean_accuracy:.4f}")
        
        if mean_accuracy > best_score:
            best_score = mean_accuracy
            best_params = hyperparams
    
    print(f"Best Hyperparameters: {best_params}, Best Validation Accuracy: {best_score:.4f}")

    return best_params


def train_test_sklearn(X_train, y_train, X_test, y_test, model_func, params, model_name, label_name):
    """
    Train and evaluate a scikit-learn model on test data.

    Args:
        X_train (np.ndarray): Training features
        y_train (np.ndarray): Training labels
        X_test (np.ndarray): Testing features
        y_test (np.ndarray): Testing labels
        model_func (class): Model class
        params (dict): Best parameters for the model
        model_name (str): Identifier for plot output or logs
    """
    model = model_func(**params)
    model.fit(X_train, y_train)
    
    start_test = time.time()
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)
    end_test = time.time()
    total_time = end_test - start_test
    
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"F1 Score: {f1_score(y_test, preds, average="macro"):.4f}")
    print(f"Testing Time: {total_time:.4f} seconds")
    # print(classification_report(y_test, preds, digits=4))
    plot_confusion_matrix(y_test, preds, model_name, label_name)
    # plot_AUC(y_test, probs, model_name)


def main():
    """
    Main function to run cross-validation and final testing for sklearn models.
    """
    np.random.seed(42)
    X_train, X_test, y_train, y_test, label_name = preprocess()
    print("Data preprocessing complete.")
    print(f"Training set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")

    svm_params = {"C": np.logspace(1, 3, 10)}
    svm_best_params = cross_validation_sklearn(X_train, y_train, SVC, param_grid=svm_params)
    svm_best_params['probability'] = True
    train_test_sklearn(X_train, y_train, X_test, y_test, SVC, svm_best_params, "SVM-Sklearn", label_name)
    
    dt_params = {"max_depth": [5, 10, 15, 20], "min_samples_split": [5, 10, 15]}
    dt_best_params = cross_validation_sklearn(X_train, y_train, DecisionTreeClassifier, param_grid=dt_params)
    train_test_sklearn(X_train, y_train, X_test, y_test, DecisionTreeClassifier, dt_best_params, "Decision Tree", label_name)
    
    knn_params = {"n_neighbors": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
    knn_best_params = cross_validation_sklearn(X_train, y_train, KNeighborsClassifier, param_grid=knn_params)
    train_test_sklearn(X_train, y_train, X_test, y_test, KNeighborsClassifier, knn_best_params, "KNN", label_name)

if __name__ == "__main__":
    main()
