"""
run_pytorch.py

This module trains and evaluates deep learning models (FCNet, LSTM, SVM) using PyTorch.
It includes:
- Model definitions
- Training and testing loops
- Cross-validation to search for optimal hyperparameters
- Model selection and evaluation
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report, accuracy_score, f1_score
import time

from preprocess import preprocess_torch
from plot import plot_loss, plot_confusion_matrix, plot_AUC




def getModel(train_set, model_func):
    """
    Instantiate a model based on training set shape and model type.

    Args:
        train_set (TensorDataset): training data
        model_func (class): model class (FCNet, LSTM, SVM)

    Returns:
        nn.Module: Initialized model
    """
    input_size = train_set.tensors[0].shape[1]
    num_classes = len(torch.unique(train_set.tensors[1]))
    if model_func == LSTM:
        return model_func(input_size, 256, 2, num_classes)
    else:
        return model_func(input_size, num_classes)


def train(train_set, model, criterion, epochs=20, lr=0.01, reg_lambda=0.001, print_epoch=False):
    """
    Train a PyTorch model.

    Args:
        train_set (TensorDataset): training dataset
        model (nn.Module): the model to be trained
        criterion: loss function (CrossEntropyLoss or hinge_loss)
        epochs (int): number of training epochs
        lr (float): learning rate
        reg_lambda (float): regularization coefficient which is only for hinge_loss
        print_epoch (bool): whether to print loss every epoch

    Returns:
        List[float]: total loss per epoch
    """
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    optimizer = optim.SGD(model.parameters(), lr=lr)
    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, y in train_loader:
            optimizer.zero_grad()
            outputs = model(X)
            if criterion == hinge_loss:
                loss = criterion(outputs, y, model, reg_lambda)
            else:
                loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        losses.append(total_loss)
        if print_epoch:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")
    return losses


def test(test_set, model, criterion, reg_lambda=None, model_name="", label_name="", show=False):
    """
    Evaluate a trained model on a test dataset.

    Args:
        test_set (TensorDataset): testing dataset
        model (nn.Module): trained model
        criterion: loss function
        reg_lambda (float): regularization factor which is only for hinge_loss
        model_name (str): model name for plot saving
        show (bool): whether to print evaluation metrics

    Returns:
        float: accuracy on test set
    """
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False)
    model.eval()
    all_preds = []
    all_probs = []
    y_test = test_set.tensors[1].numpy()
    
    start_time = time.time()
    
    with torch.no_grad():
        for X, y in test_loader:
            outputs = model(X)
            if criterion == hinge_loss:
                loss = criterion(outputs, y, model, reg_lambda)
            else:
                loss = criterion(outputs, y)
            preds = torch.argmax(outputs, axis=1).numpy()
            probs = torch.softmax(outputs, axis=1).numpy()
            all_preds.extend(preds)
            all_probs.extend(probs)
    
    end_time = time.time()
    total_time = end_time - start_time

    accuracy = accuracy_score(y_test, all_preds)
    f1 = f1_score(y_test, all_preds, average="macro")

    if show:
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Total Testing Time: {total_time:.4f} seconds")
        # print(classification_report(y_test, all_preds, digits=4))
        plot_confusion_matrix(y_test, all_preds, model_name, label_name)
        # plot_AUC(y_test, all_probs, model_name)
    
    return accuracy


def cross_validation_pytorch(model_func, criterion, train_set, lrs, lambdas=None, model_name="", k_folds = 5):
    """
    Perform K-fold cross-validation to find best hyperparameters.

    Args:
        model_func: model class (FCNet, LSTM, SVM)
        criterion: loss function
        train_set (TensorDataset): training data
        lrs (list): list of learning rates to test
        lambdas (list): list of regularization values (optional)
        model_name (str): for printing
        k_folds (int): number of folds, by default we set it to be 5

    Returns:
        dict: best hyperparameters found
    """
    kf = KFold(n_splits=k_folds, shuffle=True)
    best_accuracy = float('-inf')
    best_hyperparams = {}

    for lr in lrs:
        for reg_lambda in (lambdas if lambdas is not None else [None]):
            hyperparams = {"lr": lr, "reg_lambda": reg_lambda}
            fold_accuracies = []
            for fold, (train_idx, val_idx) in enumerate(kf.split(train_set)):
                X_train_sub = train_set.tensors[0][train_idx]
                y_train_sub = train_set.tensors[1][train_idx]
                X_val_sub = train_set.tensors[0][val_idx]
                y_val_sub = train_set.tensors[1][val_idx]
                train_sub = TensorDataset(X_train_sub, y_train_sub)
                val_sub = TensorDataset(X_val_sub, y_val_sub)

                model = getModel(train_set, model_func)
                train(train_sub, model, criterion, lr=lr, reg_lambda=reg_lambda)
                val_accuracy = test(val_sub, model, criterion, reg_lambda=reg_lambda, model_name=model_name)
                fold_accuracies.append(val_accuracy)
                # print(f"Fold {fold + 1}/{k_folds}, Hyperparameters: {hyperparams}, Validation Accuracy: {val_accuracy:.4f}")

            mean_accuracy = np.mean(fold_accuracies)
            print(f"Hyperparameters: {hyperparams}, Mean Validation Accuracy: {mean_accuracy:.4f}")

            if mean_accuracy > best_accuracy:
                best_accuracy = mean_accuracy
                best_hyperparams = {"lr": lr, "reg_lambda": reg_lambda}

    print(f"Best Hyperparameters: {best_hyperparams}, Best Validation Accuracy: {best_accuracy:.4f}")

    return best_hyperparams


def train_test_pytorch(train_set, test_set, model_func, criterion, hyperparams, model_name, label_name):
    """
    Train model on full train set and evaluate on test set.

    Args:
        train_set: training data
        test_set: test data
        model_func: model class
        criterion: loss function
        hyperparams (dict): lr and reg_lambda
        model_name (str): for plot saving

    Returns:
        nn.Module: trained model
    """
    input_size = train_set.tensors[0].shape[1]
    num_classes = len(torch.unique(train_set.tensors[1]))
    model = getModel(train_set, model_func)
    train_losses = train(train_set, model, criterion, lr=hyperparams["lr"], reg_lambda=hyperparams["reg_lambda"])
    test(test_set, model, criterion, hyperparams["reg_lambda"], model_name, label_name, True)
    # plot_loss(train_losses, model_name)


class FCNet(nn.Module): 
    """
    A simple feedforward neural network with three hidden layers.
    """
    def __init__(self, input_size, num_classes):
        super(FCNet, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.fc(x)


def hinge_loss(output, y, model, reg_lambda):
    """
    Custom hinge loss for multi-class SVM training.

    Args:
        output (Tensor): raw output scores
        y (Tensor): true labels
        model (nn.Module): SVM model which is for regularization
        reg_lambda (float): L2 penalty coefficient

    Returns:
        Tensor: total loss
    """
    y_one_hot = torch.zeros_like(output)
    y_one_hot.scatter_(1, y.view(-1, 1), 1) # Convert labels to one-hot encoding
    y_one_hot = 2 * y_one_hot - 1 # Convert to {-1, 1} for each class

    loss = torch.sum(torch.clamp(1 - y_one_hot * output, min=0))
    reg_term = reg_lambda * torch.sum(model.linear.weight ** 2)
    # reg_term = reg_lambda * (torch.sum(model.fc1.weight ** 2) + torch.sum(model.fc2.weight ** 2))
    return loss + reg_term


class SVM(nn.Module):
    """
    A simple linear classifier used to simulate SVM behavior in PyTorch.
    """
    def __init__(self, input_size, num_classes):
        super(SVM, self).__init__()
        self.linear = nn.Linear(input_size, num_classes)
        # self.fc1 = nn.Linear(input_size, 128)
        # self.fc2 = nn.Linear(128, num_classes)
        # self.bn1 = nn.BatchNorm1d(128)

    def forward(self, x):
        return self.linear(x)
        # x = torch.relu(self.fc1(x))
        # x = self.bn1(x)
        # return self.fc2(x)


class LSTM(nn.Module):
    """
    A 2-layer LSTM classifier that processes sequential input data.
    """
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x.unsqueeze(1), (h0, c0))  
        out = self.fc(out[:, -1, :])  
        return out


def main():
    """
    Entry point to run cross-validation and final training for all PyTorch models.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    train_set, test_set, label_name = preprocess_torch()
    print("Data preprocessing complete.")
    print(f"Training set size: {len(train_set)}")
    print(f"Testing set size: {len(test_set)}")

    lrs = np.linspace(0.05, 0.5, 10)
    FCNet_best_hyperparams = cross_validation_pytorch(FCNet, nn.CrossEntropyLoss(), train_set, lrs, model_name="FCNet")
    train_test_pytorch(train_set, test_set, FCNet, nn.CrossEntropyLoss(), FCNet_best_hyperparams, "FCNet", label_name)

    lrs = np.linspace(0, 2, 10)
    LSTM_best_hyperparams = cross_validation_pytorch(LSTM, nn.CrossEntropyLoss(), train_set, lrs, model_name="LSTM")
    train_test_pytorch(train_set, test_set, LSTM, nn.CrossEntropyLoss(), LSTM_best_hyperparams, "LSTM", label_name)

    lrs = np.linspace(0, 0.005, 5)
    lambdas = np.linspace(0, 0.005, 5)
    SVM_best_hyperparams = cross_validation_pytorch(SVM, hinge_loss, train_set, lrs, lambdas=lambdas, model_name="SVM-PyTorch")
    train_test_pytorch(train_set, test_set, SVM, hinge_loss, SVM_best_hyperparams, "SVM-PyTorch", label_name)


if __name__ == "__main__":
    main()
