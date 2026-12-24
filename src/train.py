import os
import random
import time
import torch
import torch.nn as nn
import numpy as np


def training(dataloader, model, criterion, optimizer, device, max_grad_norm=1.0):
    """
    Train the model for one epoch.

    Parameters:
    dataloader (DataLoader): DataLoader for the training data.
    model (nn.Module): The model to be trained.
    criterion (loss function): The loss function.
    optimizer (Optimizer): The optimizer.
    device (torch.device): The device to run the training on.
    max_grad_norm (float): Gradient clipping limit to prevent exploding gradients.

    Returns:
    float: The average loss for the epoch.
    """
    model.train()
    running_loss = 0.0

    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()

        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss


def validation(dataloader, model, criterion, device):
    """
    Validate the model on the validation dataset.

    Parameters:
    dataloader (DataLoader): DataLoader for the validation data.
    model (nn.Module): The model to be validated.
    criterion (loss function): The loss function.
    device (torch.device): The device to run the validation on.

    Returns:
    float: The average loss for the validation dataset.
    """
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss

def set_seed(seed):
    """
    Set the random seed for reproducibility.

    Parameters:
    seed (int): The seed value to set.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

