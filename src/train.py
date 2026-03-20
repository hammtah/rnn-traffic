# train.py
# ─────────────────────────────────────────────
# Handles the training loop.
#
# What happens during training?
# 1. Feed a batch of sequences to the model
# 2. Model makes a prediction
# 3. Compare prediction to real value (loss)
# 4. Backpropagate the error through the network
# 5. Update weights to reduce the error
# 6. Repeat for all batches and all epochs
# ─────────────────────────────────────────────

import torch
import torch.nn as nn
from config import *


def train_model(model, X_train_t, y_train_t, X_test_t, y_test_t):
    """
    Train the LSTM model and return loss history.

    Args:
        model     : the TrafficLSTM model
        X_train_t : training input tensor
        y_train_t : training target tensor
        X_test_t  : test input tensor
        y_test_t  : test target tensor

    Returns:
        train_losses : list of training loss per epoch
        test_losses  : list of test loss per epoch

    Example:
        Epoch 01 | Train Loss: 0.045 | Test Loss: 0.038
        Epoch 02 | Train Loss: 0.031 | Test Loss: 0.029
        ...
    """

    # ── Loss function : Mean Squared Error
    # Measures the average squared difference
    # between predictions and real values
    criterion = nn.MSELoss()

    # ── Optimizer : Adam
    # Adjusts the model weights after each batch
    # LR (learning rate) controls how big each step is
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_losses = []
    test_losses  = []

    print(f"[INFO] Starting training for {EPOCHS} epochs ...")
    print(f"[INFO] Batch size: {BATCH_SIZE} | Learning rate: {LR}")
    print("-" * 55)

    for epoch in range(EPOCHS):
        model.train()

        # Shuffle training data at each epoch
        # so the model does not memorize the order
        permutation = torch.randperm(X_train_t.shape[0])
        epoch_loss  = 0
        num_batches = 0

        for i in range(0, X_train_t.shape[0], BATCH_SIZE):
            # Get a batch of samples
            indices = permutation[i:i + BATCH_SIZE]
            X_batch = X_train_t[indices]
            y_batch = y_train_t[indices]

            # Step 1 : reset gradients from previous batch
            optimizer.zero_grad()

            # Step 2 : forward pass (model makes prediction)
            output = model(X_batch)

            # Step 3 : compute loss (how wrong the prediction is)
            loss = criterion(output, y_batch)

            # Step 4 : backpropagate (compute gradients)
            loss.backward()

            # Step 5 : update model weights
            optimizer.step()

            epoch_loss  += loss.item()
            num_batches += 1

        # ── Validation : check performance on unseen data
        model.eval()
        with torch.no_grad():
            test_output = model(X_test_t)
            test_loss   = criterion(test_output, y_test_t).item()

        avg_train_loss = epoch_loss / num_batches
        train_losses.append(avg_train_loss)
        test_losses.append(test_loss)

        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {avg_train_loss:.6f} | Test Loss: {test_loss:.6f}")

    print("-" * 55)
    print("[INFO] Training complete ✅")

    return train_losses, test_losses