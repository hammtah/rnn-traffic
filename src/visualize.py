# visualize.py
# ─────────────────────────────────────────────
# Generates all plots for the project.
#
# Three types of plots:
#   1. Training loss curve
#      → shows if the model learned over time
#   2. Predictions vs Actuals
#      → shows how close predictions are to reality
#   3. Error distribution
#      → shows where the model struggles most
# ─────────────────────────────────────────────

import matplotlib.pyplot as plt
import numpy as np
import os
from config import *


def plot_loss_curve(train_losses, test_losses):
    """
    Plot training and test loss over epochs.

    A good model shows:
    - Both curves going down over time
    - Train and test curves staying close (no overfitting)

    Example:
        Epoch 1  → loss 0.045
        Epoch 50 → loss 0.005  ✅ model learned
    """
    plt.figure(figsize=(10, 5))

    plt.plot(train_losses, label='Train Loss', color='steelblue')
    plt.plot(test_losses,  label='Test Loss',  color='red', linestyle='--')

    plt.title('Training and Test Loss over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    path = os.path.join(RESULTS_DIR, 'loss_curve.png')
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"[INFO] Loss curve saved → {path}")


def plot_predictions(results, sensor_idx=0):
    """
    Plot predicted vs actual speed and flow for one sensor.

    Args:
        results    : dictionary returned by evaluate_model()
        sensor_idx : which sensor to plot (default: 0)

    The closer the red dashed line is to the blue line,
    the better the model performed.
    """
    pred_speed = results['pred_speed']
    pred_flow  = results['pred_flow']
    real_speed = results['real_speed']
    real_flow  = results['real_flow']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))

    # ── Speed plot
    ax1.plot(real_speed[:, sensor_idx], label='Actual Speed',
             color='steelblue', linewidth=1.5)
    ax1.plot(pred_speed[:, sensor_idx], label='Predicted Speed',
             color='red', linestyle='--', linewidth=1.5)
    ax1.set_title(f'Speed — Actual vs Predicted (Sensor {sensor_idx})')
    ax1.set_ylabel('Speed (mph)')
    ax1.legend()
    ax1.grid(True)

    # ── Flow plot
    ax2.plot(real_flow[:, sensor_idx], label='Actual Flow',
             color='darkorange', linewidth=1.5)
    ax2.plot(pred_flow[:, sensor_idx], label='Predicted Flow',
             color='red', linestyle='--', linewidth=1.5)
    ax2.set_title(f'Flow — Actual vs Predicted (Sensor {sensor_idx})')
    ax2.set_ylabel('Vehicles / 5min')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'predictions.png')
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"[INFO] Predictions plot saved → {path}")


def plot_error_distribution(results):
    """
    Plot histogram of prediction errors.

    Shows how errors are distributed:
    - Narrow histogram centered at 0 = good model
    - Wide histogram = model makes large errors often
    """
    speed_errors = results['real_speed'] - results['pred_speed']
    flow_errors  = results['real_flow']  - results['pred_flow']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # ── Speed error distribution
    ax1.hist(speed_errors.flatten(), bins=50, color='steelblue',
             edgecolor='white', alpha=0.8)
    ax1.axvline(0, color='red', linestyle='--', linewidth=1.5)
    ax1.set_title('Speed Prediction Error Distribution')
    ax1.set_xlabel('Error (mph)')
    ax1.set_ylabel('Frequency')
    ax1.grid(True)

    # ── Flow error distribution
    ax2.hist(flow_errors.flatten(), bins=50, color='darkorange',
             edgecolor='white', alpha=0.8)
    ax2.axvline(0, color='red', linestyle='--', linewidth=1.5)
    ax2.set_title('Flow Prediction Error Distribution')
    ax2.set_xlabel('Error (vehicles / 5min)')
    ax2.set_ylabel('Frequency')
    ax2.grid(True)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'error_distribution.png')
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"[INFO] Error distribution saved → {path}")