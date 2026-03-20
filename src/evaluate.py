# evaluate.py
# ─────────────────────────────────────────────
# Evaluates the trained model on test data.
#
# Metrics used:
#   MAE  (Mean Absolute Error)
#     → average error in real units (mph, vehicles)
#     → easy to interpret : "on average we are X mph off"
#
#   RMSE (Root Mean Squared Error)
#     → penalizes large errors more than MAE
#     → useful to detect if model has big spikes
# ─────────────────────────────────────────────

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from config import *


def evaluate_model(model, X_test_t, y_test_t, speed_scaler, flow_scaler):
    """
    Run model on test data and compute MAE and RMSE
    for both speed and flow in their original units.

    Args:
        model         : trained TrafficLSTM model
        X_test_t      : test input tensor
        y_test_t      : test target tensor
        speed_scaler  : fitted MinMaxScaler for speed
        flow_scaler   : fitted MinMaxScaler for flow

    Returns:
        Dictionary of metrics and denormalized arrays.

    Example output:
        Speed — MAE: 0.77 mph  | RMSE: 1.63 mph
        Flow  — MAE: 27.95 veh | RMSE: 37.12 veh
    """

    model.eval()
    with torch.no_grad():
        predictions = model(X_test_t).numpy()
        actuals     = y_test_t.numpy()

    # ── Reshape from (samples, 640) to (samples, 320, 2)
    num_sensors = INPUT_SIZE // 2
    predictions = predictions.reshape(-1, num_sensors, 2)
    actuals     = actuals.reshape(-1, num_sensors, 2)

    # ── Denormalize : convert back to real units
    # Index 0 = speed, Index 1 = flow
    pred_speed = speed_scaler.inverse_transform(predictions[:, :, 0])
    pred_flow  = flow_scaler.inverse_transform(predictions[:, :, 1])
    real_speed = speed_scaler.inverse_transform(actuals[:, :, 0])
    real_flow  = flow_scaler.inverse_transform(actuals[:, :, 1])

    # ── Compute metrics
    mae_speed  = mean_absolute_error(real_speed, pred_speed)
    rmse_speed = np.sqrt(mean_squared_error(real_speed, pred_speed))
    mae_flow   = mean_absolute_error(real_flow, pred_flow)
    rmse_flow  = np.sqrt(mean_squared_error(real_flow, pred_flow))

    # ── Print results
    print("=" * 40)
    print("         Model Evaluation Results")
    print("=" * 40)
    print(f"  Speed — MAE : {mae_speed:.2f} mph")
    print(f"  Speed — RMSE: {rmse_speed:.2f} mph")
    print(f"  Flow  — MAE : {mae_flow:.2f} veh")
    print(f"  Flow  — RMSE: {rmse_flow:.2f} veh")
    print("=" * 40)

    return {
        "mae_speed" : mae_speed,
        "rmse_speed": rmse_speed,
        "mae_flow"  : mae_flow,
        "rmse_flow" : rmse_flow,
        "pred_speed": pred_speed,
        "pred_flow" : pred_flow,
        "real_speed": real_speed,
        "real_flow" : real_flow,
    }