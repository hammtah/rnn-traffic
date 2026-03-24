# preprocess.py
# ─────────────────────────────────────────────
# Handles all data loading and preprocessing.
# Takes raw sensor data and returns ready-to-use
# PyTorch tensors for training and testing.
# ─────────────────────────────────────────────

import gzip
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from config import *


def load_adjacency(path):
    """
    Load the adjacency matrix file.
    Returns the list of 325 selected sensor IDs.
    """
    with open(path, 'rb') as f:
        adj_data = pickle.load(f, encoding='latin1')
    
    sensor_ids = [int(x) for x in adj_data[0]]
    print(f"[INFO] Loaded {len(sensor_ids)} sensor IDs from adjacency matrix")
    return sensor_ids


def load_traffic_data(path, sensor_ids):
    """
    Load raw traffic data from compressed file.
    Filters only the sensors we care about.
    Returns a DataFrame with Timestamp, Station_ID, Avg_Speed, Total_Flow.
    """
    # Column names based on PeMS format
    base_cols = [
        'Timestamp', 'Station_ID', 'District', 'Fwy', 'Dir',
        'Type', 'Length', 'Samples', 'Pct_Obs',
        'Total_Flow', 'Avg_Occ', 'Avg_Speed'
    ]
    lane_cols = []
    for i in range(1, 9):
        lane_cols += [
            f'Lane{i}_Samples', f'Lane{i}_Flow',
            f'Lane{i}_Occ', f'Lane{i}_Speed', f'Lane{i}_Observed'
        ]
    all_cols = base_cols + lane_cols

    print(f"[INFO] Reading traffic data from {path} ...")
    with gzip.open(path, 'rt') as f:
        df = pd.read_csv(f, header=None, names=all_cols)

    # Keep only the selected sensors
    df_filtered = df[df['Station_ID'].isin(sensor_ids)].copy()
    df_filtered['Timestamp'] = pd.to_datetime(df_filtered['Timestamp'])

    print(f"[INFO] Filtered data — rows: {len(df_filtered)}, sensors: {df_filtered['Station_ID'].nunique()}")
    return df_filtered


def build_matrices(df):
    """
    Pivot the DataFrame into 2D matrices.
    Rows = timesteps, Columns = sensors.
    Returns speed matrix, flow matrix, and their scalers.
    """
    speed_pivot = df.pivot(index='Timestamp', columns='Station_ID', values='Avg_Speed')
    flow_pivot  = df.pivot(index='Timestamp', columns='Station_ID', values='Total_Flow')

    # Fill missing values with column mean
    speed_pivot = speed_pivot.fillna(speed_pivot.mean())
    flow_pivot  = flow_pivot.fillna(flow_pivot.mean())

    print(f"[INFO] Matrix shape — timesteps: {speed_pivot.shape[0]}, sensors: {speed_pivot.shape[1]}")
    return speed_pivot, flow_pivot


def normalize(speed_pivot, flow_pivot):
    """
    Scale speed and flow values using Z-score normalization.
    Returns scaled arrays and the scalers (needed to inverse later).
    """
    speed_scaler = StandardScaler()
    flow_scaler  = StandardScaler()

    speed_scaled = speed_scaler.fit_transform(speed_pivot.values)
    flow_scaled  = flow_scaler.fit_transform(flow_pivot.values)

    # Combine into one array: shape (timesteps, sensors, 2)
    data = np.stack([speed_scaled, flow_scaled], axis=-1)
    print(f"[INFO] Combined data shape: {data.shape} → (timesteps, sensors, features)")

    return data, speed_scaler, flow_scaler


def create_sequences(data):
    """
    Build sliding window sequences for the LSTM.
    
    Example with SEQ_LEN=3:
      Input:  [t0, t1, t2]  → Output: t3
      Input:  [t1, t2, t3]  → Output: t4
      ...
    
    Returns X (inputs) and y (targets).
    """
    X, y = [], []
    for t in range(SEQ_LEN, len(data)):
        X.append(data[t - SEQ_LEN:t])
        y.append(data[t])

    X = np.array(X)
    y = np.array(y)
    print(f"[INFO] Sequences — X: {X.shape}, y: {y.shape}")
    return X, y


def split_and_tensorize(X, y):
    """
    Split into train/test sets and convert to PyTorch tensors.
    Reshape from (samples, timesteps, sensors, features)
                to (samples, timesteps, sensors*features) for LSTM.
    """
    # Flatten last two dimensions for LSTM input
    X = X.reshape(X.shape[0], SEQ_LEN, -1)
    y = y.reshape(y.shape[0], -1)

    # Train / test split
    split = int(len(X) * TRAIN_RATIO)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train)
    X_test_t  = torch.FloatTensor(X_test)
    y_train_t = torch.FloatTensor(y_train)
    y_test_t  = torch.FloatTensor(y_test)

    print(f"[INFO] Train: {X_train_t.shape} | Test: {X_test_t.shape}")
    return X_train_t, X_test_t, y_train_t, y_test_t