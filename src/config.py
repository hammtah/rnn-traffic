# config.py
# ─────────────────────────────────────────────
# Central configuration file for the project.
# All parameters are defined here so you only
# need to change one place to affect everything.
# ─────────────────────────────────────────────

# ── Data paths
DATA_PATH   = "data/d04_text_station_5min_2022_01_01.txt.gz"
ADJ_PATH    = "data/adj_mx_bay.pkl"
RESULTS_DIR = "results/"

# ── Sequence parameters
# SEQ_LEN = how many past timesteps the model sees
# 12 steps x 5 minutes = 1 hour of history
SEQ_LEN = 12

# ── Model parameters
INPUT_SIZE  = 640   # 320 sensors x 2 features (speed + flow)
HIDDEN_SIZE = 128   # number of neurons inside the LSTM
NUM_LAYERS  = 2     # number of stacked LSTM layers
OUTPUT_SIZE = 640   # predict speed + flow for all 320 sensors

# ── Training parameters
EPOCHS     = 50
BATCH_SIZE = 32
LR         = 0.001  # learning rate for Adam optimizer

# ── Train/test split ratio
TRAIN_RATIO = 0.8   # 80% train, 20% test
