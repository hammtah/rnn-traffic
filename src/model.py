# model.py
# ─────────────────────────────────────────────
# Defines the LSTM model architecture.
#
# Why LSTM and not a simple RNN?
# Regular RNNs forget long-term patterns quickly.
# LSTM has a "memory cell" that decides what to
# keep and what to forget — perfect for traffic
# time series where patterns repeat over hours.
# ─────────────────────────────────────────────

import torch.nn as nn
from config import *


class TrafficLSTM(nn.Module):
    """
    LSTM-based model for traffic speed and flow prediction.

    Architecture:
        Input → LSTM layers → Fully Connected layer → Output

    Example:
        Input  : 12 timesteps of (320 sensors x 2 features) = (batch, 12, 640)
        Output : next timestep prediction = (batch, 640)
    """

    def __init__(self):
        super(TrafficLSTM, self).__init__()

        # ── LSTM layers
        # input_size  : number of features at each timestep (640)
        # hidden_size : internal memory size of the LSTM (128)
        # num_layers  : stack 2 LSTMs on top of each other
        # batch_first : input shape is (batch, seq, features)
        # dropout     : randomly disable 20% of neurons to avoid overfitting
        self.lstm = nn.LSTM(
            input_size  = INPUT_SIZE, 
            hidden_size = HIDDEN_SIZE,
            num_layers  = NUM_LAYERS,
            batch_first = True,
            dropout     = 0.2
        )

        # ── Fully connected output layer
        # Takes the last LSTM output (128 values)
        # and maps it to our prediction (640 values)
        self.fc = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)

    def forward(self, x):
        """
        Forward pass — how data flows through the model.

        x shape : (batch_size, seq_len, input_size)
                   e.g.  (32, 12, 640)
        """
        # Pass through LSTM
        # lstm_out shape : (batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x)

        # Take only the LAST timestep output
        # because it contains all accumulated information
        # shape : (batch, hidden_size) = (32, 128)
        last_out = lstm_out[:, -1, :]

        # Map to output size
        # shape : (batch, output_size) = (32, 640)
        out = self.fc(last_out)

        return out