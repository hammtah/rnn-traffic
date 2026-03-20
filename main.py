# main.py
# ─────────────────────────────────────────────
# Entry point of the project.
# Orchestrates all steps in order:
#
#   1. Load and preprocess data
#   2. Build the model
#   3. Train the model
#   4. Evaluate the model
#   5. Visualize results
#
# Run with : python main.py
# ─────────────────────────────────────────────

import os
import sys

# Add src/ to Python path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from config     import *
from preprocess import (load_adjacency, load_traffic_data,
                        build_matrices, normalize,
                        create_sequences, split_and_tensorize)
from model      import TrafficLSTM
from train      import train_model
from evaluate   import evaluate_model
from visualize  import (plot_loss_curve, plot_predictions,
                        plot_error_distribution)


def main():
    print("=" * 55)
    print("   RNN Traffic Prediction — PeMS-BAY-2022")
    print("=" * 55)

    # ── Step 1 : Load data
    print("\n[STEP 1] Loading data ...")
    sensor_ids   = load_adjacency(ADJ_PATH)
    df           = load_traffic_data(DATA_PATH, sensor_ids)
    speed_pivot, flow_pivot = build_matrices(df)

    # ── Step 2 : Preprocess
    print("\n[STEP 2] Preprocessing ...")
    data, speed_scaler, flow_scaler = normalize(speed_pivot, flow_pivot)
    X, y = create_sequences(data)
    X_train_t, X_test_t, y_train_t, y_test_t = split_and_tensorize(X, y)

    # ── Step 3 : Build model
    print("\n[STEP 3] Building model ...")
    model = TrafficLSTM()
    print(f"  Total parameters : {sum(p.numel() for p in model.parameters()):,}")

    # ── Step 4 : Train
    print("\n[STEP 4] Training ...")
    train_losses, test_losses = train_model(
        model, X_train_t, y_train_t, X_test_t, y_test_t
    )

    # ── Step 5 : Evaluate
    print("\n[STEP 5] Evaluating ...")
    results = evaluate_model(
        model, X_test_t, y_test_t, speed_scaler, flow_scaler
    )

    # ── Step 6 : Visualize
    print("\n[STEP 6] Generating plots ...")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_loss_curve(train_losses, test_losses)
    plot_predictions(results, sensor_idx=0)
    plot_error_distribution(results)

    print("\n✅ Project complete! Results saved in results/")
    print("=" * 55)


if __name__ == "__main__":
    main()