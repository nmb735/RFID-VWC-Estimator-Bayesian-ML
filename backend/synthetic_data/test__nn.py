import sys
import os
# Add the backend directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import data_generator as sdg
import data_validation as sdv
import feature_engineering.data_manager as dm
import distance_estimator.ppe_nn_distance as ppe

data_dir = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data/01-Distance-No-Obstacle-29p2dBm"
TAG_ID = "000833b2ddd9014000000000"

print("Loading measurements...")
measurements_df = dm.load_measurements(data_dir, False)
measurements_df['power_dbm'] = 29.2
print(f"Loaded {len(measurements_df)} measurements.")

# Build features
features_df, feature_cols = ppe.build_snapshot_features(measurements_df, tag_filter=TAG_ID, group_by=None)

print(f"Built {len(features_df)} snapshots with {len(features_df.columns)-2} total features.")

configs = [
    # very small synthetic set
    (0.25, 0.1, 50),
    (0.50, 0.1, 50),
    (0.75, 0.1, 50),

    # small synthetic set
    (0.25, 0.1, 100),
    (0.50, 0.1, 100),
    (0.75, 0.1, 100),

    # slightly larger but still modest
    (0.25, 0.1, 250),
    (0.50, 0.1, 250),
    (0.75, 0.1, 250),
]


results = []

for physics_weight, noise_scale, n_samples in configs:
    print(f"\n=== Running config: physics={physics_weight}, noise={noise_scale}, N={n_samples} ===")

    generator = sdg.BayesianRFIDDataGenerator(features_df, feature_cols, vwc_column=None)

    syn_df = generator.generate_synthetic_snapshots(
        n_samples=n_samples,
        distance_range=(0.1, 2.0),
        vwc_range=(0.0, 0.0),
        physics_weight=physics_weight,
        noise_scale=noise_scale,
        include_vwc_label=False
    )

    X_real = features_df[feature_cols].values
    y_real = features_df["distance"].values

    X_syn = syn_df[feature_cols].values
    y_syn = syn_df["distance"].values

    X_aug = np.vstack([X_real, X_syn])
    y_aug = np.hstack([y_real, y_syn])

    _, _, metrics = ppe.train_distance_net(X_aug, y_aug, num_epochs=5000)

    results.append({
        "physics_weight": physics_weight,
        "noise_scale": noise_scale,
        "n_samples": n_samples,
        "test_mae": metrics["test_mae"],
        "test_rmse": metrics["test_rmse"],
    })

# Print sorted results
results = sorted(results, key=lambda r: r["test_mae"])
print("\n===== RESULTS =====")
for r in results:
    print(r)
