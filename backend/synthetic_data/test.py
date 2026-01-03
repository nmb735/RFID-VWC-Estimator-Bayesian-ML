import sys
import os
# Add the backend directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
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

has_real_vwc = 'vwc' in features_df.columns and features_df['vwc'].notna().sum() > 0
    
if has_real_vwc:
    vwc_std = features_df['vwc'].std()
    vwc_range = features_df['vwc'].max() - features_df['vwc'].min()
    
    if vwc_std < 1e-6 or vwc_range < 1.0:
        print(f"⚠️ VWC has no meaningful variation (std={vwc_std:.4f}, range={vwc_range:.4f}).")
        print(f"   Switching to distance-only training.")
        has_real_vwc = False

# Generate synthetic data
if has_real_vwc:
    print(f"✅ Using multi-task learning with VWC.")
    generator = sdg.BayesianRFIDDataGenerator(features_df, feature_cols, vwc_column='vwc')
    synthetic_df = generator.generate_synthetic_snapshots(
        n_samples=1000,
        distance_range=(0.3, 6.0),
        vwc_range=(features_df['vwc'].min(), features_df['vwc'].max()),
        physics_weight=0.95,
        noise_scale=0.3,  # ✅ Reduced noise
        include_vwc_label=True
    )
else:
    print(f"⚠️ Training distance-only model.")
    generator = sdg.BayesianRFIDDataGenerator(features_df, feature_cols, vwc_column=None)
    synthetic_df = generator.generate_synthetic_snapshots(
        n_samples=50,  # ✅ More synthetic samples
        distance_range=(0.1, 2.0),
        vwc_range=(0.0, 0.0),
        physics_weight=0.75,  # ✅ Higher physics weight
        noise_scale=0.1,
        include_vwc_label=False
    )

# Validate synthetic data
validator = sdv.SyntheticDataValidator(features_df, synthetic_df, feature_cols)
report = validator.generate_report()
validator.print_report(report)