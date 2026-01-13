# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Comprehensive test for multi-VWC synthetic data generation and its effects on neural network performance.                         #
# This script generates synthetic data across multiple VWC levels, validates the quality, and tests NN performance.                #
# =================================================================================================================================== #

import sys
import os
# Add the backend directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch

# Import your modules
import data_generator as sdg
import data_validation as sdv
import feature_engineering.data_manager as dm
import distance_estimator.ppe_nn_distance as ppe

# =================================================================================================================================== #
# --------------------------------------------------- VWC COLUMN ADDITION FUNCTION --------------------------------------------------- #
def add_vwc_column(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Add VWC column based on dataset name for multi-moisture datasets."""
    df = df.copy()
    
    # Extract VWC level from dataset name
    vwc_mapping = {
        "02-Distance-Soil": 0.00,  # 0% moisture
        "03-VWC-04": 0.04,         # 4% moisture  
        "04-VWC-08": 0.08,         # 8% moisture
        "05-VWC-12": 0.12,         # 12% moisture
        "06-VWC-16": 0.16,         # 16% moisture
        "07-VWC-20": 0.20,         # 20% moisture
    }
    
    if dataset_name in vwc_mapping:
        df['moist'] = vwc_mapping[dataset_name]
    else:
        print(f"Warning: Unknown dataset {dataset_name}, setting moisture to 0.0")
        df['moist'] = 0.0
    
    return df

def load_multi_moisture_reference_data(base_path: str = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data") -> pd.DataFrame:
    """Load multi-moisture reference data if available."""
    datasets = [
        ("02-Distance-Soil", f"{base_path}/02-Distance-Soil"),
        ("03-VWC-04", f"{base_path}/03-VWC-04"),
        ("04-VWC-08", f"{base_path}/04-VWC-08"),
        ("05-VWC-12", f"{base_path}/05-VWC-12"),
        ("06-VWC-16", f"{base_path}/06-VWC-16"),
        ("07-VWC-20", f"{base_path}/07-VWC-20"),
    ]
    
    dataframes = []
    for dataset_name, data_path in datasets:
        if os.path.exists(data_path):
            print(f"Loading reference {dataset_name}...")
            raw_df = dm.load_measurements(data_path, False)
            raw_df = add_vwc_column(raw_df, dataset_name)
            dataframes.append(raw_df)
        else:
            print(f"Reference path {data_path} does not exist, skipping")
    
    if dataframes:
        combined_df = pd.concat(dataframes, ignore_index=True)
        print(f"Loaded {len(combined_df)} reference measurements across {len(dataframes)} moisture levels")
        return combined_df
    else:
        print("No multi-moisture reference data found")
        return None

# =================================================================================================================================== #
# --------------------------------------------------------- SYNTHETIC DATA TESTS ---------------------------------------------------- #
def test_single_vwc_generation(real_features_df: pd.DataFrame, feature_cols: list, vwc_level: float = 0.12):
    """Test synthetic data generation for a single VWC level."""
    print(f"\n🧪 Testing single VWC generation (VWC = {vwc_level:.2f})")
    
    # Create a mock VWC column in real data
    test_real_df = real_features_df.copy()
    test_real_df['moist'] = vwc_level  # Uniform VWC level
    
    generator = sdg.BayesianRFIDDataGenerator(test_real_df, feature_cols, vwc_column='moist')
    
    synthetic_df = generator.generate_synthetic_snapshots(
        n_samples=200,
        distance_range=(0.5, 4.0),
        vwc_range=(vwc_level, vwc_level),  # Fixed VWC
        physics_weight=0.8,
        noise_scale=0.2,
        include_vwc_label=True
    )
    
    # Validate synthetic data
    validator = sdv.SyntheticDataValidator(test_real_df, synthetic_df, feature_cols)
    report = validator.generate_report()
    
    print(f"  Generated {len(synthetic_df)} synthetic samples")
    print(f"  VWC range: {synthetic_df['vwc'].min():.3f} - {synthetic_df['vwc'].max():.3f}")
    print(f"  Distance range: {synthetic_df['distance'].min():.3f} - {synthetic_df['distance'].max():.3f}")
    print(f"  Quality score: {report['quality_summary']['overall_quality']}")
    
    return synthetic_df, report

def test_multi_vwc_generation(real_features_df: pd.DataFrame, feature_cols: list):
    """Test synthetic data generation across multiple VWC levels."""
    print(f"\n🌊 Testing multi-VWC generation")
    
    # Create multi-VWC reference data by sampling different VWC levels
    vwc_levels = [0.00, 0.04, 0.08, 0.12, 0.16, 0.20]
    
    # Create stratified real data (simulate having different VWC measurements)
    multi_vwc_real = []
    for vwc in vwc_levels:
        # Take a subset of real data and assign this VWC level
        subset = real_features_df.sample(n=min(50, len(real_features_df)), replace=True).copy()
        subset['moist'] = vwc
        multi_vwc_real.append(subset)
    
    combined_real = pd.concat(multi_vwc_real, ignore_index=True)
    
    generator = sdg.BayesianRFIDDataGenerator(combined_real, feature_cols, vwc_column='moist')
    
    synthetic_df = generator.generate_synthetic_snapshots(
        n_samples=500,
        distance_range=(0.5, 5.0),
        vwc_range=(0.0, 0.20),  # Full VWC range
        physics_weight=0.75,
        noise_scale=0.25,
        include_vwc_label=True
    )
    
    print(f"  Generated {len(synthetic_df)} synthetic samples")
    print(f"  VWC levels in synthetic data: {sorted(synthetic_df['vwc'].unique())}")
    print(f"  Distance range: {synthetic_df['distance'].min():.3f} - {synthetic_df['distance'].max():.3f}")
    
    # Analyze VWC distribution
    vwc_dist = synthetic_df.groupby('vwc')['distance'].agg(['count', 'mean', 'std']).reset_index()
    print(f"\n  VWC Distribution:")
    print(vwc_dist.to_string(index=False, float_format='%.3f'))
    
    return synthetic_df, combined_real

def test_controlled_vwc_experiment(real_features_df: pd.DataFrame, feature_cols: list):
    """Test controlled experiment with systematic VWC and distance variation."""
    print(f"\n🔬 Testing controlled VWC experiment")
    
    # Create base real data with average VWC
    test_real_df = real_features_df.copy()
    test_real_df['moist'] = 0.10  # 10% moisture baseline
    
    generator = sdg.BayesianRFIDDataGenerator(test_real_df, feature_cols, vwc_column='moist')
    
    # Systematic experiment design
    distances = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    vwc_levels = [0.00, 0.05, 0.10, 0.15, 0.20]
    
    synthetic_df = generator.generate_controlled_experiment(
        distances=distances,
        vwc_levels=vwc_levels,
        samples_per_condition=8
    )
    
    print(f"  Generated {len(synthetic_df)} controlled samples")
    print(f"  Conditions: {len(distances)} distances × {len(vwc_levels)} VWC levels × 8 replicates")
    
    # Analyze experimental design
    condition_counts = synthetic_df.groupby(['distance', 'vwc']).size().reset_index(name='count')
    print(f"  Condition coverage: {condition_counts['count'].min()}-{condition_counts['count'].max()} samples per condition")
    
    return synthetic_df

# =================================================================================================================================== #
# ----------------------------------------------------------- NN PERFORMANCE TESTS --------------------------------------------------- #
def test_nn_performance_with_vwc_synthetic(real_features_df: pd.DataFrame, feature_cols: list, 
                                          synthetic_df: pd.DataFrame, test_name: str):
    """Test NN performance with VWC-aware synthetic data."""
    print(f"\n🧠 Testing NN performance: {test_name}")
    
    # Prepare real data
    X_real = real_features_df[feature_cols].values
    y_real = real_features_df["distance"].values
    
    # Prepare synthetic data
    X_syn = synthetic_df[feature_cols].values
    y_syn = synthetic_df["distance"].values
    
    print(f"  Real data: {len(X_real)} samples")
    print(f"  Synthetic data: {len(X_syn)} samples")
    
    # Test scenarios
    test_scenarios = [
        ("Real Only", X_real, y_real),
        ("Synthetic Only", X_syn, y_syn),
        ("Real + Synthetic", np.vstack([X_real, X_syn]), np.hstack([y_real, y_syn])),
        ("50% Real + 50% Synthetic", 
         np.vstack([X_real, X_syn[:len(X_real)]]), 
         np.hstack([y_real, y_syn[:len(y_real)]]))
    ]
    
    results = []
    
    for scenario_name, X, y in test_scenarios:
        if len(X) == 0:
            continue
            
        print(f"\n    Testing {scenario_name} ({len(X)} samples)...")
        
        try:
            model, scaler, metrics = ppe.train_distance_net(
                X, y, 
                num_epochs=2000,  # Reduced for faster testing
                batch_size=32, 
                lr=1e-3, 
                weight_decay=1e-4,
                val_size=0.2, 
                test_size=0.15,
                log_offset=1e-3
            )
            
            results.append({
                'test_name': test_name,
                'scenario': scenario_name,
                'n_samples': len(X),
                'train_mae': metrics['train_mae'],
                'train_rmse': metrics['train_rmse'],
                'val_mae': metrics['val_mae'],
                'val_rmse': metrics['val_rmse'],
                'test_mae': metrics['test_mae'],
                'test_rmse': metrics['test_rmse']
            })
            
            print(f"      Test MAE: {metrics['test_mae']:.4f}m")
            print(f"      Test RMSE: {metrics['test_rmse']:.4f}m")
            
        except Exception as e:
            print(f"      Failed: {e}")
            results.append({
                'test_name': test_name,
                'scenario': scenario_name,
                'n_samples': len(X),
                'error': str(e)
            })
    
    return results

def analyze_vwc_effects_on_features(synthetic_df: pd.DataFrame, feature_cols: list):
    """Analyze how VWC affects different RFID features in synthetic data."""
    print(f"\n📊 Analyzing VWC effects on features")
    
    if 'vwc' not in synthetic_df.columns:
        print("  No VWC column found, skipping analysis")
        return
    
    # Focus on key RFID features
    key_features = [col for col in feature_cols if any(x in col for x in ['rssi_mean', 'phase_mean', 'rssi_std', 'phase_std'])]
    
    correlations = {}
    for feature in key_features:
        if feature in synthetic_df.columns:
            corr = synthetic_df['vwc'].corr(synthetic_df[feature])
            correlations[feature] = corr
    
    print(f"  VWC correlations with key features:")
    for feature, corr in sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True):
        direction = "📉" if corr < 0 else "📈"
        print(f"    {direction} {feature}: {corr:.3f}")
    
    # Analyze VWC vs distance effects
    if len(synthetic_df) > 0:
        print(f"\n  VWC vs Distance analysis:")
        for vwc in sorted(synthetic_df['vwc'].unique())[:5]:  # Top 5 VWC levels
            subset = synthetic_df[synthetic_df['vwc'] == vwc]
            if len(subset) > 0:
                mean_rssi = subset[[c for c in key_features if 'rssi_mean' in c]].mean().mean()
                mean_distance = subset['distance'].mean()
                print(f"    VWC {vwc:.2f}: avg_distance={mean_distance:.2f}m, avg_rssi={mean_rssi:.2f}dBm")
    
    return correlations

# =================================================================================================================================== #
# ----------------------------------------------------------- MAIN FUNCTION --------------------------------------------------------- #
def main():
    """Main function to test multi-VWC synthetic data generation and effects."""
    print("="*80)
    print("MULTI-VWC SYNTHETIC DATA GENERATION TEST")
    print("="*80)
    
    # Configuration
    TAG_ID = "000833b2ddd9014000000000"
    BASE_DATA_PATH = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data"
    
    try:
        # Step 1: Load base real data
        print("Loading base real data...")
        data_dir = f"{BASE_DATA_PATH}/01-Distance-No-Obstacle-29p2dBm"
        
        if not os.path.exists(data_dir):
            print(f"❌ Base data directory not found: {data_dir}")
            return None
            
        measurements_df = dm.load_measurements(data_dir, False)
        measurements_df['power_dbm'] = 29.2
        
        print(f"Loaded {len(measurements_df)} base measurements")
        
        # Build features
        features_df, feature_cols = ppe.build_snapshot_features(
            measurements_df, 
            tag_filter=TAG_ID, 
            include_moisture_features=False  # Start without moisture features
        )
        
        print(f"Built {len(features_df)} snapshots with {len(feature_cols)} features")
        print(f"Feature columns: {feature_cols[:5]}..." + (f" (+{len(feature_cols)-5} more)" if len(feature_cols) > 5 else ""))
        
        # Step 2: Load multi-moisture reference data (if available)
        multi_moisture_ref = load_multi_moisture_reference_data(BASE_DATA_PATH)
        
        # Step 3: Test single VWC generation
        synthetic_single, single_report = test_single_vwc_generation(features_df, feature_cols, vwc_level=0.12)
        
        # Step 4: Test multi-VWC generation
        synthetic_multi, multi_real = test_multi_vwc_generation(features_df, feature_cols)
        
        # Step 5: Test controlled experiment
        synthetic_controlled = test_controlled_vwc_experiment(features_df, feature_cols)
        
        # Step 6: Analyze VWC effects
        print(f"\n🔍 ANALYZING VWC EFFECTS ON FEATURES")
        
        correlations_multi = analyze_vwc_effects_on_features(synthetic_multi, feature_cols)
        correlations_controlled = analyze_vwc_effects_on_features(synthetic_controlled, feature_cols)
        
        # Step 7: Test NN performance with different synthetic datasets
        print(f"\n🧠 TESTING NN PERFORMANCE WITH VWC-AWARE SYNTHETIC DATA")
        
        all_results = []
        
        # Test with single VWC synthetic data
        results_single = test_nn_performance_with_vwc_synthetic(
            features_df, feature_cols, synthetic_single, "Single VWC (12%)"
        )
        all_results.extend(results_single)
        
        # Test with multi-VWC synthetic data
        results_multi = test_nn_performance_with_vwc_synthetic(
            features_df, feature_cols, synthetic_multi, "Multi-VWC (0-20%)"
        )
        all_results.extend(results_multi)
        
        # Test with controlled experiment data
        results_controlled = test_nn_performance_with_vwc_synthetic(
            features_df, feature_cols, synthetic_controlled, "Controlled Experiment"
        )
        all_results.extend(results_controlled)
        
        # Step 8: Summary and comparison
        print(f"\n📋 PERFORMANCE SUMMARY")
        print("="*80)
        
        results_df = pd.DataFrame([r for r in all_results if 'error' not in r])
        
        if len(results_df) > 0:
            # Group by test type and scenario
            summary = results_df.groupby(['test_name', 'scenario']).agg({
                'test_mae': 'mean',
                'test_rmse': 'mean',
                'n_samples': 'first'
            }).round(4)
            
            print(summary.to_string())
            
            # Find best performing configurations
            print(f"\n🏆 BEST PERFORMING CONFIGURATIONS:")
            best_mae = results_df.loc[results_df['test_mae'].idxmin()]
            print(f"Lowest Test MAE: {best_mae['test_mae']:.4f}m ({best_mae['test_name']} - {best_mae['scenario']})")
            
            best_rmse = results_df.loc[results_df['test_rmse'].idxmin()]
            print(f"Lowest Test RMSE: {best_rmse['test_rmse']:.4f}m ({best_rmse['test_name']} - {best_rmse['scenario']})")
            
            # Compare synthetic vs real-only performance
            print(f"\n📊 SYNTHETIC DATA IMPACT:")
            for test_name in results_df['test_name'].unique():
                test_subset = results_df[results_df['test_name'] == test_name]
                
                real_only = test_subset[test_subset['scenario'] == 'Real Only']
                synthetic_only = test_subset[test_subset['scenario'] == 'Synthetic Only']
                combined = test_subset[test_subset['scenario'] == 'Real + Synthetic']
                
                print(f"\n  {test_name}:")
                if not real_only.empty:
                    print(f"    Real Only MAE: {real_only['test_mae'].iloc[0]:.4f}m")
                if not synthetic_only.empty:
                    print(f"    Synthetic Only MAE: {synthetic_only['test_mae'].iloc[0]:.4f}m")
                if not combined.empty:
                    print(f"    Combined MAE: {combined['test_mae'].iloc[0]:.4f}m")
        
        # Step 9: Save results
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        
        # Save synthetic datasets
        synthetic_single.to_csv(f"synthetic_single_vwc_{timestamp}.csv", index=False)
        synthetic_multi.to_csv(f"synthetic_multi_vwc_{timestamp}.csv", index=False)
        synthetic_controlled.to_csv(f"synthetic_controlled_vwc_{timestamp}.csv", index=False)
        
        # Save results
        if len(results_df) > 0:
            results_df.to_csv(f"vwc_synthetic_test_results_{timestamp}.csv", index=False)
        
        print(f"\n💾 Results saved with timestamp {timestamp}")
        
        # Step 10: Create visualization (if matplotlib available)
        try:
            create_vwc_analysis_plots(synthetic_multi, synthetic_controlled, feature_cols, timestamp)
        except ImportError:
            print("Matplotlib not available - skipping plots")
        except Exception as e:
            print(f"Error creating plots: {e}")
        
        print(f"\n✅ MULTI-VWC SYNTHETIC DATA TEST COMPLETE!")
        
        return {
            'synthetic_single': synthetic_single,
            'synthetic_multi': synthetic_multi,
            'synthetic_controlled': synthetic_controlled,
            'results': all_results,
            'correlations_multi': correlations_multi,
            'correlations_controlled': correlations_controlled
        }
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_vwc_analysis_plots(synthetic_multi, synthetic_controlled, feature_cols, timestamp):
    """Create visualization plots for VWC analysis."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Multi-VWC Synthetic Data Analysis', fontsize=16)
    
    # Plot 1: VWC distribution
    axes[0,0].hist(synthetic_multi['vwc'], bins=20, alpha=0.7, color='blue', edgecolor='black')
    axes[0,0].set_xlabel('VWC Level')
    axes[0,0].set_ylabel('Count')
    axes[0,0].set_title('VWC Distribution')
    axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: Distance vs VWC
    scatter = axes[0,1].scatter(synthetic_multi['distance'], synthetic_multi['vwc'], 
                               alpha=0.6, c=synthetic_multi['vwc'], cmap='viridis')
    axes[0,1].set_xlabel('Distance (m)')
    axes[0,1].set_ylabel('VWC Level')
    axes[0,1].set_title('Distance vs VWC')
    plt.colorbar(scatter, ax=axes[0,1])
    
    # Plot 3: RSSI vs VWC (if available)
    rssi_cols = [c for c in feature_cols if 'rssi_mean' in c]
    if rssi_cols and rssi_cols[0] in synthetic_multi.columns:
        axes[0,2].scatter(synthetic_multi['vwc'], synthetic_multi[rssi_cols[0]], alpha=0.6)
        axes[0,2].set_xlabel('VWC Level')
        axes[0,2].set_ylabel('RSSI (dBm)')
        axes[0,2].set_title('RSSI vs VWC')
        axes[0,2].grid(True, alpha=0.3)
    else:
        axes[0,2].text(0.5, 0.5, 'No RSSI data', ha='center', va='center', transform=axes[0,2].transAxes)
        axes[0,2].set_title('RSSI vs VWC (No Data)')
    
    # Plot 4: Controlled experiment heatmap
    if len(synthetic_controlled) > 0:
        pivot = synthetic_controlled.groupby(['distance', 'vwc']).size().reset_index(name='count')
        heatmap_data = pivot.pivot(index='vwc', columns='distance', values='count')
        sns.heatmap(heatmap_data, annot=True, fmt='d', ax=axes[1,0], cmap='Blues')
        axes[1,0].set_title('Controlled Experiment Coverage')
    else:
        axes[1,0].text(0.5, 0.5, 'No controlled data', ha='center', va='center', transform=axes[1,0].transAxes)
    
    # Plot 5: Feature correlation with VWC
    correlations = {}
    key_features = [c for c in feature_cols if any(x in c for x in ['rssi_mean', 'phase_mean'])[:5]]  # Top 5
    for feature in key_features:
        if feature in synthetic_multi.columns:
            correlations[feature.replace('_', '\n')] = synthetic_multi['vwc'].corr(synthetic_multi[feature])
    
    if correlations:
        features = list(correlations.keys())
        corr_values = list(correlations.values())
        colors = ['red' if x < 0 else 'green' for x in corr_values]
        
        axes[1,1].bar(range(len(features)), corr_values, color=colors, alpha=0.7)
        axes[1,1].set_xticks(range(len(features)))
        axes[1,1].set_xticklabels(features, rotation=45, ha='right', fontsize=8)
        axes[1,1].set_ylabel('Correlation with VWC')
        axes[1,1].set_title('Feature-VWC Correlations')
        axes[1,1].grid(True, alpha=0.3)
        axes[1,1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Plot 6: Distance distribution by VWC level
    vwc_levels = sorted(synthetic_multi['vwc'].unique())[:5]  # Top 5 levels
    for i, vwc in enumerate(vwc_levels):
        subset = synthetic_multi[synthetic_multi['vwc'] == vwc]['distance']
        axes[1,2].hist(subset, bins=15, alpha=0.7, label=f'VWC {vwc:.2f}', 
                      color=plt.cm.viridis(i/len(vwc_levels)))
    axes[1,2].set_xlabel('Distance (m)')
    axes[1,2].set_ylabel('Count')
    axes[1,2].set_title('Distance Distribution by VWC')
    axes[1,2].legend(fontsize=8)
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'vwc_analysis_plots_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📊 Analysis plots saved as vwc_analysis_plots_{timestamp}.png")

# =================================================================================================================================== #
# --------------------------------------------------------- SCRIPT EXECUTION -------------------------------------------------------- #
if __name__ == "__main__":
    results = main()