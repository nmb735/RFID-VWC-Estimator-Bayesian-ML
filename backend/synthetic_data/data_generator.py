import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.linear_model import LinearRegression
from typing import Dict, Tuple, List, Optional
import sys
import os
import warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import feature_engineering.data_manager as dm


# What the code does conceptually:

# 1. LEARN PRIORS FROM REAL DATA
# ----------------------------
# Instead of assuming distributions, we estimate them:
# - Feature correlations: Σ (covariance matrix)
# - Path loss parameters: n (exponent), A (intercept)
# These become our "Bayesian priors"

# 2. HIERARCHICAL MODEL
# ---------------------
# Level 1 (Hyperparameters): n ~ N(μ_n, σ_n²), A ~ N(μ_A, σ_A²)
# Level 2 (Physics): RSSI(d) = A - 10*n*log₁₀(d) + ε
# Level 3 (Observations): Features ~ MVN(μ, Σ) modified by physics

# 3. SAMPLING PROCESS
# ------------------
# For each synthetic sample:
#   1. Sample distance: d ~ Uniform(d_min, d_max)
#   2. Sample path loss params: n, A from priors
#   3. Sample correlated features: X ~ MVN(μ, Σ)
#   4. Apply physics constraints to RSSI/phase
#   5. Add measurement noise


# Bayesian Networks (DAG + CPD)
#-----------------------------------
# Example structure:
# Distance → RSSI → Phase
#     ↓
# Obstacle → Noise

# Pros: Explicit causal relationships
# Cons: Need to specify all conditional dependencies manually
# Similarity: Both learn condutuinal distributions from data
# Difference: The approach uses physics equations directñy instead of discrete CPDs
# Advantage: RFID follows continuous physics laws, not discrete states


# DataSynthesizer (Univariate Sampling)
#-----------------------------------
# 1. Fit marginal distributions: P(RSSI), P(Phase), P(Distance)
# 2. Learn correlations between pairs
# 3. Sample independently then correlate

# Problem: Ignores physics! Might generate RSSI=-20dBm at d=10m
# Similarity: Both use statistical distributions
# Difference: You enforce physics constraints during generation
# Advantage:Guarantees physically plausible samples

"""
Summary
Your approach IS Bayesian because:

✅ You learn prior distributions from data
✅ You sample from these priors to generate new data
✅ You incorporate uncertainty through noise models
It's BETTER than standard Bayesian Networks because:

✅ Uses continuous physics equations, not discrete CPDs
✅ Preserves feature correlations via multivariate sampling
✅ Blends statistical learning with domain knowledge
It's similar to:

Physics-Informed GANs (but simpler, no neural nets)
Conditional VAEs (but explicit, not learned encoding)
Hybrid Bayesian-Physics models (exactly what you have!)
"""

class BayesianRFIDDataGenerator:
    """
    Physics-informed Bayesian generator for RFID synthetic data with VWC modeling.
    
    Hierarchical Bayesian Model:
    ===========================
    
    Priors (learned from real data):
    --------------------------------
    - Feature correlations: P(X) ~ MVN(μ_X, Σ_X)
    - Path loss params: n ~ N(μ_n, σ_n²), A ~ N(μ_A, σ_A²)
    - VWC attenuation: α_vwc ~ N(μ_α, σ_α²)
    
    Generative Process:
    ------------------
    1. Sample distance: d ~ Uniform(d_min, d_max)
    2. Sample VWC: θ ~ Uniform(θ_min, θ_max)
    3. Sample physics params: n, A, α from priors
    4. Compute physics models:
       - RSSI_distance = A - 10*n*log₁₀(d)
       - RSSI_vwc_attenuation = -α*θ
       - RSSI_total = RSSI_distance + RSSI_vwc_attenuation + ε
       - Phase = 2π*d/λ + ε_phase(θ)  [VWC increases phase noise]
    5. Blend with learned correlations
    """
    
    def __init__(self, real_data_df: pd.DataFrame, feature_cols: List[str], 
                 vwc_column: Optional[str] = None):
        """
        Initialize the Bayesian RFID data generator.
        
        Parameters:
            - real_data_df: DataFrame with real measurements (output of build_snapshot_features)
            - feature_cols: List of feature column names
            - vwc_column: Name of VWC column in real_data_df (if available, e.g., 'obstacle' 
                         containing moisture levels like 'dry', 'medium', 'wet')
        """
        self.feature_cols = feature_cols
        self.real_data = real_data_df
        self.vwc_column = vwc_column
        self.has_vwc_data = vwc_column is not None and vwc_column in real_data_df.columns
        
        # Learn priors from real data
        self._fit_priors()
    
    def _fit_priors(self):
        """
        Learn Bayesian priors from real data.
        
        This estimates:
        1. Feature mean and covariance (for correlation structure)
        2. Path loss model parameters (n, A)
        3. VWC attenuation coefficient (if VWC data available)
        4. Noise characteristics
        """
        X_real = self.real_data[self.feature_cols].values
        y_real = self.real_data['distance'].values

        # Remove any NaN/Inf from real data
        X_real = np.nan_to_num(X_real, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Prior 1: Multivariate Normal for feature correlations
        self.feature_mean = X_real.mean(axis=0)
        raw_cov = np.cov(X_real.T)
        eigvals = np.linalg.eigvalsh(raw_cov)
        reg_strength = max(0.01 * np.median(eigvals), 1e-3)
        self.feature_cov = raw_cov + reg_strength * np.eye(len(self.feature_cols))

        # Verify positive definiteness
        try:
            np.linalg.cholesky(self.feature_cov)
        except np.linalg.LinAlgError:
            warnings.warn("Covariance is not positive definite. Applying eigenvalue clipping.")
            eigvals, eigvecs = np.linalg.eigh(self.feature_cov)
            min_eigval = max(1e-2, 0.01 * np.max(eigvals))
            eigvals = np.maximum(eigvals, min_eigval)
            self.feature_cov = eigvecs @ np.diag(eigvals) @ eigvecs.T
        
        # Prior 2: Path loss model parameters from RSSI vs distance regression
        rssi_cols = [c for c in self.feature_cols if 'rssi_mean' in c]
        if rssi_cols:
            rssi_real = X_real[:, [self.feature_cols.index(c) for c in rssi_cols]].mean(axis=1)
            log_dist = np.log10(y_real + 1e-3)
            
            reg = LinearRegression()
            reg.fit(log_dist.reshape(-1, 1), rssi_real)
            
            self.path_loss_exponent_mean = -reg.coef_[0] / 10.0
            self.path_loss_intercept_mean = reg.intercept_
            self.path_loss_exponent_std = 0.5
            self.path_loss_intercept_std = 3.0
            
            # Estimate RSSI noise from residuals
            rssi_pred = reg.predict(log_dist.reshape(-1, 1))
            self.rssi_noise_std = float(np.std(rssi_real - rssi_pred))
        else:
            # Fallback to free-space values
            self.path_loss_exponent_mean = 2.0
            self.path_loss_intercept_mean = -30.0
            self.path_loss_exponent_std = 0.5
            self.path_loss_intercept_std = 5.0
            self.rssi_noise_std = 2.0
        
        # Prior 3 - VWC attenuation (no nested import)
        if self.has_vwc_data:
            vwc_vals = self.real_data[self.vwc_column].dropna().values
            
            if len(vwc_vals) > 0 and rssi_cols:
                # Estimate VWC attenuation from residuals
                rssi_real = X_real[:, [self.feature_cols.index(c) for c in rssi_cols]].mean(axis=1)
                rssi_predicted_from_distance = (self.path_loss_intercept_mean - 
                                               10 * self.path_loss_exponent_mean * np.log10(y_real + 1e-3))
                rssi_residual = rssi_real - rssi_predicted_from_distance
                
                # Align with VWC values
                vwc_aligned = self.real_data[self.vwc_column].fillna(0).values
                
                # Fit: RSSI_residual = -α * VWC (using already imported LinearRegression)
                reg_vwc = LinearRegression()
                reg_vwc.fit(vwc_aligned.reshape(-1, 1), rssi_residual)
                
                self.vwc_attenuation_coeff_mean = -reg_vwc.coef_[0]
                self.vwc_attenuation_coeff_std = 0.1
                
                print(f"Learned VWC attenuation: {self.vwc_attenuation_coeff_mean:.3f} dB per % VWC")
            else:
                self.vwc_attenuation_coeff_mean = 0.2
                self.vwc_attenuation_coeff_std = 0.1
                if len(vwc_vals) == 0:
                    print("Warning: VWC column exists but has no valid values.")
        else:
            # No VWC data provided
            self.vwc_attenuation_coeff_mean = 0.2
            self.vwc_attenuation_coeff_std = 0.1
        
        # Prior 4: Phase noise characteristics
        phase_std_cols = [c for c in self.feature_cols if 'phase_std' in c]
        if phase_std_cols:
            phase_std_real = X_real[:, [self.feature_cols.index(c) for c in phase_std_cols]].mean(axis=1)
            self.phase_noise_base = float(np.median(phase_std_real))
        else:
            self.phase_noise_base = 0.3
        
        print(f"Learned priors:")
        print(f"  - Path loss exponent: n = {self.path_loss_exponent_mean:.2f} ± {self.path_loss_exponent_std:.2f}")
        print(f"  - Path loss intercept: A = {self.path_loss_intercept_mean:.2f} ± {self.path_loss_intercept_std:.2f}")
        print(f"  - RSSI noise std: {self.rssi_noise_std:.2f} dB")
        print(f"  - Phase noise base: {self.phase_noise_base:.3f} rad")
    
    def generate_synthetic_snapshots(self, 
                                    n_samples: int, 
                                    distance_range: Tuple[float, float] = (0.5, 6.0),
                                    vwc_range: Tuple[float, float] = (5.0, 40.0),
                                    physics_weight: float = 0.7,
                                    noise_scale: float = 1.0,
                                    include_vwc_label: bool = True) -> pd.DataFrame:
        """
        Generate synthetic RFID snapshots using Bayesian sampling.
        
        Parameters:
            - n_samples: Number of synthetic snapshots to generate
            - distance_range: (min_distance, max_distance) in meters
            - vwc_range: (min_vwc, max_vwc) in percentage
            - physics_weight: Weight for physics model vs learned correlations (0-1)
            - noise_scale: Multiplier for measurement noise
            - include_vwc_label: Whether to include 'vwc' column in output
        
        Returns:
            - DataFrame with synthetic snapshots (same format as real data)
        """
        synthetic_rows = []
        
        # Get average wavelength from real data (or use most common frequency)
        if 'wavelength' in self.real_data.columns:
            wavelength = self.real_data['wavelength'].mean()
        else:
            # Fallback: assume 915 MHz (US RFID frequency)
            wavelength = dm.get_lambda(dm.MHz_to_Hz(915.0))
        
        for _ in range(n_samples):
            # 1. Sample distance uniformly
            distance = np.random.uniform(*distance_range)
            
            # 2. Sample VWC uniformly
            vwc = np.random.uniform(*vwc_range)
            
            # 3. Sample path loss parameters from learned priors
            n = np.random.normal(self.path_loss_exponent_mean, self.path_loss_exponent_std)
            A = np.random.normal(self.path_loss_intercept_mean, self.path_loss_intercept_std)
            
            # 4. Sample VWC attenuation coefficient
            alpha_vwc = np.random.normal(self.vwc_attenuation_coeff_mean, 
                                        self.vwc_attenuation_coeff_std)
            
            # 5. Sample correlated features from learned distribution
            features = multivariate_normal.rvs(mean=self.feature_mean, cov=self.feature_cov)
            
            # Ensure features is 1D array
            if features.ndim == 0:
                features = np.array([features])

            # 6. Compute physics models
            log_dist = np.log10(distance + 1e-3)
            rssi_distance = A - 10 * n * log_dist  # Free-space path loss
            rssi_vwc_attenuation = -alpha_vwc * vwc  # VWC causes additional loss
            rssi_physics = rssi_distance + rssi_vwc_attenuation
            
            # Phase model
            phase_physics = 2 * np.pi * distance / wavelength
            
            # VWC effect on phase: increases instability (multipath)
            phase_noise_vwc = self.phase_noise_base * (1 + 0.01 * vwc)
            
            # 7. Apply physics constraints to features
            for i, col in enumerate(self.feature_cols):
                if 'rssi_mean' in col:
                    # Blend physics model with learned correlations
                    features[i] = (physics_weight * rssi_physics + 
                                  (1 - physics_weight) * features[i] +
                                  np.random.normal(0, noise_scale * self.rssi_noise_std))
                    features[i] = np.clip(features[i], -90, -10)  # Realistic RSSI range
                
                elif 'phase_mean' in col:
                    # Phase is primarily physics-driven
                    features[i] = (phase_physics + 
                                  np.random.normal(0, noise_scale * 0.5))
                    features[i] = features[i] % (2 * np.pi)  # Wrap phase to [0, 2π]
                
                elif 'phase_std' in col:
                    # VWC increases phase instability
                    features[i] = (abs(features[i]) * 0.3 +  # Use 30% of learned correlation
                                  phase_noise_vwc * noise_scale)
                    features[i] = np.clip(features[i], 0, 2.0)  # Reasonable phase noise
                
                elif 'rssi_std' in col:
                    # Keep realistic positive variance
                    features[i] = abs(features[i]) + np.random.exponential(noise_scale * 0.5)
                    features[i] = np.clip(features[i], 0, 10.0)  # Max RSSI variance
                
                elif 'phase_sin' in col or 'phase_cos' in col:
                    # Recompute from phase_mean
                    phase_idx = [j for j, c in enumerate(self.feature_cols) if 'phase_mean' in c]
                    if phase_idx:
                        phase_val = features[phase_idx[0]]
                        if 'sin' in col:
                            features[i] = np.sin(phase_val)
                        else:
                            features[i] = np.cos(phase_val)
            
            # 8. Create data row
            row = dict(zip(self.feature_cols, features))
            row['distance'] = distance
            if include_vwc_label:
                row['vwc'] = vwc
            row['obstacle'] = 'synthetic'
            
            synthetic_rows.append(row)

        synthetic_df = pd.DataFrame(synthetic_rows)

        # POST-GENERATION CLEANING
        # Remove outliers using IQR method
        for col in self.feature_cols:
            if col in synthetic_df.columns:
                Q1 = self.real_data[col].quantile(0.01)
                Q3 = self.real_data[col].quantile(0.99)
                synthetic_df[col] = synthetic_df[col].clip(Q1, Q3)
                
                # Replace NaN/Inf
                synthetic_df[col].replace([np.inf, -np.inf], np.nan, inplace=True)
                synthetic_df[col].fillna(self.real_data[col].median(), inplace=True)
        
        # Final covariance check
        syn_cov = np.cov(synthetic_df[self.feature_cols].T)
        min_eigval = np.min(np.linalg.eigvalsh(syn_cov))
        
        if min_eigval < 1e-6:
            warnings.warn(f"Synthetic covariance has small eigenvalue ({min_eigval:.2e}). Adding stabilization noise.")
            for col in self.feature_cols:
                noise = np.random.normal(0, 1e-5 * synthetic_df[col].std(), size=len(synthetic_df))
                synthetic_df[col] += noise
        
        return synthetic_df
    
    def generate_controlled_experiment(self, 
                                      distances: List[float], 
                                      vwc_levels: List[float],
                                      samples_per_condition: int = 10) -> pd.DataFrame:
        """
        Generate synthetic data for controlled experiments.
        
        Useful for validating that NN can separate distance from VWC effects.
        
        Parameters:
            - distances: List of distances to test (e.g., [0.5, 1.0, 2.0, 4.0])
            - vwc_levels: List of VWC levels to test (e.g., [5, 15, 25, 35])
            - samples_per_condition: Number of samples per (distance, VWC) pair
        
        Returns:
            - DataFrame with systematic variation of distance and VWC
        """
        synthetic_rows = []
        
        wavelength = self.real_data['wavelength'].mean()
        
        for distance in distances:
            for vwc in vwc_levels:
                for _ in range(samples_per_condition):
                    # Sample physics parameters with small variation
                    n = np.random.normal(self.path_loss_exponent_mean, 0.1)  # Less variance
                    A = np.random.normal(self.path_loss_intercept_mean, 0.5)
                    alpha_vwc = np.random.normal(self.vwc_attenuation_coeff_mean, 0.05)
                    
                    # Compute physics
                    rssi_distance = A - 10 * n * np.log10(distance + 1e-3)
                    rssi_vwc = -alpha_vwc * vwc
                    rssi_total = rssi_distance + rssi_vwc + np.random.normal(0, self.rssi_noise_std)
                    
                    phase_mean = 2 * np.pi * distance / wavelength
                    phase_std = self.phase_noise_base * (1 + 0.01 * vwc)
                    
                    # Sample features
                    features = multivariate_normal.rvs(mean=self.feature_mean, cov=self.feature_cov)
                    
                    # Override RSSI and phase features
                    for i, col in enumerate(self.feature_cols):
                        if 'rssi_mean' in col:
                            features[i] = rssi_total + np.random.normal(0, 1.0)
                        elif 'phase_mean' in col:
                            features[i] = phase_mean + np.random.normal(0, 0.3)
                        elif 'phase_std' in col:
                            features[i] = phase_std
                    
                    row = dict(zip(self.feature_cols, features))
                    row['distance'] = distance
                    row['vwc'] = vwc
                    row['obstacle'] = f'vwc_{vwc:.0f}%'
                    synthetic_rows.append(row)
        
        return pd.DataFrame(synthetic_rows)