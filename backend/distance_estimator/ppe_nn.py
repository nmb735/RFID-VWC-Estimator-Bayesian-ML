# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Physics-aware Neural Network for Distance Estimation. This module defines a neural network architecture that incorporates           #
# physical principles into its design to enhance distance estimation accuracy. It leverages domain knowledge to inform the network's  #
# structure and training process.                                                                                                     #
#                                                                                                                                     #
# The pipeline is as follows:                                                                                                         #
#       1. Load a measurements DataFrame.                                                                                             #
#       2. Build snapshot-level features (per distance, per file, per moist level, etc.).                                             #
#       3. Train a tiny NN on GPU.                                                                                                    #
#       4. Output: trained model + feature normalization stats for MCU deployment.                                                    #
# =================================================================================================================================== #

import sys
import os
# Add the backend directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import os                                                          # For operating system functionalities.                            #
import torch                                                       # For tensor operations and neural network functionalities.        #           
import torch.nn                         as nn                      # For building neural network architectures.                       #
import torch.nn.functional              as F                       # For activation functions and other neural network utilities.     #
import numpy                            as np                      # For numerical operations.                                        #
import pandas                           as pd                      # For data manipulation and analysis.                              #
import scipy.constants                  as sc                      # For physical constants like speed of light.                      #
import feature_engineering.data_manager as dm                      # Custom data manager for handling dataset operations.             #
import synthetic_data.data_generator    as sdg                     # For generating synthetic data samples.                           #
import synthetic_data.data_validation   as sdv                     # For validating synthetic data quality.                           #
from typing                             import Tuple               # For type hinting.                                                #
from typing                             import List                # For type hinting.                                                #
from typing                             import Dict                # For type hinting.                                                #
from typing                             import Optional            # For type hinting.                                                #
from torch.utils.data                   import Dataset             # For creating custom datasets for training and validation.        #
from torch.utils.data                   import DataLoader          # For creating data loaders for training and validation.           #
from sklearn.model_selection            import train_test_split    # For splitting dataset into training and validation sets.         #
from sklearn.metrics                    import mean_squared_error  # Mean Squared Error (MSE) metrics for validation.                 #
from sklearn.metrics                    import mean_absolute_error # Mean Absolute Error (MAE) metrics for validation.                #
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------- FEATURE ENGINEERING ------------------------------------------------------- #
def build_snapshot_features(measurement_df: pd.DataFrame, tag_filter: Optional[str] = None, 
                            group_by: Optional[List[str]] = None) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build snapshot-level features for the distance estimation NN (Physical Parameter Extraction NN).

    Each snapshot is a group of raw measurements (multiple reads) taken under the same conditions: same distance,
    same moisture level, same tag, and same experiment file.

    For each snapshot, we compute:

        - Per-antenna (i = 1, 2):
            - Mean Signal Strength (RSSI_i)
            - Std. Signal Strength (RSSI_std_i)
            - Unwrapped Phase Mean (Phase_i)
            - Std. Unwrapped Phase (Phase_std_i)
            - Sine and Cosine of Phase (Phase_sin_i, Phase_cos_i)
            - Transmission Power

        - Cross-antenna:
            - Difference in Mean RSSI between antennas (RSSI_diff)
            - Difference in Unwrapped Phase between antennas (Phase_diff)
            - Average RSSI across antennas (RSSI_avg)
            - Average Unwrapped Phase across antennas (Phase_avg)

        - Frequency Features:
            - Frequency (one-hot encoded for discrete channels)
            - Wavelength

    Parameters:
        - measurement_df [pd.DataFrame]: Raw measurements with columns: ['peakRssi', 'phase', 'channel', 'antenna', 'power_dbm', 
                                                                         'idHex', 'obstacle', 'distance', 'filename']
        - tag_filter     [Optional[str]]: If provided, filter the DataFrame to include only rows with this tag.
        - group_by       [Optional[List[str]]]: List of columns to group by. A reasonable default is: ['distance', 'obstacle', 'filename']

    Returns:
        - features_df  [pd.DataFrame] : DataFrame where each row is a snapshot and columns are distance (target), obstacle, features.
        - feature_cols [List[str]]    : Names of feature columns (in the order they appear).
    """
    # STEP 1: Create a copy of the input DataFrame to avoid modifying the original data.
    df = measurement_df.copy()

    # STEP 2: Column Normalization (rename columns for consistency).
    col_map = {'peakRssi':'rssi', 'idHex': 'EPC'}
    df.rename(columns=col_map, inplace=True)
    
    # Verify all required columns are present
    required_cols = ['rssi', 'phase', 'channel', 'antenna', 'power_dbm', 'EPC', 'obstacle', 'distance', 'filename']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: '{col}' in DataFrame. Available columns: {df.columns.tolist()}")
    has_vwc = 'vwc' in df.columns and df['vwc'].notna().any()
    # STEP 3: (Optional) Filter by tag
    if tag_filter is not None:
        df = df[df['EPC'].str.strip() == tag_filter.strip()].copy()

    # STEP 4: (Optional) Define grouping columns
    if group_by is None:
        if "filename" in df.columns:
            group_by = ["distance", "obstacle", "EPC", "filename", "channel"]
        else:
            # Fallback: no filename; just group by distance + obstacle + EPC + channel
            group_by = ["distance", "obstacle", "EPC", "channel"]

    # STEP 5: Get unique frequency channels for one-hot encoding
    unique_channels = sorted(df['channel'].unique())
    
    # STEP 6: Group by the specified columns to create snapshots
    rows: List[Dict] = []
    for group_keys, group in df.groupby(group_by):
        # Extract grouping values
        group_dict = dict(zip(group_by, group_keys))

        distance = float(group_dict['distance'])
        obstacle = group_dict['obstacle']
        channel = group_dict['channel']

        # Frequency Features
        freq_mhz = float(channel)
        freq_hz  = dm.MHz_to_Hz(freq_mhz)
        lam      = dm.get_lambda(freq_hz)

        feature_row: Dict[str, float] = {
            'distance': distance,
            'obstacle': obstacle,
            'wavelength': lam
        }

        if has_vwc:
            vwc_vals = group['vwc'].dropna()
            if len(vwc_vals) > 0:
                feature_row['vwc'] = float(vwc_vals.mean())
            else:
                feature_row['vwc'] = 0.0

        # One-hot encode frequency channels
        for ch in unique_channels:
            feature_row[f'freq_ch_{ch:.1f}'] = 1.0 if ch == channel else 0.0

        # Per-antenna features
        antenna_features_complete = True
        for ant in [1, 2]:
            group_ant = group[group['antenna'] == ant]
            if len(group_ant) == 0:
                antenna_features_complete = False
                break
            
            # RSSI Features
            rssi_vals = group_ant['rssi'].values.astype(float)
            rssi_mean = float(np.mean(rssi_vals))
            rssi_std  = float(np.std(rssi_vals))
            
            # Phase Features
            phase_degs = group_ant['phase'].values.astype(float)
            phase_rads = np.deg2rad(phase_degs)
            phase_unwrapped = np.unwrap(phase_rads)
            phase_mean = float(np.mean(phase_unwrapped))
            phase_std  = float(np.std(phase_unwrapped))
            phase_sin  = float(np.sin(phase_mean))
            phase_cos  = float(np.cos(phase_mean))
            
            # Transmission Power
            tx_power = float(group_ant['power_dbm'].mean())

            # Store features
            feature_row[f"rssi_mean_a{ant}"]    = rssi_mean
            feature_row[f"rssi_std_a{ant}"]     = rssi_std
            feature_row[f"phase_mean_a{ant}"]   = phase_mean
            feature_row[f"phase_std_a{ant}"]    = phase_std
            feature_row[f"phase_sin_a{ant}"]    = phase_sin
            feature_row[f"phase_cos_a{ant}"]    = phase_cos
            feature_row[f"tx_power_a{ant}"]     = tx_power

        # Skip this snapshot if we don't have both antennas
        if not antenna_features_complete:
            continue

        # Cross-antenna features (only after both antennas are processed)
        if not all(key in feature_row for key in ['rssi_mean_a1', 'rssi_mean_a2', 'phase_mean_a1', 'phase_mean_a2']):
            continue
        
        feature_row['rssi_diff']  = feature_row['rssi_mean_a1'] - feature_row['rssi_mean_a2']
        feature_row['phase_diff'] = feature_row['phase_mean_a1'] - feature_row['phase_mean_a2']
        feature_row['rssi_avg']   = 0.5 * (feature_row['rssi_mean_a1'] + feature_row['rssi_mean_a2'])
        feature_row['phase_avg']  = 0.5 * (feature_row['phase_mean_a1'] + feature_row['phase_mean_a2'])

        # Append the feature row to the list
        rows.append(feature_row)

    # STEP 7: Build the final DataFrame
    features_df = pd.DataFrame(rows)
    
    # Define feature columns (exclude target and metadata)
    feature_cols = [col for col in features_df.columns if col not in ['distance', 'obstacle', 'vwc']]

    return features_df, feature_cols

def add_physics_informed_features(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add physics-informed features to help NN separate distance from VWC effects.
    
    These features are designed to exploit physical differences:
    - Distance affects RSSI via path loss (proportional to log(d))
    - VWC affects phase stability (increases phase_std)
    - VWC causes excess attenuation beyond free-space model
    
    Parameters:
        - features_df: DataFrame from build_snapshot_features()
    
    Returns:
        - Enhanced DataFrame with additional physics-informed features
    """
    df = features_df.copy()
    
    # 1. Phase Stability Indicator (VWC proxy)
    # High phase_std suggests moisture/multipath
    df['phase_stability_a1'] = 1.0 / (df['phase_std_a1'] + 1e-6)
    df['phase_stability_a2'] = 1.0 / (df['phase_std_a2'] + 1e-6)
    df['phase_stability_avg'] = 0.5 * (df['phase_stability_a1'] + df['phase_stability_a2'])
    
    # 2. Theoretical Free-Space Path Loss (distance baseline)
    # PL_free = 20*log10(4*π*d/λ)
    # We compute what RSSI should be in free space
    freq_hz = sc.speed_of_light / df['wavelength']
    df['free_space_path_loss'] = 20 * np.log10(4 * np.pi * freq_hz / sc.speed_of_light)
    
    # 3. RSSI Deviation from Free Space (VWC attenuation indicator)
    # If actual RSSI is lower than expected, it's due to VWC
    df['rssi_excess_loss_a1'] = df['rssi_mean_a1'] - df['free_space_path_loss']
    df['rssi_excess_loss_a2'] = df['rssi_mean_a2'] - df['free_space_path_loss']
    df['rssi_excess_loss_avg'] = 0.5 * (df['rssi_excess_loss_a1'] + df['rssi_excess_loss_a2'])
    
    # 4. RSSI-to-Phase Coupling (distance indicator)
    # Both change with distance, but phase changes faster
    df['rssi_phase_coupling_a1'] = df['rssi_mean_a1'] / (abs(df['phase_mean_a1']) + 1e-6)
    df['rssi_phase_coupling_a2'] = df['rssi_mean_a2'] / (abs(df['phase_mean_a2']) + 1e-6)
    
    # 5. Antenna Diversity Features (VWC creates multipath)
    # Large differences between antennas suggest scattering (VWC)
    df['antenna_rssi_diversity'] = abs(df['rssi_mean_a1'] - df['rssi_mean_a2'])
    df['antenna_phase_diversity'] = abs(df['phase_mean_a1'] - df['phase_mean_a2'])
    
    # 6. Phase Coherence (VWC reduces coherence)
    # sin² + cos² should equal 1; deviations indicate noise
    df['phase_coherence_a1'] = df['phase_sin_a1']**2 + df['phase_cos_a1']**2
    df['phase_coherence_a2'] = df['phase_sin_a2']**2 + df['phase_cos_a2']**2
    
    # 7. RSSI Variance Ratio (VWC increases fluctuations)
    df['rssi_cv_a1'] = df['rssi_std_a1'] / (abs(df['rssi_mean_a1']) + 1e-6)  # Coefficient of variation
    df['rssi_cv_a2'] = df['rssi_std_a2'] / (abs(df['rssi_mean_a2']) + 1e-6)
    
    # 8. Distance Proxy (empirical path loss exponent estimation)
    # Approximate distance from RSSI assuming typical path loss
    df['distance_proxy_a1'] = 10 ** ((df['free_space_path_loss'] - df['rssi_mean_a1']) / 20.0)
    df['distance_proxy_a2'] = 10 ** ((df['free_space_path_loss'] - df['rssi_mean_a2']) / 20.0)
    
    return df
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- PYTORCH DATASET --------------------------------------------------------- #
class DistanceDataset(Dataset):
    """
    PyTorch Dataset for Distance Estimation using engineered features. Simple Dataset wrapping feature matrix and distance targets.
    """

    def __init__(self, X:np.ndarray, y_log: np.ndarray):
        """
        Initialize the DistanceDataset.

        Parameters:
            - X      [np.ndarray]: Feature matrix of shape (num_samples, num_features).
            - y_log  [np.ndarray]: Log-distance targets of shape (num_samples,).
        """
        super().__init__()
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y_log.astype(np.float32)).view(-1, 1)

    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.
        """
        return self.X.shape[0]
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve a sample and its corresponding target.

        Parameters:
            - idx [int]: Index of the sample to retrieve.

        Returns:
            - Tuple[torch.Tensor, torch.Tensor]: Feature tensor and log-distance target tensor.
        """
        return self.X[idx], self.y[idx]
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------ NEURAL NETWORK MODEL ------------------------------------------------------- #
class PPE_NN_MultiTask(nn.Module):
    """
    Multi-task NN that predicts BOTH distance and VWC.
    
    Benefits:
    - Forces the NN to learn separate representations
    - VWC prediction acts as auxiliary task
    - Shared encoder learns robust features
    """
    
    def __init__(self, input_dim: int):
        super().__init__()
        
        # Shared feature extractor
        self.shared_encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        
        # Distance prediction head
        self.distance_head = nn.Sequential(
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(8, 1)  # log(distance)
        )
        
        # VWC prediction head (auxiliary task)
        self.vwc_head = nn.Sequential(
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(8, 1)  # VWC percentage
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shared_features = self.shared_encoder(x)
        distance_pred = self.distance_head(shared_features)
        vwc_pred = self.vwc_head(shared_features)
        return distance_pred, vwc_pred


def train_multitask_net(X: np.ndarray, y_dist: np.ndarray, y_vwc: np.ndarray,
                        num_epochs: int = 200, batch_size: int = 64, lr: float = 1e-3,
                        weight_decay: float = 1e-4, loss_weight_dist: float = 1.0,
                        loss_weight_vwc: float = 0.3, val_size: float = 0.2,
                        test_size: float = 0.1, log_offset: float = 1e-3):
    """
    Train multi-task NN with joint distance and VWC prediction.
    
    Parameters:
        - X: Feature matrix
        - y_dist: Distance targets (meters)
        - y_vwc: VWC targets (percentage) - can be NaN for samples without VWC labels
        - loss_weight_dist: Weight for distance loss
        - loss_weight_vwc: Weight for VWC loss (set lower since it's auxiliary)
    """
    import numpy as np
    from sklearn.model_selection import train_test_split
    from torch.utils.data import Dataset, DataLoader
    
    # Split data
    X_temp, X_test, y_dist_temp, y_dist_test, y_vwc_temp, y_vwc_test = train_test_split(
        X, y_dist, y_vwc, test_size=test_size, random_state=42
    )
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_dist_train, y_dist_val, y_vwc_train, y_vwc_val = train_test_split(
        X_temp, y_dist_temp, y_vwc_temp, test_size=val_ratio, random_state=42
    )
    
    # Standardize features
    from distance_estimator.ppe_nn import standardize_features
    X_train_std, X_val_std, X_test_std, mean, std = standardize_features(X_train, X_val, X_test)
    
    # Convert to log-space
    y_dist_train_log = np.log(y_dist_train + log_offset)
    y_dist_val_log = np.log(y_dist_val + log_offset)
    y_dist_test_log = np.log(y_dist_test + log_offset)
    
    # Create datasets
    class MultiTaskDataset(Dataset):
        def __init__(self, X, y_dist, y_vwc):
            self.X = torch.from_numpy(X.astype(np.float32))
            self.y_dist = torch.from_numpy(y_dist.astype(np.float32)).view(-1, 1)
            self.y_vwc = torch.from_numpy(y_vwc.astype(np.float32)).view(-1, 1)
            
            # Mask for samples with VWC labels
            self.vwc_mask = ~np.isnan(y_vwc)
        
        def __len__(self):
            return len(self.X)
        
        def __getitem__(self, idx):
            return self.X[idx], self.y_dist[idx], self.y_vwc[idx], self.vwc_mask[idx]
    
    train_ds = MultiTaskDataset(X_train_std, y_dist_train_log, y_vwc_train)
    val_ds = MultiTaskDataset(X_val_std, y_dist_val_log, y_vwc_val)
    test_ds = MultiTaskDataset(X_test_std, y_dist_test_log, y_vwc_test)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PPE_NN_MultiTask(X.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    best_state_dict = None
    
    # Training loop
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_losses_dist = []
        train_losses_vwc = []
        
        for xb, y_dist_b, y_vwc_b, vwc_mask_b in train_loader:
            xb = xb.to(device)
            y_dist_b = y_dist_b.to(device)
            y_vwc_b = y_vwc_b.to(device)
            vwc_mask_b = vwc_mask_b.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            dist_pred, vwc_pred = model(xb)
            
            # Distance loss (all samples)
            loss_dist = criterion(dist_pred, y_dist_b)
            
            # VWC loss (only labeled samples)
            if vwc_mask_b.sum() > 0:
                loss_vwc = criterion(vwc_pred[vwc_mask_b], y_vwc_b[vwc_mask_b])
            else:
                loss_vwc = torch.tensor(0.0, device=device)
            
            # Combined loss
            total_loss = loss_weight_dist * loss_dist + loss_weight_vwc * loss_vwc
            
            total_loss.backward()
            optimizer.step()
            
            train_losses_dist.append(loss_dist.item())
            if vwc_mask_b.sum() > 0:
                train_losses_vwc.append(loss_vwc.item())
        
        # Validation
        model.eval()
        val_losses_dist = []
        with torch.no_grad():
            for xb, y_dist_b, _, _ in val_loader:
                xb = xb.to(device)
                y_dist_b = y_dist_b.to(device)
                
                dist_pred, _ = model(xb)
                loss_dist = criterion(dist_pred, y_dist_b)
                val_losses_dist.append(loss_dist.item())
        
        train_loss_dist = np.mean(train_losses_dist)
        val_loss_dist = np.mean(val_losses_dist)
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | "
                  f"Train Dist Loss: {train_loss_dist:.4f} | "
                  f"Val Dist Loss: {val_loss_dist:.4f}")
        
        # Save best model
        if val_loss_dist < best_val_loss:
            best_val_loss = val_loss_dist
            best_state_dict = model.state_dict()
    
    # Load best model
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    
    # Evaluate
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    
    model.eval()
    test_preds = []
    test_targets = []
    
    with torch.no_grad():
        for xb, y_dist_b, _, _ in test_loader:
            xb = xb.to(device)
            dist_pred, _ = model(xb)
            test_preds.append(dist_pred.cpu().numpy())
            test_targets.append(y_dist_b.cpu().numpy())
    
    y_pred_log = np.vstack(test_preds).squeeze()
    y_true_log = np.vstack(test_targets).squeeze()
    
    y_pred = np.exp(y_pred_log) - log_offset
    y_true = np.exp(y_true_log) - log_offset
    
    test_mae = mean_absolute_error(y_true, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    print(f"Test | MAE: {test_mae:.4f} m | RMSE: {test_rmse:.4f} m")
    
    scaler = {"mean": mean, "std": std, "log_offset": log_offset}
    metrics = {"test_mae": test_mae, "test_rmse": test_rmse}
    
    return model, scaler, metrics
# =================================================================================================================================== #


# =================================================================================================================================== #
# ------------------------------------------------------- UTILITY FUNCTIONS --------------------------------------------------------- #
def standardize_features(X_train: np.ndarray, X_val: np.ndarray, X_test:np.ndarray)-> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                                                                            np.ndarray, np.ndarray]:
    """
    Standardize features using training set statistics.

    Parameters:
        - X_train [np.ndarray]: Training feature matrix.
        - X_val   [np.ndarray]: Validation feature matrix.
        - X_test  [np.ndarray]: Test feature matrix.
    
    Returns:
        - X_train_std [np.ndarray]: Standardized training features.
        - X_val_std   [np.ndarray]: Standardized validation features.
        - X_test_std  [np.ndarray]: Standardized test features.
        - mean        [np.ndarray]: Mean of training features.
        - std         [np.ndarray]: Std deviation of training features.
    """
    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True) + 1e-8  # Avoid division by zero

    X_train_std = (X_train - mean) / std
    X_val_std   = (X_val - mean) / std
    X_test_std  = (X_test - mean) / std

    return X_train_std, X_val_std, X_test_std, mean, std


def train_distance_net(X: np.ndarray, y: np.ndarray, num_epochs: int = 200, batch_size: int = 64, lr: float = 1e-3, 
                       weight_decay:float = 1e-4, val_size: float = 0.2, test_size: float = 0.1, log_offset: float = 1e-3):
    """
    Train the Physics-aware Neural Network for Distance Estimation.

    Parameters:
        - X            [np.ndarray] : Feature matrix.
        - y            [np.ndarray] : Distance targets.
        - num_epochs   [int]        : Number of training epochs.
        - batch_size   [int]        : Batch size for training.
        - lr           [float]      : Learning rate.
        - weight_decay [float]      : Weight decay (L2 regularization).
        - val_size     [float]      : Fraction of data to use for validation.
        - test_size    [float]      : Fraction of data to use for testing.
        - log_offset   [float]      : Offset added before taking log to avoid log(0).

    Returns:
        - model        [PPE_NN]     : Trained PPE_NN model.
        - feature_mean [np.ndarray] : Mean of training features (for standardization).
        - feature_std  [np.ndarray] : Std deviation of training features (for standardization).
    """ 

    # STEP 1: Split data into train, validation, and test sets
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    val_ratio                      = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio, random_state=42)

    # STEP 2: Standardize features
    X_train_std, X_val_std, X_test_std, mean, std = standardize_features(X_train, X_val, X_test)

    # STEP 3: Convert targets --> distances to log-distance
    y_train_log = np.log(y_train + log_offset)
    y_val_log   = np.log(y_val + log_offset)
    y_test_log  = np.log(y_test + log_offset)

    # STEP 4: Create PyTorch Datasets and DataLoaders
    train_ds     = DistanceDataset(X_train_std, y_train_log)
    val_ds       = DistanceDataset(X_val_std, y_val_log)
    test_ds      = DistanceDataset(X_test_std, y_test_log)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False) 

    # STEP 5: Initialize model, loss function, and optimizer
    device          = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_dim       = X.shape[1]
    model           = PPE_NN(input_dim).to(device)
    optimizer       = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion       = nn.MSELoss()
    best_val_loss   = float('inf')
    best_state_dict = None

    # STEP 6: Training loop
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_losses = []

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            y_pred = model(xb)
            loss   = criterion(y_pred, yb)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                y_pred = model(xb)
                loss   = criterion(y_pred, yb)
                val_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss   = float(np.mean(val_losses))

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | "
                f"Train loss (log-space): {train_loss:.4f} | "
                f"Val loss (log-space): {val_loss:.4f}"
            )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss   = val_loss
            best_state_dict = model.state_dict()

    # STEP 7: Load best model
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # STEP 8: Evaluate on test set
    def evaluate(loader, split_name: str) -> Tuple[float, float]:
        model.eval()
        preds = []
        targets = []

        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                y_pred_log = model(xb)
                preds.append(y_pred_log.cpu().numpy())
                targets.append(yb.cpu().numpy())

        y_pred_log = np.vstack(preds).squeeze()
        y_true_log = np.vstack(targets).squeeze()

        # Convert from log-space back to distance
        y_pred = np.exp(y_pred_log) - log_offset
        y_true = np.exp(y_true_log) - log_offset

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        print(
            f"{split_name} | MAE: {mae:.4f} m | RMSE: {rmse:.4f} m"
        )
        return mae, rmse

    train_mae, train_rmse = evaluate(train_loader, "Train")
    val_mae, val_rmse = evaluate(val_loader, "Val")
    test_mae, test_rmse = evaluate(test_loader, "Test")

    # STEP 9: Return model and scaler stats
    scaler = {
        "mean": mean,  # shape (1, D)
        "std": std,    # shape (1, D)
        "log_offset": log_offset,
    }

    metrics = {
        "train_mae": train_mae,
        "train_rmse": train_rmse,
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
    }

    return model, scaler, metrics
# =================================================================================================================================== #

def select_best_features(features_df: pd.DataFrame, target_col: str = 'distance', 
                        max_features: int = 20) -> List[str]:
    """
    Select most informative features using correlation analysis and variance threshold.
    
    Strategy:
    1. Remove low-variance features (constants)
    2. Remove highly correlated features (>0.95 correlation)
    3. Select top features by correlation with target
    4. Keep physics-informed features (RSSI, phase)
    
    Parameters:
        - features_df: DataFrame with features
        - target_col: Target column name
        - max_features: Maximum number of features to keep
    
    Returns:
        - List of selected feature column names
    """
    from sklearn.feature_selection import VarianceThreshold
    import warnings
    
    # Exclude metadata columns
    feature_candidates = [col for col in features_df.columns 
                         if col not in ['distance', 'obstacle', 'vwc']]
    
    X = features_df[feature_candidates].values
    y = features_df[target_col].values
    
    print(f"\n🔍 Feature Selection (from {len(feature_candidates)} candidates):")
    
    # Step 1: Remove low-variance features
    selector = VarianceThreshold(threshold=0.01)
    selector.fit(X)
    high_var_features = [feature_candidates[i] for i in range(len(feature_candidates)) 
                        if selector.variances_[i] > 0.01]
    
    print(f"  ✓ After variance filtering: {len(high_var_features)} features")
    
    # Step 2: Remove highly correlated features
    X_filtered = features_df[high_var_features].values
    corr_matrix = np.corrcoef(X_filtered.T)
    
    # Find pairs with correlation > 0.95
    to_drop = set()
    for i in range(len(high_var_features)):
        for j in range(i+1, len(high_var_features)):
            if abs(corr_matrix[i, j]) > 0.95:
                # Keep the one more correlated with target
                corr_i = abs(np.corrcoef(X_filtered[:, i], y)[0, 1])
                corr_j = abs(np.corrcoef(X_filtered[:, j], y)[0, 1])
                if corr_i < corr_j:
                    to_drop.add(high_var_features[i])
                else:
                    to_drop.add(high_var_features[j])
    
    uncorrelated_features = [f for f in high_var_features if f not in to_drop]
    print(f"  ✓ After correlation filtering: {len(uncorrelated_features)} features")
    
    # Step 3: Rank by correlation with target
    X_uncorr = features_df[uncorrelated_features].values
    correlations = []
    for i, feat in enumerate(uncorrelated_features):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr = abs(np.corrcoef(X_uncorr[:, i], y)[0, 1])
            if np.isnan(corr):
                corr = 0.0
            correlations.append((feat, corr))
    
    correlations.sort(key=lambda x: x[1], reverse=True)
    
    # Step 4: Always keep core RFID features
    core_features = [
        'rssi_mean_a1', 'rssi_mean_a2', 'rssi_avg',
        'phase_mean_a1', 'phase_mean_a2', 'phase_avg',
        'rssi_std_a1', 'rssi_std_a2',
        'phase_std_a1', 'phase_std_a2',
        'wavelength'
    ]
    
    selected = []
    for feat, corr in correlations:
        if feat in core_features or len(selected) < max_features:
            selected.append(feat)
            if len(selected) >= max_features:
                break
    
    # Ensure core features are included
    for core_feat in core_features:
        if core_feat in uncorrelated_features and core_feat not in selected:
            selected.append(core_feat)
    
    print(f"  ✓ Final selection: {len(selected)} features")
    print(f"\n📋 Top 10 by correlation with distance:")
    for feat, corr in correlations[:10]:
        if feat in selected:
            print(f"    • {feat}: {corr:.3f}")
    
    return selected


# =================================================================================================================================== #
# ----------------------------------------------------------- MAIN FUNCTION --------------------------------------------------------- #
if __name__ == "__main__":
    
    data_dir = "/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data/01-Distance-No-Obstacle-29p2dBm"
    TAG_ID = "000833b2ddd9014000000000"

    print("Loading measurements...")
    measurements_df = dm.load_measurements(data_dir, False)
    measurements_df['power_dbm'] = 29.2
    print(f"Loaded {len(measurements_df)} measurements.")

    # Build features
    features_df, feature_cols = build_snapshot_features(measurements_df, tag_filter=TAG_ID, group_by=None)
    features_df = add_physics_informed_features(features_df)
    
    print(f"Built {len(features_df)} snapshots with {len(features_df.columns)-2} total features.")

    # ✅ NEW: Feature selection to reduce dimensionality
    selected_features = select_best_features(features_df, target_col='distance', max_features=20)
    
    # Update feature columns
    feature_cols = selected_features
    
    print(f"\n✅ Using {len(feature_cols)} selected features for training.")

    # Check VWC variation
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
            physics_weight=0.8,
            noise_scale=0.7,  # ✅ Reduced noise
            include_vwc_label=True
        )
    else:
        print(f"⚠️ Training distance-only model.")
        generator = sdg.BayesianRFIDDataGenerator(features_df, feature_cols, vwc_column=None)
        synthetic_df = generator.generate_synthetic_snapshots(
            n_samples=1500,  # ✅ More synthetic samples
            distance_range=(0.3, 6.0),
            vwc_range=(0.0, 0.0),
            physics_weight=0.85,  # ✅ Higher physics weight
            noise_scale=0.7,
            include_vwc_label=False
        )

    # Validate synthetic data
    validator = sdv.SyntheticDataValidator(features_df, synthetic_df, feature_cols)
    report = validator.generate_report()
    validator.print_report(report)

    # Combine real and synthetic
    augmented_df = pd.concat([features_df, synthetic_df], ignore_index=True)
    print(f"\n📊 Training dataset: {len(features_df)} real + {len(synthetic_df)} synthetic = {len(augmented_df)} total")

    # Extract features
    X = augmented_df[feature_cols].values
    y_dist = augmented_df['distance'].values
    
    if has_real_vwc and 'vwc' in augmented_df.columns:
        y_vwc = augmented_df['vwc'].values
        print(f"Training with {(~np.isnan(y_vwc)).sum()} VWC-labeled samples")
    else:
        y_vwc = np.full(len(augmented_df), np.nan)
        print(f"Training distance-only (no VWC labels)")

    # Train
    loss_weight_vwc = 0.3 if has_real_vwc else 0.0
    
    model, scaler, metrics = train_multitask_net(
        X, y_dist, y_vwc, 
        num_epochs=300,  # ✅ More epochs with fewer features
        batch_size=64,
        lr=1e-3,
        loss_weight_dist=1.0,
        loss_weight_vwc=loss_weight_vwc
    )
    
    print("\n✅ Training complete.")
    print(f"📊 Final Metrics: MAE = {metrics['test_mae']:.4f} m, RMSE = {metrics['test_rmse']:.4f} m")

    # Save model
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_cols": feature_cols,  # ✅ Save selected features
            "scaler": scaler,
            "has_real_vwc": has_real_vwc
        },
        "distance_net.pt",
    )
    print("Saved trained model to distance_net.pt")
# =================================================================================================================================== #



