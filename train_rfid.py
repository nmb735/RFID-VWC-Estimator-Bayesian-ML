import sys
import os
from pathlib import Path
from style import style as st
from   backend.visualization       import visualization as vz
from   backend.feature_engineering import data_manager  as dm
from   backend.vwc_estimator       import regression1   as ve
import matplotlib.pyplot                                as plt
import numpy                                            as np
import torch

# ========================================
# CREATE OUTPUT DIRECTORY
# ========================================
OUTPUT_DIR = Path("./results/training_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Saving plots to: {OUTPUT_DIR.absolute()}")

raw_df = dm.load_measurements(r"/home/nedal/Desktop/TFG/RFID-VWC-Estimator-Bayesian-ML/data/01-Distance-No-Obstacle")
# Define the EPC/TAG ID of the target tag and filter the dataset
TAG_ID = "000833b2ddd9014000000000"
df = raw_df[raw_df['EPC'] == TAG_ID]

# Review the filtered data
print("Power Levels [dBm]:", sorted(df['power_dbm'].unique()))
print("Frequencies  [MHz]:", sorted(df['frequencyMHz'].unique()))
print("Distances    [m]  :", sorted(df['distance'].unique()))

# Phased Training with Learning Rate Schedule: aggressive → moderate → fine-tuning
phases = [
    (1e-2, 3000),   # Phase 1: Fast initial learning
    (5e-3, 5000),   # Phase 2: Moderate refinement
    (1e-3, 4500),   # Phase 3: Fine-tuning
    (3e-4, 4000)    # Phase 4: Final polish
]

tx_map = rx_map = tag_map = None
guide = None

for i, (lr, steps) in enumerate(phases):
    print(f"\n{'='*60}")
    print(f"PHASE {i+1}/{len(phases)}: lr={lr:.0e}, steps={steps}")
    print(f"{'='*60}")
    
    guide, mapping, cache = ve.fit(
        df,
        num_steps=steps,
        lr=lr,
        seed=0,
        tie_rx_to_tx=True,
        learn_rssi_offset=True,
        force_monostatic=True,
        keep_only_ant=2,
        require_tx_eq_rx=False,
        tx_map=tx_map, 
        rx_map=rx_map, 
        tag_map=tag_map,
        clear_params=(i == 0)        # Only clear on first phase!
    )
    
    # Update mappings for next phase
    tx_map  = mapping["tx"]
    rx_map  = mapping["rx"]
    tag_map = mapping["tag"]

# Unpack final results
(y_true, ptx, lam, D, tx_idx, TXA, rx_idx, RXA, tag_idx, T) = cache
print(f"\n{'='*60}")
print("TRAINING COMPLETE!")
print(f"{'='*60}")

# Sample posterior predictive distribution
(y_mean, y_lo, y_hi, y_samples), (pr_mean, pr_lo, pr_hi, pr_samples) = ve.posterior_predictive(
    df,
    guide,
    mapping,
    ns=5000,
    tie_rx_to_tx=True,
    learn_rssi_offset=True,
    force_monostatic=True,
    keep_only_ant=2,
    require_tx_eq_rx=False
)

# Obtain and print validation metrics
(y_true, ptx, lam, R, tx_idx, TXA, rx_idx, RXA, tag_idx, T) = cache
metrics = ve.validation_metrics(y_true, y_mean, y_lo, y_hi)
print(f"MAE: {metrics['MAE']:.3f} dB")
print(f"RMSE: {metrics['RMSE']:.3f} dB")
print(f"95% PICP: {metrics['PICP_95']:.2%}")

# Obtain prior predictive distribution for comparison
prior_dict = ve.prior_predictive(
    df,
    mapping,
    ns=3000,
    tie_rx_to_tx=True,
    learn_rssi_offset=True,
    force_monostatic=True,
    keep_only_ant=2,
    require_tx_eq_rx=False
)

# ========================================
# SAVE ALL VISUALIZATIONS
# ========================================
print(f"\n{'='*60}")
print("GENERATING AND SAVING PLOTS...")
print(f"{'='*60}")

# 1. Beta posterior
print("  [1/9] Beta posterior...")
fig_beta = vz.plot_beta_posterior(guide, show_prior=True)
fig_beta.savefig(OUTPUT_DIR / "01_beta_posterior.png", dpi=300, bbox_inches='tight')
plt.close(fig_beta)

# 2. TX Gain posterior
print("  [2/9] TX gain posterior...")
fig_gtx = vz.plot_prior_vs_posterior_scalar(prior_dict, guide, "$\mu_{G_{TX}}$")
fig_gtx.savefig(OUTPUT_DIR / "02_gtx_posterior.png", dpi=300, bbox_inches='tight')
plt.close(fig_gtx)

# 3. RX Gain posterior
print("  [3/9] RX gain posterior...")
fig_grx = vz.plot_prior_vs_posterior_scalar(prior_dict, guide, "$\mu_{G_{RX}}$")
fig_grx.savefig(OUTPUT_DIR / "03_grx_posterior.png", dpi=300, bbox_inches='tight')
plt.close(fig_grx)

# 4. Cable loss posterior
print("  [4/9] Cable loss posterior...")
fig_cl = vz.plot_prior_vs_posterior_scalar(prior_dict, guide, "$\mu_{C_L}$")
fig_cl.savefig(OUTPUT_DIR / "04_cable_loss_posterior.png", dpi=300, bbox_inches='tight')
plt.close(fig_cl)

# 5. RCS posterior
print("  [5/9] RCS posterior...")
fig_rcs = vz.plot_prior_vs_posterior_scalar(prior_dict, guide, "$\sigma_{RCS}$")
fig_rcs.savefig(OUTPUT_DIR / "05_rcs_posterior.png", dpi=300, bbox_inches='tight')
plt.close(fig_rcs)

# 6. Predicted vs Observed
print("  [6/9] Predicted vs observed...")
fig_pred = vz.plot_predicted_vs_observed(y_true, y_mean)
fig_pred.savefig(OUTPUT_DIR / "06_predicted_vs_observed.png", dpi=300, bbox_inches='tight')
plt.close(fig_pred)

# 7. Residuals vs Base
print("  [7/9] Residuals vs base term...")
resid = y_true - y_mean
base = 20.0 * torch.log10(4.0 * torch.pi * D / lam)
fig_resid = vz.plot_residuals_vs_base(resid, base)
fig_resid.savefig(OUTPUT_DIR / "07_residuals_vs_base.png", dpi=300, bbox_inches='tight')
plt.close(fig_resid)

# 8. Single Sample Posterior PDFs
print("  [8/9] Single sample posteriors...")
sample_indices = [42, 84, 126]
for i, idx in enumerate(sample_indices):
    fig = vz.plot_single_sample_posterior_pdf(
        df, guide, mapping, idx, 
        ns=3000, 
        tie_rx_to_tx=True, 
        learn_rssi_offset=True, 
        force_monostatic=True
    )
    fig.savefig(OUTPUT_DIR / f"08_{i+1}_sample_{idx}_posterior_pdf.png", 
                dpi=300, bbox_inches='tight')
    plt.close(fig)

# 9. Distance Sweep with Friis Prior
print("  [9/9] Distance sweep with Friis prior...")
fig_sweep = vz.plot_distance_sweep_with_friis_prior(
    df, guide, mapping, 
    filter_power=29.0,
    filter_freq=865.7,
    ns=3000,
    tie_rx_to_tx=False,
    learn_rssi_offset=True,
    force_monostatic=True
)
fig_sweep.savefig(OUTPUT_DIR / "09_distance_sweep_friis.png", dpi=300, bbox_inches='tight')
plt.close(fig_sweep)

print(f"\n{'='*60}")
print(f"ALL PLOTS SAVED TO: {OUTPUT_DIR.absolute()}")
print(f"{'='*60}")

# ========================================
# SAVE METRICS TO TEXT FILE
# ========================================
metrics_file = OUTPUT_DIR / "metrics.txt"
with open(metrics_file, 'w') as f:
    f.write("="*60 + "\n")
    f.write("VALIDATION METRICS\n")
    f.write("="*60 + "\n")
    f.write(f"MAE:      {metrics['MAE']:.3f} dB\n")
    f.write(f"RMSE:     {metrics['RMSE']:.3f} dB\n")
    f.write(f"95% PICP: {metrics['PICP_95']:.2%}\n")
    f.write("\n")
    
    # Test predictions
    test_df_30dbm = df[(np.abs(df['power_dbm'] - 29.0) < 0.1) & 
                       (np.abs(df['frequencyMHz'] - 865.7) < 0.1)].iloc[:1]
    test_df_20dbm = df[(np.abs(df['power_dbm'] - 20.0) < 0.1) & 
                       (np.abs(df['frequencyMHz'] - 865.7) < 0.1)].iloc[:1]
    
    if len(test_df_30dbm) > 0 and len(test_df_20dbm) > 0:
        (y_30, _, _, _), _ = ve.posterior_predictive(
            test_df_30dbm, guide, mapping, ns=300, 
            tie_rx_to_tx=True, learn_rssi_offset=True, force_monostatic=True
        )
        (y_20, _, _, _), _ = ve.posterior_predictive(
            test_df_20dbm, guide, mapping, ns=300, 
            tie_rx_to_tx=False, learn_rssi_offset=True, force_monostatic=True
        )
        
        f.write("="*60 + "\n")
        f.write("TEST PREDICTIONS\n")
        f.write("="*60 + "\n")
        f.write(f"Predicted RSSI at {test_df_30dbm['power_dbm'].values[0]:.1f} dBm: {y_30.item():.2f} dBm\n")
        f.write(f"Predicted RSSI at {test_df_20dbm['power_dbm'].values[0]:.1f} dBm: {y_20.item():.2f} dBm\n")
        f.write(f"Difference: {(y_30 - y_20).item():.2f} dB\n")
        f.write("\n")
    
    # Per-antenna parameters
    with torch.no_grad():
        sample = guide()
        G_TX = sample["G_TX"].cpu().numpy()
        G_RX = sample["G_RX"].cpu().numpy()
        C_TX = sample["C_TX"].cpu().numpy()
        C_RX = sample["C_RX"].cpu().numpy()
    
    f.write("="*60 + "\n")
    f.write("PER-ANTENNA PARAMETERS\n")
    f.write("="*60 + "\n")
    for ant_name, ant_idx in mapping["tx"].items():
        f.write(f"\n{ant_name}:\n")
        f.write(f"  G_TX = {G_TX[ant_idx]:.2f} dBi\n")
        f.write(f"  G_RX = {G_RX[ant_idx]:.2f} dBi\n")
        f.write(f"  C_TX = {C_TX[ant_idx]:.2f} dB\n")
        f.write(f"  C_RX = {C_RX[ant_idx]:.2f} dB\n")

print(f"\nMetrics saved to: {metrics_file}")

# Print antenna parameters to console as well
print("\n=== PER-ANTENNA PARAMETERS ===")
for ant_name, ant_idx in mapping["tx"].items():
    print(f"\n{ant_name}:")
    print(f"  G_TX = {G_TX[ant_idx]:.2f} dBi")
    print(f"  G_RX = {G_RX[ant_idx]:.2f} dBi")
    print(f"  C_TX = {C_TX[ant_idx]:.2f} dB")
    print(f"  C_RX = {C_RX[ant_idx]:.2f} dB")