# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Contains helper functions and classes to plot data.                                                                                 #               
# =================================================================================================================================== #


# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import os                                 # Operating system dependent functionality.                                                 #
import pandas            as pd            # Data manipulation and analysis.                                                           #
import matplotlib.pyplot as plt           # Data visualization.                                                                       #
import seaborn           as sns           # Statistical data visualization based on matplotlib.                                       #
import numpy             as np            # Mathematical functions.                                                                   #
from matplotlib.gridspec import GridSpec  # Flexible grid layout for subplots.                                                        #
import pyro
import backend.vwc_estimator.regression1 as reg1
import torch
from pyro import distributions as dist
# =================================================================================================================================== #


# =================================================================================================================================== #
# -------------------------------------------------------- PLOTTING FUNCTIONS ------------------------------------------------------- #
def plot_rssi_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None, antenna = None) -> None:            
    """                                                                                                                               
    Plots RSSI vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of RSSI as the distance changes, so visualy see if a Friis-like behavior is observed.

    There are optional filtering parameters available.

    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.
        - antenna      [int | None]   : Optional. The antenna number to filter the data [1,2].

    Returns:
        - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]
    if antenna is not None:
        filtered_df = filtered_df[filtered_df['antenna'] == antenna]

    # STEP 2: Create the plot.
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=filtered_df, x='distance', y='rssi', hue='antenna', palette='deep')
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    plt.title(f'RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('RSSI [dBm]')
    plt.legend(title='Antenna')
    plt.grid(True)
    plt.tight_layout()

    
def plot_phase_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None, antenna = None) -> None:
    """
    Plots Phase vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of Phase as the distance changes.
    
    There are optional filtering parameters available.
    
    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.
        - antenna      [int | None]   : Optional. The antenna number to filter the data [1,2].
        
    Returns:
            - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]
    if antenna is not None:
        filtered_df = filtered_df[filtered_df['antenna'] == antenna]

    # STEP 2: Create the plot.
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=filtered_df, x='distance', y='phase', hue='antenna', palette='deep')
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    plt.title(f'RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('Phase [degrees]')
    plt.legend(title='Antenna')
    plt.grid(True)
    plt.tight_layout()


def plot_differential_rssi_vs_distance(dataFrame:pd.DataFrame, tagID:str, txPower = None, frequencyMHz = None) -> None:
    """
    Plots Differential RSSI vs Distance for a specific tag from the provided DataFrame. The goal is to view the relationship
    and evolution/trends of Differential RSSI as the distance changes.

    There are optional filtering parameters available.

    Parameters:
        - dataFrame    [pd.DataFrame] : The DataFrame containing the data to plot. Mandatory.
        - tagID        [str]          : The ID of the tag to filter and plot. Mandatory.
        - txPower      [float | None] : Optional. The transmission power to filter the data.
        - frequencyMHz [float | None] : Optional. The frequency in MHz to filter the data.

    Returns:
        - None
    """

    # STEP 1: Filter the DataFrame based on the provided parameters.
    filtered_df = dataFrame[dataFrame['EPC'] == tagID]
    if txPower is not None:
        filtered_df = filtered_df[filtered_df['power_dbm'] == txPower]
    if frequencyMHz is not None:
        filtered_df = filtered_df[filtered_df['frequencyMHz'] == frequencyMHz]

    # STEP 2: Obtain differential RSSI between antennas.
    antenna1_df = filtered_df[filtered_df['antenna'] == 1][['distance', 'rssi']].rename(columns={'rssi': 'rssi_antenna1'})
    antenna2_df = filtered_df[filtered_df['antenna'] == 2][['distance', 'rssi']].rename(columns={'rssi': 'rssi_antenna2'})
    merged_df = pd.merge(antenna1_df, antenna2_df, on='distance')
    merged_df['differential_rssi'] = merged_df['rssi_antenna1'] - merged_df['rssi_antenna2']

    # STEP 3: Create the plot.
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=merged_df, x='distance', y='differential_rssi', palette='deep')
    if txPower is None:
        txPower = 'All'
    if frequencyMHz is None:
        frequencyMHz = 'All'
    plt.title(f'Differential RSSI vs Distance. {txPower} dBm, {frequencyMHz} MHz')
    plt.xlabel('Distance [m]')
    plt.ylabel('Differential RSSI [dB]')
    plt.grid(True)
    plt.tight_layout()


def plot_all_combinations(dataFrame: pd.DataFrame, tagID: str, output_dir: str = None) -> None:
    """
    Generate plots for all combinations of frequency, power, and antenna for a specific tag.
    
    Parameters:
        - dataFrame   [pd.DataFrame] : The DataFrame containing the data to plot.
        - tagID       [str]          : The ID of the tag to filter and plot.
        - output_dir  [str | None]   : Optional. Directory to save the plots. If None, plots are displayed.
        
    Returns:
        - None
    """
    # Filter data
    tag_data = dataFrame[dataFrame['EPC'] == tagID]
    
    if tag_data.empty:
        print(f"No data found for tag {tagID}")
        return
    
    # Get unique values for each parameter
    frequencies = sorted(tag_data['frequencyMHz'].unique())
    powers = sorted(tag_data['power_dbm'].unique())
    antennas = sorted(tag_data['antenna'].unique())
    print(f"Plotting for tag: {tagID}")
    print(f"Frequencies: {frequencies}")
    print(f"Powers: {powers}")
    print(f"Antennas: {antennas}")
    
    # Create output directory
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # PLOT 1: Individual combinations of frequency and power (all antennas together)
    for freq in frequencies:
        for power in powers:
            # RSSI vs Distance
            plot_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
            
            # Phase vs Distance
            plot_phase_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
            
            # Differential RSSI vs Distance
            plot_differential_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq)
            if output_dir:
                plt.savefig(os.path.join(output_dir, f'diff_rssi_vs_dist_{tagID}_freq{freq}_pow{power}.png'), dpi=300)
                plt.close()
            else:
                plt.show()
    
    # PLOT 2: Individual combinations of frequency, power, and antenna
    for freq in frequencies:
        for power in powers:
            for ant in antennas:
                # RSSI vs Distance (per antenna)
                plot_rssi_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq, antenna=ant)
                if output_dir:
                    plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_freq{freq}_pow{power}_ant{ant}.png'), dpi=300)
                    plt.close()
                else:
                    plt.show()
                
                # Phase vs Distance (per antenna)
                plot_phase_vs_distance(dataFrame, tagID, txPower=power, frequencyMHz=freq, antenna=ant)
                if output_dir:
                    plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_freq{freq}_pow{power}_ant{ant}.png'), dpi=300)
                    plt.close()
                else:
                    plt.show()
    
    # PLOT 3: All data together (no filtering)
    plot_rssi_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'rssi_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    plot_phase_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'phase_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    plot_differential_rssi_vs_distance(dataFrame, tagID)
    if output_dir:
        plt.savefig(os.path.join(output_dir, f'diff_rssi_vs_dist_{tagID}_all.png'), dpi=300)
        plt.close()
    else:
        plt.show()
    
    print(f"Completed plotting for tag {tagID}")
    # =================================================================================================================================== #


def plot_beta_posterior(guide, show_prior=True, ns=5000):
    """Plot the posterior distribution of beta parameter with continuous PDF."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Sample beta from the posterior
    with torch.no_grad():
        beta_samples = []
        for _ in range(ns):
            sample = guide()
            if "beta" in sample:
                beta_samples.append(sample["beta"].item())
        beta_samples = np.array(beta_samples)
    
    # Posterior: use KDE for continuous density
    from scipy.stats import gaussian_kde
    post_kde = gaussian_kde(beta_samples)
    post_mean = beta_samples.mean()
    post_sd = beta_samples.std()
    
    x_min = post_mean - 4*post_sd
    x_max = post_mean + 4*post_sd
    xs = np.linspace(x_min, x_max, 500)
    
    pdf_post = post_kde(xs)
    ax.plot(xs, pdf_post, label=rf'Posterior ($\mu={post_mean:.2f}, \sigma={post_sd:.2f}$)', 
            linewidth=2.5, color='blue')
    ax.fill_between(xs, pdf_post, alpha=0.3, color='blue')
    
    # Prior: N(2, 0.5) from model definition
    if show_prior:
        from scipy.stats import norm
        prior_mean = 2.0
        prior_sd = 0.5
        xs_prior = np.linspace(prior_mean - 4*prior_sd, prior_mean + 4*prior_sd, 500)
        pdf_prior = norm.pdf(xs_prior, loc=prior_mean, scale=prior_sd)
        ax.plot(xs_prior, pdf_prior, label=r'Prior ($\mu=2.0, \sigma=0.5$)', 
                linewidth=2, linestyle='--', color='gray', alpha=0.8)
    
    # Reference line at 2.0 (expected for 2-way path)
    ax.axvline(2.0, color='r', linestyle=':', linewidth=2, 
               label=r'Expected (2-way)', alpha=0.7)
    
    ax.set_xlabel(r'$\beta$ (path loss exponent)')
    ax.set_ylabel(r'Probability density')
    ax.set_title(r'Posterior Distribution of $\beta$')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_prior_vs_posterior_scalar(prior_samples, guide, name, ns=5000):
    """Plot prior vs posterior for a scalar parameter using continuous PDFs."""
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Prior: use KDE for continuous density estimate
    if name in prior_samples:
        from scipy.stats import gaussian_kde
        prior = prior_samples[name].detach().cpu().numpy().flatten()
        prior_kde = gaussian_kde(prior)
        x_min, x_max = prior.min(), prior.max()
        x_range = x_max - x_min
        xs = np.linspace(x_min - 0.2*x_range, x_max + 0.2*x_range, 500)
        ax.plot(xs, prior_kde(xs), label=r'Prior', linewidth=2, alpha=0.8, color='gray', linestyle='--')
        ax.fill_between(xs, prior_kde(xs), alpha=0.15, color='gray')
    
    # Posterior: Sample from guide
    with torch.no_grad():
        posterior_samples = []
        for _ in range(ns):
            sample = guide()
            if name in sample:
                val = sample[name]
                if val.dim() == 0:
                    posterior_samples.append(val.item())
                elif val.numel() == 1:
                    posterior_samples.append(val.flatten()[0].item())
                else:
                    # For vector parameters, take mean
                    posterior_samples.append(val.mean().item())
        
        if posterior_samples:
            from scipy.stats import gaussian_kde
            post_array = np.array(posterior_samples)
            post_kde = gaussian_kde(post_array)
            post_mean = post_array.mean()
            post_sd = post_array.std()
            
            x_min, x_max = post_array.min(), post_array.max()
            x_range = x_max - x_min
            xs = np.linspace(x_min - 0.2*x_range, x_max + 0.2*x_range, 500)
            ax.plot(xs, post_kde(xs), 
                   label=rf'Posterior ($\mu={post_mean:.2f}, \sigma={post_sd:.2f}$)', 
                   linewidth=2.5, alpha=0.9, color='blue')
            ax.fill_between(xs, post_kde(xs), alpha=0.3, color='blue')
    
    # Format name for LaTeX
    latex_name = name.replace('_', r'\_')
    ax.set_xlabel(rf'${latex_name}$')
    ax.set_ylabel(r'Probability density')
    ax.set_title(rf'Prior vs Posterior: ${latex_name}$')
    ax.legend(frameon=True, fancybox=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_predicted_vs_observed(y_true, y_mean):
    """Plot predicted vs observed with LaTeX formatting."""
    fig, ax = plt.subplots(figsize=(6, 6))
    yt = y_true.detach().cpu().numpy()
    ym = y_mean.detach().cpu().numpy()
    
    ax.scatter(yt, ym, s=15, alpha=0.6, edgecolors='k', linewidth=0.5)
    
    # Perfect prediction line
    lo = min(yt.min(), ym.min())
    hi = max(yt.max(), ym.max())
    ax.plot([lo, hi], [lo, hi], 'r--', linewidth=2, label=r'Perfect prediction')
    
    # Compute R²
    from sklearn.metrics import r2_score
    r2 = r2_score(yt, ym)
    
    ax.set_xlabel(r'Observed RSSI (dBm)')
    ax.set_ylabel(r'Predicted mean (dBm)')
    ax.set_title(r'Calibration: Predicted vs Observed')
    ax.text(0.05, 0.95, rf'$R^2 = {r2:.3f}$', 
            transform=ax.transAxes, fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    return fig

def plot_residuals_vs_base(resid, base_term):
    """Plot residuals with LaTeX formatting."""
    fig, ax = plt.subplots(figsize=(7, 4))
    r = resid.detach().cpu().numpy()
    b = base_term.detach().cpu().numpy()
    
    ax.scatter(b, r, s=15, alpha=0.6, edgecolors='k', linewidth=0.5)
    ax.axhline(0, color='r', linestyle='--', linewidth=2, label=r'Zero residual')
    
    # Add ±1 std lines
    std_r = r.std()
    ax.axhline(std_r, color='orange', linestyle=':', linewidth=1.5, 
               label=rf'$\pm 1\sigma$ ({std_r:.2f} dB)')
    ax.axhline(-std_r, color='orange', linestyle=':', linewidth=1.5)
    
    ax.set_xlabel(r'Base term $= 20 \cdot \log_{10}\left(\frac{4\pi D}{\lambda}\right)$ (dB)')
    ax.set_ylabel(r'Residual (obs $-$ pred) (dB)')
    ax.set_title(r'Residuals vs Distance/Frequency Geometry')
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_posterior_predictive(df, guide, mapping, tie_rx_to_tx=True, 
                              filter_power=None, filter_freq=None, ns=1000):
    """Plot observed vs predicted RSSI with 95% credible intervals (LaTeX-ready)."""
    # Filter data if requested
    df_plot = df.copy()
    if filter_power is not None:
        df_plot = df_plot[np.abs(df_plot['power_dbm'] - filter_power) < 0.1]
    if filter_freq is not None:
        df_plot = df_plot[np.abs(df_plot['frequencyMHz'] - filter_freq) < 1.0]
    
    if len(df_plot) == 0:
        print("No data after filtering!")
        return
    
    # Get predictions
    y_mean, y_lo, y_hi, _ = reg1.posterior_predictive(df_plot, guide, mapping, ns, tie_rx_to_tx)
    y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
    distances = df_plot['distance'].values
    
    # Sort by distance for cleaner plot
    sort_idx = np.argsort(distances)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Predicted vs Observed (sorted by distance)
    ax = axes[0]
    ax.plot(y_true[sort_idx].numpy(), 'o', label=r'Observed', 
            alpha=0.6, markersize=4, markeredgewidth=0.3, markeredgecolor='k')
    ax.plot(y_mean[sort_idx].numpy(), '-', label=r'Predicted (mean)', linewidth=2)
    ax.fill_between(range(len(sort_idx)), 
                     y_lo[sort_idx].numpy(), 
                     y_hi[sort_idx].numpy(),
                     alpha=0.3, label=r'95\% CI')
    ax.set_xlabel(r'Measurement (sorted by distance)')
    ax.set_ylabel(r'RSSI (dBm)')
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    
    title = r'Posterior Predictive Check'
    if filter_power: 
        title += rf' ($P_{{TX}}={filter_power}$ dBm)'
    if filter_freq: 
        title += rf' ($f={filter_freq}$ MHz)'
    ax.set_title(title)
    
    # Plot 2: Residuals vs Distance
    ax = axes[1]
    residuals = (y_true - y_mean).numpy()
    ax.scatter(distances, residuals, alpha=0.5, s=15, edgecolors='k', linewidth=0.3)
    ax.axhline(0, color='r', linestyle='--', linewidth=2, label=r'Zero residual')
    std_resid = residuals.std()
    ax.axhline(std_resid, color='orange', linestyle=':', linewidth=1.5,
               label=rf'$\pm 1\sigma$ ({std_resid:.2f} dB)')
    ax.axhline(-std_resid, color='orange', linestyle=':', linewidth=1.5)
    ax.set_xlabel(r'Distance (m)')
    ax.set_ylabel(r'Residual (dBm)')
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    ax.set_title(r'Residuals vs Distance')
    
    plt.tight_layout()
    return fig

def plot_single_sample_posterior_pdf(df, guide, mapping, sample_idx, ns=2000, tie_rx_to_tx=True):
    """
    Plot the posterior predictive PDF for a single measurement.
    
    Parameters:
        df: DataFrame with all measurements
        guide: Fitted Pyro guide
        mapping: Antenna/tag mappings from fit()
        sample_idx: Index of the measurement to visualize
        ns: Number of posterior samples
        tie_rx_to_tx: Whether RX gain is tied to TX gain
        
    Returns:
        matplotlib figure
    """
    # Get single measurement
    df_single = df.iloc[[sample_idx]]
    y_true_val = df_single['rssi'].values[0]
    
    # Get posterior predictive samples
    _, _, _, y_samples = reg1.posterior_predictive(df_single, guide, mapping, ns, tie_rx_to_tx)
    y_samples_np = y_samples.squeeze().detach().cpu().numpy()  # [ns]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Plot posterior predictive PDF using KDE
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(y_samples_np)
    x_range = np.linspace(y_samples_np.min(), y_samples_np.max(), 500)
    pdf = kde(x_range)
    
    ax.plot(x_range, pdf, linewidth=2.5, color='blue', 
            label=r'Posterior predictive PDF')
    ax.fill_between(x_range, pdf, alpha=0.3, color='blue')
    
    # Ground truth
    ax.axvline(y_true_val, color='red', linestyle='--', linewidth=2,
               label=rf'Observed: {y_true_val:.2f} dBm')
    
    # Add measurement details
    dist_val = df_single['distance'].values[0]
    freq_val = df_single['frequencyMHz'].values[0]
    pow_val = df_single['power_dbm'].values[0]
    
    info_text = (f"$d = {dist_val:.2f}$ m\n"
                 f"$f = {freq_val:.1f}$ MHz\n"
                 f"$P_{{TX}} = {pow_val:.1f}$ dBm")
    ax.text(0.98, 0.97, info_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.set_xlabel(r'RSSI (dBm)')
    ax.set_ylabel(r'Probability density')
    ax.set_title(r'Posterior Predictive Distribution for Single Measurement')
    ax.legend(frameon=True, loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig

def plot_distance_sweep_with_friis_prior(df, guide, mapping, filter_power, filter_freq, 
                                          ns=1000, tie_rx_to_tx=True):
    """
    Plot RSSI vs distance with:
    - Observed data points
    - Posterior predictive mean + 95% CI
    - Friis equation using prior parameters (pre-calibration)
    
    Parameters:
        df: Full DataFrame
        guide: Fitted Pyro guide
        mapping: Antenna/tag mappings
        filter_power: TX power in dBm
        filter_freq: Frequency in MHz
        ns: Number of posterior samples
        tie_rx_to_tx: Whether RX gain tied to TX
        
    Returns:
        matplotlib figure
    """
    # Filter data
    df_plot = df[(np.abs(df['power_dbm'] - filter_power) < 0.1) & 
                 (np.abs(df['frequencyMHz'] - filter_freq) < 1.0)].copy()
    
    if len(df_plot) == 0:
        print("No data matching filters!")
        return None
    
    # Sort by distance
    df_plot = df_plot.sort_values('distance')
    
    # Get posterior predictions
    y_mean, y_lo, y_hi, _ = reg1.posterior_predictive(df_plot, guide, mapping, ns, tie_rx_to_tx)
    y_true = torch.tensor(df_plot['rssi'].values, dtype=torch.float32)
    distances = df_plot['distance'].values
    
    # Compute Friis with PRIOR parameters (CORRECTED)
    wavelength = 3e8 / (filter_freq * 1e6)  # meters
    base_term_friis = -20 * np.log10(4 * np.pi * distances / wavelength)  # One-way path loss
    
    # Match the model equation EXACTLY
    friis_prior = (filter_power +  # P_TX
                   6.0 +           # G_TX (prior mean)
                   6.0 -           # G_RX = G_TX (if tie_rx_to_tx=True)
                   2 * 1.0 +       # -2*C_L (cable loss, prior mean)
                   2.0 * base_term_friis +  # beta * base_term (beta prior = 2.0)
                   0.0)            # b_tag (prior mean = 0)
    
    # Create plot (rest as before)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(distances, y_true.numpy(), s=40, alpha=0.7, 
               edgecolors='k', linewidths=0.5, label=r'Observed', zorder=3)
    ax.plot(distances, y_mean.numpy(), linewidth=2.5, color='blue',
            label=r'Posterior predictive (mean)', zorder=2)
    ax.fill_between(distances, y_lo.numpy(), y_hi.numpy(), 
                     alpha=0.3, color='blue', label=r'95\% CI', zorder=1)
    ax.plot(distances, friis_prior, linewidth=2, linestyle='--', color='orange',
            label=r'Friis equation (prior params)', zorder=2, alpha=0.8)
    
    ax.set_xlabel(r'Distance (m)')
    ax.set_ylabel(r'RSSI (dBm)')
    ax.set_title(rf'RSSI vs Distance: $P_{{TX}}={filter_power:.1f}$ dBm, $f={filter_freq:.0f}$ MHz')
    ax.legend(frameon=True, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig

