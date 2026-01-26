# =================================================================================================================================== #
# ----------------------------------------------------------- DESCRIPTION ----------------------------------------------------------- #
# Bayesian Friis-like two-way (backscatter) model for RFID with monostatic default (same antenna acts as TX and RX). It corresponds   #
# to a probabilistic model that captures the relationship between RSSI measurements and various factors such as transmit power,       #
# antenna gains, cable losses, tag radar cross-section (RCS), and distance. The model incorporates uncertainty through the use of     #
# probabilistic distributions, allowing for robust inference of the underlying parameters. It supports both monostatic and bistatic   #
# configurations, with options to tie RX antenna parameters to TX antenna parameters for monostatic setups. The model is implemented  #
# using the Pyro probabilistic programming framework, enabling efficient variational inference for parameter estimation.              #
# =================================================================================================================================== #



# =================================================================================================================================== #
# --------------------------------------------------------- EXTERNAL IMPORTS -------------------------------------------------------- #
import torch                                    # PyTorch: tensor computing library.                                                  #
import pyro                                     # Probabilistic programming library built on PyTorch.                                 #
import pandas               as     pd           # Data manipulation library.                                                          #
import numpy                as     np           # Numerical computing library.                                                        #
import pyro.distributions   as     dist         # Probabilistic distributions (Normal, StudentT, etc.).                               #
import pyro.poutine         as     poutine      # Pyro's effect handling library (for tracing, etc.).                                 #
from   pathlib              import Path         # For handling filesystem paths.                                                      #
from   pyro.infer           import SVI          # Stochastic Variational Inference engine.                                            #
from   pyro.infer           import Trace_ELBO   # Stochastic Variational Inference with ELBO loss.                                    #
from   pyro.infer           import Predictive   # For prior/posterior predictive sampling.                                            #
from   pyro.optim           import ClippedAdam  # Adam Optimizer with gradient clipping support.                                      #                       
from   pyro.infer.autoguide import AutoNormal   # AutoNormal guide for variational inference.                                         #
# =================================================================================================================================== #



# =================================================================================================================================== #
# ----------------------------------------------------------- CONFIGURATION --------------------------------------------------------- #
EPS = 1e-6 # Small constant to prevent log(0) or division by zero.                                                                    #
# =================================================================================================================================== #



# =================================================================================================================================== #
# ---------------------------------------------------------- REGRESSION MODEL ------------------------------------------------------- #
def _filter_df_for_antenna(df, keep_only_ant=None, force_monostatic=False, require_tx_eq_rx=False):
    """
    Filtering helper function that returns a filtered dataframe containing only rows
    corresponding to a specific antenna (keep_only_ant).

    Parameters:
        - df               [pd.DataFrame] : Input dataframe containing measurement data.
        - keep_only_ant    [int or None]  : Antenna identifier to filter by.
        - force_monostatic [bool]         : If True, treats the data as monostatic even if bistatic columns exist.
        - require_tx_eq_rx [bool]         : If True and in bistatic mode, also requires tx_ant == keep_only_ant.

    Returns:
        - pd.DataFrame : Filtered dataframe containing only rows for the specified antenna.
    """
    if keep_only_ant is None:
        return df.copy()

    df2 = df.copy()

    if force_monostatic or (('antenna' in df2.columns) and ('rx_ant' not in df2.columns)):
        df2 = df2[df2['antenna'] == keep_only_ant]
    else:
        df2 = df2[df2['rx_ant'] == keep_only_ant]
        if require_tx_eq_rx and ('tx_ant' in df2.columns):
            df2 = df2[df2['tx_ant'] == keep_only_ant]

    if df2.empty:
        raise ValueError(f"No rows remain after filtering for antenna={keep_only_ant}.")
    return df2


def make_tensors(df, tx_map=None, rx_map=None, tag_map=None, force_monostatic=False):
    """
    Data preparation function to convert dataframe columns into tensors.

    Parameters:
        - df               [pd.DataFrame] : Input dataframe containing measurement data.
        - tx_map           [dict or None] : Optional mapping from TX antenna IDs to indices.
        - rx_map           [dict or None] : Optional mapping from RX antenna IDs to indices.
        - tag_map          [dict or None] : Optional mapping from tag IDs to indices.
        - force_monostatic [bool]         : If True, treats the data as monostatic even if bistatic columns exist.
    Returns:
        - y_rssi        [torch.Tensor] : Tensor of RSSI measurements.
        - ptx_meas      [torch.Tensor] : Tensor of measured transmit powers (dBm).
        - lam           [torch.Tensor] : Tensor of wavelengths (meters).
        - R             [torch.Tensor] : Tensor of distances (meters).
        - tx_idx        [torch.Tensor] : Tensor of TX antenna indices.
        - TXA           [int]          : Number of unique TX antennas.
        - rx_idx        [torch.Tensor] : Tensor of RX antenna indices.
        - RXA           [int]          : Number of unique RX antennas.
        - tag_idx       [torch.Tensor] : Tensor of tag indices.
        - T             [int]          : Number of unique tags.
        - meta          [dict]         : Metadata including mappings and counts.
    """
    y_rssi   = torch.tensor(df['rssi'].values,      dtype=torch.float32)
    ptx_meas = torch.tensor(df['power_dbm'].values, dtype=torch.float32)
    lam      = torch.tensor(df['lambda'].values,    dtype=torch.float32)
    R        = torch.tensor(df['distance'].values,  dtype=torch.float32).clamp_min(EPS)

    sigma_emp = None
    if "sigma_obs_emp" in df.columns:
        sigma_emp = torch.tensor(df["sigma_obs_emp"].values, dtype=torch.float32).clamp_min(1e-4)


    monostatic = force_monostatic or (('antenna' in df.columns) and ('tx_ant' not in df.columns) and ('rx_ant' not in df.columns))

    if monostatic:
        col = 'antenna'
        if tx_map is None:
            ant_cat = pd.Categorical(df[col])
            ant_idx = torch.tensor(ant_cat.codes, dtype=torch.long)
            A = len(ant_cat.categories)
            tx_map = {c:i for i,c in enumerate(ant_cat.categories)}
        else:
            ant_idx = torch.tensor([tx_map[a] for a in df[col]], dtype=torch.long)
            A       = len(set(tx_map.values()))

        tx_idx, rx_idx = ant_idx, ant_idx
        TXA,    RXA    = A, A
        tx_map_out     = tx_map
        rx_map_out     = tx_map
    else:
        # Bistatic mode
        # TX antenna
        if tx_map is None:
            tx_cat     = pd.Categorical(df["tx_ant"])
            tx_idx     = torch.tensor(tx_cat.codes, dtype=torch.long)
            TXA        = len(tx_cat.categories)
            tx_map_out = {c:i for i,c in enumerate(tx_cat.categories)}
        else:
            tx_idx     = torch.tensor([tx_map[a] for a in df["tx_ant"]], dtype=torch.long)
            TXA        = len(set(tx_map.values()))
            tx_map_out = tx_map
        # RX antenna
        if rx_map is None:
            rx_cat     = pd.Categorical(df["rx_ant"])
            rx_idx     = torch.tensor(rx_cat.codes, dtype=torch.long)
            RXA        = len(rx_cat.categories)
            rx_map_out = {c:i for i,c in enumerate(rx_cat.categories)}
        else:
            rx_idx     = torch.tensor([rx_map[a] for a in df["rx_ant"]], dtype=torch.long)
            RXA        = len(set(rx_map.values()))
            rx_map_out = rx_map

    # Tag index
    tag_key = "EPC" if "EPC" in df.columns else "tag_name"
    if tag_map is None:
        tg_cat      = pd.Categorical(df[tag_key])
        tag_idx     = torch.tensor(tg_cat.codes, dtype=torch.long)
        T           = len(tg_cat.categories)
        tag_map_out = {c:i for i,c in enumerate(tg_cat.categories)}
    else:
        tag_idx     = torch.tensor([tag_map[t] for t in df[tag_key]], dtype=torch.long)
        T           = len(set(tag_map.values()))
        tag_map_out = tag_map

    meta = dict(monostatic=monostatic, TXA=TXA, RXA=RXA, T=T, tx_map=tx_map_out, rx_map=rx_map_out, tag_map=tag_map_out)

    return y_rssi, ptx_meas, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta


def model(y_rssi, ptx_meas, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, tie_rx_to_tx=True, learn_rssi_offset=True, heteroscedastic=True):
    """
    Probabilistic model for two-way Friis backscatter with path-loss exponent on distance.

    Parameters:
        - y_rssi            [torch.Tensor] : Tensor of RSSI measurements.
        - ptx_meas          [torch.Tensor] : Tensor of measured transmit powers (dBm).
        - lam               [torch.Tensor] : Tensor of wavelengths (meters).
        - R                 [torch.Tensor] : Tensor of distances (meters).
        - tx_idx            [torch.Tensor] : Tensor of TX antenna indices.
        - TXA               [int]          : Number of unique TX antennas.
        - rx_idx            [torch.Tensor] : Tensor of RX antenna indices.
        - RXA               [int]          : Number of unique RX antennas.
        - tag_idx           [torch.Tensor] : Tensor of tag indices.
        - T                 [int]          : Number of unique tags.
        - tie_rx_to_tx      [bool]         : If True, RX antenna gains tied to TX gains (monostatic).
        - learn_rssi_offset [bool]         : If True, learn per-RX RSSI offset parameters.
        - heteroscedastic   [bool]         : If True, use distance-dependent noise model.
    
    Returns:
        - None : The function defines the probabilistic model using Pyro's sampling primitives.
    """
    N = ptx_meas.shape[0] # Number of measurements

    # Antenna gains [dBi]
    mu_gtx    = pyro.sample("mu_GTX",    dist.Normal(torch.tensor(6.0), torch.tensor(2.0)))
    sigma_gtx = pyro.sample("sigma_GTX", dist.HalfNormal(torch.tensor(2.0)))

    if tie_rx_to_tx:
        mu_grx, sigma_grx = mu_gtx, sigma_gtx
    else:
        mu_grx    = pyro.sample("mu_GRX",    dist.Normal(torch.tensor(6.0), torch.tensor(2.0)))
        sigma_grx = pyro.sample("sigma_GRX", dist.HalfNormal(torch.tensor(2.0)))

    # Cable loss per antenna [dB]
    mu_CL     = pyro.sample("mu_CL",     dist.Normal(torch.tensor(3.0), torch.tensor(1)))
    sigma_CL  = pyro.sample("sigma_CL",  dist.HalfNormal(torch.tensor(2.5)))

    # Path-loss exponent β (distance only)
    beta = pyro.sample("beta", dist.Normal(torch.tensor(2.0), torch.tensor(0.3)))

    # Soil-loss exponent alpha (soil attenuation coefficient)
    alpha = pyro.sample("alpha", dist.Normal(torch.tensor(0.0), torch.tensor(10.0)))

    # Polarization mismatch loss [dB] - circular antenna to linear tag
    pol_loss = 3.0 + 3.0

    # Tag RCS [dBsm]: per-tag around a mean
    mu_RCS    = pyro.sample("mu_RCS",    dist.Normal(torch.tensor(2.0), torch.tensor(2.0)))
    sigma_RCS = pyro.sample("sigma_RCS", dist.HalfNormal(torch.tensor(2.0)))
    with pyro.plate("tag_plate", T):
        RCS_tag = pyro.sample("RCS_tag", dist.Normal(mu_RCS, sigma_RCS))

    # Per-antenna params
    with pyro.plate("tx_ant_plate", TXA):
        G_TX = pyro.sample("G_TX", dist.Normal(mu_gtx, sigma_gtx))
        C_TX = pyro.sample("C_TX", dist.Normal(mu_CL,  sigma_CL))

    with pyro.plate("rx_ant_plate", RXA):
        if tie_rx_to_tx:
            G_RX = G_TX
        else:
            G_RX = pyro.sample("G_RX", dist.Normal(mu_grx, sigma_grx))
        C_RX = pyro.sample("C_RX", dist.Normal(mu_CL,  sigma_CL))

    # Reader RSSI per-RX offset (to absorb arbitrary scale/offset)
    if learn_rssi_offset:
        with pyro.plate("rx_cal_plate", RXA):
            alpha_rx = pyro.sample("alpha_rx", dist.Normal(torch.tensor(0.0), torch.tensor(1.0)))
    else:
        alpha_rx = torch.zeros(RXA)

    # Likelihood parameters
    nu = pyro.sample("nu_df", dist.Gamma(torch.tensor(2.0), torch.tensor(1.0))) + 1.0
    
    # Heteroscedastic noise model: σ(R) = σ_base * (1 + σ_scale * log10(R))
    if heteroscedastic:
        sigma_base = pyro.sample("sigma_base", dist.HalfNormal(torch.tensor(1.5)))
        sigma_scale = pyro.sample("sigma_scale", dist.HalfNormal(torch.tensor(0.5)))
    else:
        sigma_obs = pyro.sample("sigma_obs", dist.HalfNormal(torch.tensor(2.0)))

    # Per-measurement "true" TX power (allow calibration noise)
    with pyro.plate("data_plate", N):
        P_TX_true = pyro.sample("P_TX_true", dist.Normal(ptx_meas, torch.tensor(0.75)))

        gtx  = G_TX.index_select(0, tx_idx)
        grx  = G_RX.index_select(0, rx_idx)
        ctx  = C_TX.index_select(0, tx_idx)
        crx  = C_RX.index_select(0, rx_idx)
        rcs  = RCS_tag.index_select(0, tag_idx)
        a_rx = alpha_rx.index_select(0, rx_idx)

        # Two-way Friis backscatter with β on distance only:
        loss_dist = 40.0 * beta * torch.log10(R)
        loss_soil = 40.0 * alpha * torch.log10(torch.tensor(0.15))
        loss_freq = 40.0 * torch.log10(4.0 * torch.pi / lam)
        mu_pr_dbm = P_TX_true + gtx - ctx + grx - crx + rcs + loss_soil - (loss_dist + loss_freq + pol_loss)

        # Map to reader RSSI units (offset per RX)
        mu_rssi = a_rx + mu_pr_dbm

        # Distance-dependent noise
        if heteroscedastic:
            sigma_per_obs = sigma_base * (1.0 + sigma_scale * torch.log10(R.clamp_min(0.1)))
            sigma_per_obs = sigma_per_obs.clamp_min(EPS)  # Prevent negative/zero values
            if sigma_emp is not None:
                sigma_total = torch.sqrt(sigma_per_obs**2 + sigma_emp**2)
            else:
                sigma_total = sigma_per_obs
            pyro.sample("y", dist.StudentT(nu, mu_rssi, sigma_total), obs=y_rssi)
        else:
            if sigma_emp is not None:
                sigma_total = torch.sqrt(sigma_obs**2 + sigma_emp**2)
            else:
                sigma_total = sigma_obs
            pyro.sample("y", dist.StudentT(nu, mu_rssi, sigma_total), obs=y_rssi)


def fit(df, num_steps=4000, lr=5e-3, seed=0, tie_rx_to_tx=True, learn_rssi_offset=True, 
        force_monostatic=False, keep_only_ant=None, require_tx_eq_rx=False, 
        tx_map=None, rx_map=None, tag_map=None, clear_params=True, heteroscedastic=True,
        verbose=True):
    """
    Fit the two-way Friis backscatter model to the provided dataframe using SVI.

    Parameters:
        - df                [pd.DataFrame] : Input dataframe containing measurement data.
        - num_steps         [int]          : Number of SVI optimization steps.
        - lr                [float]        : Learning rate for the optimizer.
        - seed              [int]          : Random seed for reproducibility.
        - tie_rx_to_tx      [bool]         : If True, RX antenna gains tied to TX gains (monostatic).
        - learn_rssi_offset [bool]         : If True, learn per-RX RSSI offset parameters.
        - force_monostatic  [bool]         : If True, treats the data as monostatic even if bistatic columns exist.
        - keep_only_ant     [int or None]  : Antenna identifier to filter by.
        - require_tx_eq_rx  [bool]         : If True and in bistatic mode, also requires tx_ant == keep_only_ant.
        - tx_map            [dict or None] : Optional mapping from TX antenna IDs to indices.
        - rx_map            [dict or None] : Optional mapping from RX antenna IDs to indices.
        - tag_map           [dict or None] : Optional mapping from tag IDs to indices.
        - clear_params      [bool]         : If True, clears the Pyro parameter store before fitting.
        - heteroscedastic   [bool]         : If True, use distance-dependent noise model.
        - verbose           [bool]         : If True, print progress during training.

    Returns:
        - guide        [AutoNormal]            : Trained variational guide.
        - mapping      [dict]                  : Metadata including mappings and counts.
        - tensors      [tuple of torch.Tensor] : Tensors used in the model.
    """    
    if clear_params:
        pyro.set_rng_seed(seed)
        pyro.clear_param_store()
    
    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta = make_tensors(
        df_use, tx_map=tx_map, rx_map=rx_map, tag_map=tag_map, force_monostatic=force_monostatic
    )

    _model = lambda: model(y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, 
                          tie_rx_to_tx=tie_rx_to_tx, learn_rssi_offset=learn_rssi_offset,
                          heteroscedastic=heteroscedastic)
    guide  = AutoNormal(_model)
    svi    = SVI(_model, guide, ClippedAdam({"lr": lr}), Trace_ELBO())

    losses = []
    for step in range(num_steps):
        loss = svi.step()
        losses.append(loss)
        
        if verbose and (step % 500) == 0:
            # Calculate moving average for smoother convergence reporting
            window = min(100, len(losses))
            avg_loss = sum(losses[-window:]) / window
            print(f"[{step:04d}] ELBO: {loss:.2f} | Avg(100): {avg_loss:.2f}")

    mapping = dict(
        tx=meta["tx_map"], rx=meta["rx_map"], tag=meta["tag_map"], 
        TXA=meta["TXA"], RXA=meta["RXA"], T=meta["T"], 
        monostatic=meta["monostatic"], 
        keep_only_ant=keep_only_ant, 
        require_tx_eq_rx=require_tx_eq_rx, 
        force_monostatic=force_monostatic,
        heteroscedastic=heteroscedastic
    )
    tensors = (y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)
    return guide, mapping, tensors


def friis_two_way_dbm(P_tx, Gt, Ct, Gr, Cr, RCS_dbsm, R, lam, beta, alpha, pol_loss):
    """
    Compute the deterministic two-way Friis backscatter received power in dBm.

    Parameters:
        - P_tx        [torch.Tensor] : Transmit power (dBm).
        - Gt          [torch.Tensor] : TX antenna gain (dBi).
        - Ct          [torch.Tensor] : TX cable loss (dB).
        - Gr          [torch.Tensor] : RX antenna gain (dBi).
        - Cr          [torch.Tensor] : RX cable loss (dB).
        - RCS_dbsm    [torch.Tensor] : Tag radar cross-section (dBsm).
        - R           [torch.Tensor] : Distance (meters).
        - lam         [torch.Tensor] : Wavelength (meters).
        - beta        [torch.Tensor] : Path-loss exponent on distance.
    Returns:
        - pr_dbm      [torch.Tensor] : Received power in dBm.
    """
    loss_dist = 40.0 * beta * torch.log10(R.clamp_min(EPS))
    loss_soil = 40.0 * alpha * torch.log10(torch.tensor(0.15))
    loss_freq = 40.0 * torch.log10(4.0 * torch.pi / lam.clamp_min(EPS))
    return P_tx + Gt - Ct + Gr - Cr + RCS_dbsm + loss_soil - (loss_dist + loss_freq + pol_loss)


def improved_ci(stack, alpha=0.05):
    """
    Compute credible intervals with better numerical stability.
    
    Parameters:
        stack: torch.Tensor of shape (n_samples, n_observations)
        alpha: significance level (0.05 for 95% CI)
    """
    ns_, n_obs = stack.shape
    
    # Sort along sample dimension
    sorted_stack, _ = torch.sort(stack, dim=0)
    
    # More precise quantile calculation
    lower_idx = max(0, int(alpha/2 * ns_))
    upper_idx = min(ns_-1, int((1 - alpha/2) * ns_))
    
    # Handle edge cases
    if lower_idx == upper_idx:
        lower_idx = max(0, lower_idx - 1)
    
    lo = sorted_stack[lower_idx]
    hi = sorted_stack[upper_idx]
    mean = stack.mean(0)
    
    return mean, lo, hi


def optimized_ci(stack, alpha=0.05, method='hdi'):
    """
    Compute optimized credible intervals.
    
    Parameters:
        stack: torch.Tensor of shape (n_samples, n_observations)
        alpha: significance level (0.05 for 95% CI)
        method: 'quantile' (equal-tailed) or 'hdi' (highest density interval)
    """
    ns_, n_obs = stack.shape
    
    if method == 'hdi':
        # Highest Density Interval (often tighter than quantiles)
        sorted_stack, _ = torch.sort(stack, dim=0)
        
        # Find the shortest interval containing (1-alpha) of the mass
        interval_size = int((1 - alpha) * ns_)
        interval_widths = sorted_stack[interval_size:] - sorted_stack[:ns_-interval_size]
        
        # Find the shortest interval
        min_width_idx = torch.argmin(interval_widths, dim=0)
        
        lo = sorted_stack.gather(0, min_width_idx.unsqueeze(0)).squeeze(0)
        hi = sorted_stack.gather(0, (min_width_idx + interval_size).unsqueeze(0)).squeeze(0)
        
    else:
        # Standard quantile method
        sorted_stack, _ = torch.sort(stack, dim=0)
        lower_idx = max(0, int(alpha/2 * ns_))
        upper_idx = min(ns_-1, int((1 - alpha/2) * ns_))
        
        lo = sorted_stack[lower_idx]
        hi = sorted_stack[upper_idx]
    
    mean = stack.mean(0)
    return mean, lo, hi



 # Enhanced validation metrics


def enhanced_validation_metrics(y_true, results_dict):
    """
    Compute enhanced validation metrics including uncertainty decomposition.
    """
    y_mean, y_lo, y_hi, _ = results_dict['y']
    epistemic_mean, epistemic_lo, epistemic_hi = results_dict['epistemic']
    aleatoric_mean = results_dict['aleatoric']
    
    y_true_np = y_true.detach().cpu().numpy()
    y_mean_np = y_mean.detach().cpu().numpy()
    y_lo_np = y_lo.detach().cpu().numpy()
    y_hi_np = y_hi.detach().cpu().numpy()
    
    # Basic metrics
    resid = y_true_np - y_mean_np
    mae = np.mean(np.abs(resid))
    rmse = np.sqrt(np.mean(resid**2))
    
    # Coverage probabilities
    picp95 = np.mean((y_true_np >= y_lo_np) & (y_true_np <= y_hi_np))
    
    # Uncertainty quality metrics
    total_width = y_hi_np - y_lo_np  # Full 95% CI width
    mean_total_width = np.mean(total_width)
    
    # Epistemic uncertainty (95% CI width)
    epistemic_width = (epistemic_hi - epistemic_lo).detach().cpu().numpy()
    mean_epistemic_width = np.mean(epistemic_width)
    
    # Aleatoric uncertainty (convert σ to 95% CI width: ±1.96σ)
    aleatoric_sigma = aleatoric_mean.detach().cpu().numpy()
    aleatoric_width = 2 * 1.96 * aleatoric_sigma  # 95% CI width from σ
    mean_aleatoric_width = np.mean(aleatoric_width)
    
    # Verify mathematical consistency
    expected_total = np.sqrt(mean_epistemic_width**2/4 + (1.96*aleatoric_sigma)**2) * 2
    expected_total_mean = np.mean(expected_total)
    
    print(f"DEBUG: Epistemic width (95% CI): {mean_epistemic_width:.3f} dB")
    print(f"DEBUG: Aleatoric width (95% CI): {mean_aleatoric_width:.3f} dB")
    print(f"DEBUG: Expected total width: {expected_total_mean:.3f} dB")
    print(f"DEBUG: Actual total width: {mean_total_width:.3f} dB")
    
    # Coverage error and other metrics
    coverage_error = abs(picp95 - 0.95)
    
    # Updated uncertainty ratio (using widths, not σ)
    uncertainty_ratio = mean_epistemic_width / (mean_epistemic_width + mean_aleatoric_width)
    
    return {
        "MAE": mae,
        "RMSE": rmse,
        "PICP_95": picp95,
        "Coverage_Error": coverage_error,
        "Mean_Interval_Width": mean_total_width,
        "Mean_Interval_Width_Expected": expected_total_mean,
        "Epistemic_Width": mean_epistemic_width,
        "Aleatoric_Width": mean_aleatoric_width,  # Now consistent units
        "Aleatoric_Sigma": np.mean(aleatoric_sigma),  # Original σ values
        "Uncertainty_Ratio": uncertainty_ratio,
        "Mathematical_Consistency": abs(mean_total_width - expected_total_mean) / mean_total_width
    }


@torch.no_grad()
def posterior_predictive(df, guide, mapping, ns=500, tie_rx_to_tx=True, learn_rssi_offset=True, 
                        force_monostatic=None, keep_only_ant=None, require_tx_eq_rx=None, return_full_samples=False, ci_method='hdi'):
    """
    Generate posterior predictive samples from the fitted model.

    Parameters:
        - df                [pd.DataFrame] : Input dataframe containing measurement data.
        - guide             [AutoNormal]   : Trained variational guide.
        - mapping           [dict]         : Metadata including mappings and counts.
        - ns                [int]          : Number of posterior samples to draw.
        - tie_rx_to_tx      [bool]         : If True, RX antenna gains tied to TX gains (monostatic).
        - learn_rssi_offset [bool]         : If True, learn per-RX RSSI offset parameters.
        - force_monostatic  [bool or None] : If True, treats the data as monostatic even if bistatic columns exist.
        - keep_only_ant     [int or None]  : Antenna identifier to filter by.
        - require_tx_eq_rx  [bool or None] : If True and in bistatic mode, also requires tx_ant == keep_only_ant.

    Returns:
        - (y_mean, y_lo, y_hi, y_samples) [tuple] : Posterior predictive summaries for RSSI.
    """

    if force_monostatic is None:  force_monostatic  = mapping.get("force_monostatic", False)
    if keep_only_ant    is None:  keep_only_ant     = mapping.get("keep_only_ant", None)
    if require_tx_eq_rx is None:  require_tx_eq_rx  = mapping.get("require_tx_eq_rx", False)
    heteroscedastic = mapping.get("heteroscedastic", False)

    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(
        df_use, mapping["tx"], mapping["rx"], mapping["tag"], force_monostatic=force_monostatic
    )

    # Names to extract from guide
    wanted = {
        "mu_GTX","sigma_GTX","mu_CL","sigma_CL","beta", "alpha", "mu_RCS","sigma_RCS",
        "G_TX","C_TX","C_RX","RCS_tag","nu_df"
    }
    if heteroscedastic:
        wanted |= {"sigma_base", "sigma_scale"}
    else:
        wanted |= {"sigma_obs"}
    
    if not tie_rx_to_tx:
        wanted |= {"mu_GRX","sigma_GRX","G_RX"}
    if learn_rssi_offset:
        wanted |= {"alpha_rx"}

    pr_samples = []
    y_samples  = []

    # Track different uncertainty sources
    aleatoric_samples = []  # Data noise
    epistemic_samples = []  # Parameter uncertainty

    for i in range(ns):
        tr = poutine.trace(guide).get_trace()
        s  = {k: tr.nodes[k]["value"] for k in wanted if k in tr.nodes}

        # Deterministic mean in dBm (physics only)
        G_TX = s["G_TX"]; C_TX = s["C_TX"]; C_RX = s["C_RX"]; RCS = s["RCS_tag"]
        G_RX = G_TX if tie_rx_to_tx else s["G_RX"]
        beta = tr.nodes["beta"]["value"]
        alpha = tr.nodes["alpha"]["value"]
        pol_loss = 3.0 + 3.0

        gtx = G_TX.index_select(0, tx_idx)
        grx = G_RX.index_select(0, rx_idx)
        ctx = C_TX.index_select(0, tx_idx)
        crx = C_RX.index_select(0, rx_idx)
        rcs = RCS.index_select(0, tag_idx)

        mu_pr_dbm = friis_two_way_dbm(ptx, gtx, ctx, grx, crx, rcs, R, lam, beta, alpha, pol_loss)
        pr_samples.append(mu_pr_dbm)

        # Map to RSSI and add noise (posterior predictive)
        if learn_rssi_offset and ("alpha_rx" in s):
            a_rx = s["alpha_rx"].index_select(0, rx_idx)
        else:
            a_rx = torch.zeros_like(mu_pr_dbm)

        # Separate aleatoric (noise) from epistemic (parameter) uncertainty
        nu = tr.nodes["nu_df"]["value"]
        
        if heteroscedastic:
            sigma_base = s["sigma_base"]
            sigma_scale = s["sigma_scale"]
            sig_model = sigma_base * (1.0 + sigma_scale * torch.log10(R.clamp_min(0.1)))
        else:
            sig_model = tr.nodes["sigma_obs"]["value"]
        
        if sigma_emp is not None:
            sig_total = torch.sqrt(sig_model**2 + sigma_emp**2)
        else:
            sig_total = sig_model
        
        mu_rssi = a_rx + mu_pr_dbm
        
        # Store mean prediction (epistemic uncertainty only)
        epistemic_samples.append(mu_rssi)
        
        # Store noise scale (aleatoric uncertainty)
        aleatoric_samples.append(sig_total)
        
        # Full posterior predictive sample (both uncertainties)
        y_draw = dist.StudentT(nu, mu_rssi, sig_total).sample()
        y_samples.append(y_draw)
        
        pr_samples.append(mu_pr_dbm)
    
    # Convert to tensors
    pr_stack = torch.stack(pr_samples)
    y_stack = torch.stack(y_samples)
    epistemic_stack = torch.stack(epistemic_samples)
    aleatoric_stack = torch.stack(aleatoric_samples)
    
    # Compute CIs with improved method
    if ci_method == 'hdi':
        pr_mean, pr_lo, pr_hi = optimized_ci(pr_stack, method='hdi')
        y_mean, y_lo, y_hi = optimized_ci(y_stack, method='hdi')
        epistemic_mean, epistemic_lo, epistemic_hi = optimized_ci(epistemic_stack, method='hdi')
    else:
        pr_mean, pr_lo, pr_hi = improved_ci(pr_stack)
        y_mean, y_lo, y_hi = improved_ci(y_stack)
        epistemic_mean, epistemic_lo, epistemic_hi = improved_ci(epistemic_stack)
    
    # Estimate aleatoric uncertainty (average noise)
    aleatoric_mean = aleatoric_stack.mean(0)
    
    if return_full_samples:
        return {
            'y': (y_mean, y_lo, y_hi, y_stack),
            'pr': (pr_mean, pr_lo, pr_hi, pr_stack),
            'epistemic': (epistemic_mean, epistemic_lo, epistemic_hi),
            'aleatoric': aleatoric_mean
        }
    else:
        return (y_mean, y_lo, y_hi, y_stack), (pr_mean, pr_lo, pr_hi, pr_stack)


@torch.no_grad()
def prior_predictive(df, mapping=None, ns=500, tie_rx_to_tx=True, learn_rssi_offset=True, 
                    force_monostatic=False, keep_only_ant=None, require_tx_eq_rx=False, 
                    heteroscedastic=True):
    """
    Generate prior predictive samples from the model.

    Parameters:
        - df                [pd.DataFrame] : Input dataframe containing measurement data.
        - mapping           [dict or None] : Optional metadata including mappings and counts.
        - ns                [int]          : Number of prior samples to draw.
        - tie_rx_to_tx      [bool]         : If True, RX antenna gains tied to TX gains (monostatic).
        - learn_rssi_offset [bool]         : If True, learn per-RX RSSI offset parameters.
        - force_monostatic  [bool]         : If True, treats the data as monostatic even if bistatic columns exist.
        - keep_only_ant     [int or None]  : Antenna identifier to filter by.
        - require_tx_eq_rx  [bool]         : If True and in bistatic mode, also requires tx_ant == keep_only_ant.
        - heteroscedastic   [bool]         : If True, use distance-dependent noise model.

    Returns:
        - pred [torch.Tensor] : Prior predictive samples.
    """
    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    if mapping is None:
        y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(
            df_use, None, None, None, force_monostatic=force_monostatic
        )
    else:
        y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(
            df_use, mapping["tx"], mapping["rx"], mapping["tag"], force_monostatic=force_monostatic
        )

    pred = Predictive(
        lambda: model(y, ptx, lam, R, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, 
                     tie_rx_to_tx=tie_rx_to_tx, learn_rssi_offset=learn_rssi_offset,
                     heteroscedastic=heteroscedastic), 
        num_samples=ns
    )()
    return pred


@torch.no_grad()
def summarize_posterior_params(param_names=None):
    """
    Summarize the posterior means and standard deviations of model parameters.

    Parameters:
        - param_names [list or None] : List of parameter names to summarize. If None, uses default set.
    
    Returns:
        - summ [dict] : Dictionary with parameter names as keys and their mean and sd as values.
    """
    if param_names is None:
        param_names = ("beta", "alpha", "mu_GTX","sigma_GTX","mu_CL","sigma_CL","mu_RCS","sigma_RCS","sigma_obs","nu_df")
    summ  = {}
    store = pyro.get_param_store()
    for p in param_names:
        # Use square brackets instead of .get()
        loc_key = f"{p}_loc"
        scale_key = f"{p}_scale"
        
        loc = store[loc_key] if loc_key in store else None
        scale = store[scale_key] if scale_key in store else None
        
        summ[p] = {
            "mean": None if loc is None else float(loc.detach().cpu()),
            "sd":   None if scale is None else float(scale.detach().cpu()),
        }
    return summ


def validation_metrics(y_true, y_mean, y_lo, y_hi):
    """
    Compute validation metrics: MAE, RMSE, PICP_95.

    Parameters:
        - y_true [torch.Tensor] : True RSSI values.
        - y_mean [torch.Tensor] : Predicted mean RSSI values.
        - y_lo   [torch.Tensor] : Lower bound of 95% credible interval.
        - y_hi   [torch.Tensor] : Upper bound of 95% credible interval.

    Returns:
        - metrics [dict] : Dictionary containing MAE, RMSE, and PICP_95.
    """
    y_true = y_true.detach().cpu().numpy()
    y_mean = y_mean.detach().cpu().numpy()
    y_lo   = y_lo.detach().cpu().numpy()
    y_hi   = y_hi.detach().cpu().numpy()
    resid  = y_true - y_mean
    mae    = np.mean(np.abs(resid))
    rmse   = np.sqrt(np.mean(resid**2))
    picp95 = np.mean((y_true >= y_lo) & (y_true <= y_hi))

    return {"MAE": mae, "RMSE": rmse, "PICP_95": picp95}


def posterior_summary(guide, model_fn, model_args, num_samples=2000, site_names=None, device="cpu"):
    """Compute a simple posterior summary (mean, std) for latent sites.

    Parameters
    ----------
    guide : pyro.infer.autoguide
        Trained guide (e.g., AutoNormal).
    model_fn : callable
        The Pyro model function (used only to provide site structure for Predictive).
    model_args : tuple
        Positional args to pass to model/guide.
    num_samples : int
        Number of posterior samples to draw from the guide.
    site_names : list[str] or None
        If provided, only those sites are summarized.
    device : str
        'cpu' recommended for saving.

    Returns
    -------
    dict : {site: {'mean': tensor, 'sd': tensor}}
    """
    predictive = Predictive(model_fn, guide=guide, num_samples=num_samples, return_sites=site_names)
    samples = predictive(*model_args)
    out = {}
    for k,v in samples.items():
        if site_names is not None and k not in site_names:
            continue
        # v shape: [S, ...]
        v = v.detach().to(device)
        out[k] = {
            "mean": v.mean(dim=0),
            "sd":   v.std(dim=0).clamp_min(1e-6),
        }
    return out


def save_posterior_for_next_stage(path, guide, mapping, model_args, num_samples=3000, site_names=None):
    """Save regression-1 posterior summary + mappings so regression-2 can reuse as priors.

    This is the simplest way to implement your 'hard prior' cascade described in the thesis plan:
    Regression-2 loads this file and uses the posterior mean (and optionally std) from regression-1.

    Parameters
    ----------
    path : str or Path
        Output .pt path.
    guide : pyro guide
        Trained guide from regression-1.
    mapping : dict
        The mapping dict returned by fit() with keys tx/rx/tag. Must be reused in regression-2.
    model_args : tuple
        Tensors passed to the regression-1 model (from make_tensors()).
    num_samples : int
        Posterior sample count.
    site_names : list[str] or None
        Sites to save. If None, we save a reasonable default set.
    """
    if site_names is None:
        site_names = [
            # global / hyper
            "mu_GTX","sigma_GTX","mu_GRX","sigma_GRX","mu_CL","sigma_CL",
            "beta", "alpha", "mu_RCS","sigma_RCS",
            "nu_df","sigma_base","sigma_scale","sigma_obs",
            # per-entity
            "G_TX","G_RX","C_TX","C_RX","RCS_tag","alpha_rx",
        ]
    summ = posterior_summary(guide, model, model_args, num_samples=num_samples, site_names=site_names, device="cpu")
    payload = {
        "posterior": summ,
        "mapping": mapping,
        "site_names": site_names,
        "num_samples": int(num_samples),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)


# In regression2_2.py - Add VWC function and modify model
def vwc_attenuation_dbm(vwc_percent):
    """
    Quadratic VWC attenuation function.
    
    Parameters:
        vwc_percent: VWC in percentage (0-100%)
    
    Returns:
        attenuation_db: Additional attenuation in dB due to VWC
    """
    #return 0.008164143316 * vwc_percent**2 + 0.454804866231 * vwc_percent - 0.102465327123
    return -0.0577 * vwc_percent**2 + 2.2456 * vwc_percent - 0.5126


def solve_vwc_quadratic(attenuation_db):
    """
    Solve quadratic equation for VWC given attenuation.
    
    0.008164143316*x² + 0.454804866231*x - (0.102465327123 + attenuation_db) = 0
    
    Parameters:
        attenuation_db: Measured additional attenuation in dB
    
    Returns:
        vwc_percent: Estimated VWC in percentage (takes positive root)
    """
    #a = 0.008164143316
    #b = 0.454804866231
    #c = -0.102465327123 - attenuation_db

    a = -0.0577
    b = 2.2456
    c = -0.5126 - attenuation_db
    
    discriminant = b**2 - 4*a*c
    
    # Handle negative discriminant (no real solution)
    if isinstance(discriminant, torch.Tensor):
        discriminant = discriminant.clamp_min(0)
    else:
        discriminant = max(0, discriminant)
    
    sqrt_discriminant = torch.sqrt(discriminant) if isinstance(discriminant, torch.Tensor) else np.sqrt(discriminant)
    
    # Take positive root (VWC should be positive)
    vwc = (-b + sqrt_discriminant) / (2*a)
    
    # Clamp to reasonable VWC range (0-100%)
    if isinstance(vwc, torch.Tensor):
        return vwc.clamp(0, 100)
    else:
        return np.clip(vwc, 0, 100)


@torch.no_grad()
def estimate_vwc_from_measurements(df, guide_dry, mapping_dry, ns=5000, target_distance=1.0, 
                                 use_bayesian=True, **kwargs):
    """
    Enhanced VWC estimation with option for fully Bayesian approach.
    """
    # Filter measurements at target distance (use broader tolerance)
    df_target = df[np.abs(df['distance'] - target_distance) < 0.1].copy()
    
    if len(df_target) == 0:
        raise ValueError(f"No measurements found near distance {target_distance}m")
    
    if use_bayesian:
        # Use the new Bayesian estimation
        return estimate_vwc_bayesian(df_target, guide_dry, mapping_dry, ns=ns, **kwargs)
    else:
        # Keep original deterministic approach for comparison
        return estimate_vwc_from_measurements_original(df_target, guide_dry, mapping_dry, ns=ns, **kwargs)


def estimate_vwc_from_measurements_original(df, guide_dry, mapping_dry, ns=5000, target_distance=1.0, **kwargs):
    """
    Original VWC estimation approach (for comparison).
    """
    # Filter measurements at target distance (use broader tolerance)
    df_target = df[np.abs(df['distance'] - target_distance) < 0.1].copy()
    
    if len(df_target) == 0:
        raise ValueError(f"No measurements found near distance {target_distance}m")
    
    # Get posterior predictions from dry soil model
    results_dry = posterior_predictive(
        df_target, guide_dry, mapping_dry, ns=ns,
        return_full_samples=True, **kwargs
    )
    
    # Extract components
    y_mean_dry, _, _, y_samples_dry = results_dry['y']
    
    # Observed RSSI from potentially wet soil
    y_observed = torch.tensor(df_target['rssi'].values, dtype=torch.float32)
    
    # Calculate attenuation (difference between dry prediction and observation)
    if len(y_observed) > 1:
        y_observed_mean = y_observed.mean()
        y_mean_dry_mean = y_mean_dry.mean()
    else:
        y_observed_mean = y_observed.item() if y_observed.numel() == 1 else y_observed[0]
        y_mean_dry_mean = y_mean_dry.item() if y_mean_dry.numel() == 1 else y_mean_dry[0]
    
    attenuation_mean = y_mean_dry_mean - y_observed_mean
    
    # For each posterior sample, calculate VWC
    vwc_samples = []
    for i in range(ns):
        # Get sample predictions for the measurement points
        if y_samples_dry.dim() == 2:  # Shape: [ns, n_points]
            y_pred_dry_sample = y_samples_dry[i]
        else:  # Shape: [ns] - single point
            y_pred_dry_sample = y_samples_dry[i:i+1]
        
        # Calculate attenuation for this sample
        if len(y_observed) > 1:
            attenuation_sample = y_pred_dry_sample.mean() - y_observed.mean()
        else:
            attenuation_sample = y_pred_dry_sample[0] - y_observed[0]
        
        # Ensure it's a scalar for the VWC function
        if hasattr(attenuation_sample, 'item'):
            atten_scalar = attenuation_sample.item()
        else:
            atten_scalar = float(attenuation_sample)
        
        vwc_sample = solve_vwc_quadratic(atten_scalar)
        vwc_samples.append(vwc_sample)
    
    vwc_stack = torch.tensor(vwc_samples, dtype=torch.float32)
    
    # Compute statistics
    vwc_mean, vwc_lo, vwc_hi = improved_ci(vwc_stack.unsqueeze(-1))
    
    return {
        'vwc_mean': vwc_mean.squeeze().item() if hasattr(vwc_mean, 'item') else float(vwc_mean),
        'vwc_lo': vwc_lo.squeeze().item() if hasattr(vwc_lo, 'item') else float(vwc_lo), 
        'vwc_hi': vwc_hi.squeeze().item() if hasattr(vwc_hi, 'item') else float(vwc_hi),
        'vwc_samples': vwc_stack,
        'attenuation_mean': float(attenuation_mean),
        'observed_rssi': float(y_observed_mean),
        'predicted_dry_rssi': float(y_mean_dry_mean),
        'n_measurements': len(df_target),
        'method': 'partially_bayesian_original'
    }



def validate_vwc_estimation(df_all, guide_dry, mapping_dry, ns=3000, **kwargs):
    """
    Validate VWC estimation across all VWC levels in the dataset.
    """
    # Get unique VWC levels
    vwc_levels = sorted(df_all['vwc'].unique())
    # Use actual distances from your data instead of fixed ones
    available_distances = sorted(df_all['distance'].unique())
    distances = available_distances[::8]  # Sample every 8th distance to avoid too many
    
    print(f"Available distances: {available_distances[:5]}...{available_distances[-5:]}")
    print(f"Using distances for validation: {distances}")
    
    results = []
    
    for true_vwc in vwc_levels:
        print(f"Processing VWC: {true_vwc}%")
        for dist in distances:
            # Filter for specific VWC and distance (broader tolerance)
            df_subset = df_all[
                (np.abs(df_all['vwc'] - true_vwc) < 0.1) & 
                (np.abs(df_all['distance'] - dist) < 0.1) &  # Increased tolerance
                (df_all['antenna'] == 2)  # Use same antenna as training
            ].copy()
            
            if len(df_subset) < 2:  # Reduced requirement
                print(f"  Insufficient data for {true_vwc}% at {dist:.3f}m: {len(df_subset)} measurements")
                continue
                
            try:
                # Estimate VWC
                vwc_est = estimate_vwc_from_measurements(
                    df_subset, guide_dry, mapping_dry, ns=ns, 
                    target_distance=dist, **kwargs
                )
                
                results.append({
                    'true_vwc': true_vwc,
                    'distance': dist,
                    'estimated_vwc': vwc_est['vwc_mean'],
                    'vwc_lo': vwc_est['vwc_lo'],
                    'vwc_hi': vwc_est['vwc_hi'],
                    'attenuation': vwc_est['attenuation_mean'],
                    'observed_rssi': vwc_est['observed_rssi'],
                    'predicted_dry_rssi': vwc_est['predicted_dry_rssi'],
                    'n_measurements': vwc_est['n_measurements'],
                    'coverage': (vwc_est['vwc_lo'] <= true_vwc <= vwc_est['vwc_hi'])
                })
                
                print(f"  ✅ {true_vwc}% at {dist:.3f}m: Estimated {vwc_est['vwc_mean']:.1f}% "
                      f"[{vwc_est['vwc_lo']:.1f}%, {vwc_est['vwc_hi']:.1f}%]")
                
            except Exception as e:
                print(f"  ❌ Error estimating VWC for {true_vwc}% at {dist:.3f}m: {e}")
                continue
    
    # Convert to DataFrame for analysis
    results_df = pd.DataFrame(results)
    
    # Calculate validation metrics
    if len(results_df) > 0:
        mae = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']))
        rmse = np.sqrt(np.mean((results_df['estimated_vwc'] - results_df['true_vwc'])**2))
        coverage = np.mean(results_df['coverage'])
        
        validation_metrics = {
            'mae': mae,
            'rmse': rmse, 
            'coverage': coverage,
            'n_comparisons': len(results_df)
        }
        
        print(f"\n📊 Validation Summary:")
        print(f"   MAE: {mae:.2f}%")
        print(f"   RMSE: {rmse:.2f}%")
        print(f"   Coverage: {coverage:.2%}")
        print(f"   Comparisons: {len(results_df)}")
        
    else:
        validation_metrics = {'error': 'No valid comparisons found'}
        print("❌ No valid VWC comparisons found!")
    
    return {
        'results_df': results_df,
        'metrics': validation_metrics
    }

# Add these functions at the END of regression2_2.py, before the closing comment

@torch.no_grad() 
def estimate_vwc_bayesian(df_measurements, guide_dry, mapping_dry, ns=5000, **kwargs):
    """
    Fully Bayesian VWC estimation using posterior predictive distributions.
    
    This preserves the Bayesian nature of your inference pipeline by:
    1. Sampling from the posterior of RFID model parameters
    2. For each sample, computing the posterior predictive RSSI for dry soil
    3. Computing attenuation for that sample
    4. Converting attenuation to VWC using the quadratic model
    5. Aggregating VWC samples to get posterior distribution
    """
    print(f"🧮 Starting Bayesian VWC estimation with {ns} samples...")
    
    # Get posterior predictive samples for dry soil at measurement locations
    results_dry = posterior_predictive(
        df_measurements, guide_dry, mapping_dry, 
        ns=ns, return_full_samples=True, **kwargs
    )
    
    # Extract samples: [ns, n_measurements]
    y_samples_dry = results_dry['y'][3]  # Full sample tensor
    
    # Observed RSSI values
    y_observed = torch.tensor(df_measurements['rssi'].values, dtype=torch.float32)
    
    # For each posterior sample, compute VWC
    vwc_samples = []
    attenuation_samples = []
    
    for i in range(ns):
        # Get dry soil prediction for this posterior sample
        if y_samples_dry.dim() == 2:
            y_dry_sample = y_samples_dry[i]  # Shape: [n_measurements]
        else:
            y_dry_sample = y_samples_dry[i:i+1]
        
        # Compute attenuation for each measurement
        attenuations = y_dry_sample - y_observed
        
        # Average attenuation across measurements (or use other aggregation)
        if len(attenuations) > 1:
            # You could also model spatial correlation here
            mean_attenuation = attenuations.mean()
        else:
            mean_attenuation = attenuations[0]
        
        # Convert attenuation to VWC using quadratic model
        # This step could also be made Bayesian with uncertainty in the coefficients
        vwc_sample = solve_vwc_quadratic(mean_attenuation.item())
        
        vwc_samples.append(float(vwc_sample))
        attenuation_samples.append(float(mean_attenuation))
    
    # Convert to posterior distribution
    vwc_samples = torch.tensor(vwc_samples, dtype=torch.float32)
    attenuation_samples = torch.tensor(attenuation_samples, dtype=torch.float32)
    
    # Compute Bayesian statistics
    vwc_mean, vwc_lo, vwc_hi = improved_ci(vwc_samples.unsqueeze(-1))
    atten_mean = attenuation_samples.mean()
    
    # Additional Bayesian diagnostics
    vwc_std = vwc_samples.std()
    vwc_median = torch.median(vwc_samples)
    
    # Probability that VWC > certain thresholds (useful for decision making)
    prob_dry = (vwc_samples <= 2.0).float().mean()  # P(VWC ≤ 2%)
    prob_wet = (vwc_samples >= 15.0).float().mean()  # P(VWC ≥ 15%)
    
    return {
        'vwc_mean': vwc_mean.squeeze().item(),
        'vwc_median': vwc_median.item(), 
        'vwc_std': vwc_std.item(),
        'vwc_lo': vwc_lo.squeeze().item(),
        'vwc_hi': vwc_hi.squeeze().item(),
        'vwc_samples': vwc_samples,  # Full posterior samples
        'attenuation_mean': atten_mean.item(),
        'attenuation_samples': attenuation_samples,
        'probabilities': {
            'dry_soil': prob_dry.item(),    # P(VWC ≤ 2%)
            'wet_soil': prob_wet.item(),    # P(VWC ≥ 15%)
        },
        'n_measurements': len(df_measurements),
        'n_posterior_samples': ns,
        'method': 'bayesian_posterior_predictive'
    }


def estimate_vwc_hierarchical_bayesian(df_measurements, guide_dry, mapping_dry, 
                                     ns=5000, include_quad_uncertainty=True, **kwargs):
    """
    Advanced Bayesian VWC estimation that also includes uncertainty in the 
    VWC-attenuation relationship (quadratic coefficients).
    """
    print(f"🧮 Starting Hierarchical Bayesian VWC estimation...")
    
    # Your dry soil posterior predictive (same as before)
    results_dry = posterior_predictive(
        df_measurements, guide_dry, mapping_dry, 
        ns=ns, return_full_samples=True, **kwargs
    )
    
    y_samples_dry = results_dry['y'][3]
    y_observed = torch.tensor(df_measurements['rssi'].values, dtype=torch.float32)
    
    vwc_samples = []
    
    # If including quadratic uncertainty, define priors for coefficients
    if include_quad_uncertainty:
        # Add uncertainty to your quadratic coefficients!
        # Current: a = -0.0577, b = 2.2456, c = -0.5126
        # Make them random variables:
        a_prior = dist.Normal(-0.0577, 0.005)  # Small uncertainty around fitted value
        b_prior = dist.Normal(2.2456, 0.05)   
        c_prior = dist.Normal(-0.5126, 0.02)
    
    for i in range(ns):
        # Dry soil prediction sample
        if y_samples_dry.dim() == 2:
            y_dry_sample = y_samples_dry[i]
        else:
            y_dry_sample = y_samples_dry[i:i+1]
        
        # Attenuation calculation
        attenuations = y_dry_sample - y_observed
        mean_attenuation = attenuations.mean().item()
        
        # Sample quadratic coefficients (if including uncertainty)
        if include_quad_uncertainty:
            a_sample = a_prior.sample().item()
            b_sample = b_prior.sample().item() 
            c_sample = c_prior.sample().item()
            
            # Solve quadratic with sampled coefficients
            discriminant = b_sample**2 - 4*a_sample*(c_sample + mean_attenuation)
            if discriminant >= 0:
                vwc_sample = (-b_sample + np.sqrt(discriminant)) / (2*a_sample)
                vwc_sample = np.clip(vwc_sample, 0, 100)
            else:
                vwc_sample = 0.0  # Fallback for negative discriminant
        else:
            # Use deterministic coefficients
            vwc_sample = solve_vwc_quadratic(mean_attenuation)
        
        vwc_samples.append(float(vwc_sample))
    
    # Same posterior processing as before
    vwc_samples = torch.tensor(vwc_samples, dtype=torch.float32)
    vwc_mean, vwc_lo, vwc_hi = improved_ci(vwc_samples.unsqueeze(-1))
    
    return {
        'vwc_mean': vwc_mean.squeeze().item(),
        'vwc_lo': vwc_lo.squeeze().item(),
        'vwc_hi': vwc_hi.squeeze().item(),
        'vwc_samples': vwc_samples,
        'vwc_std': vwc_samples.std().item(),
        'n_measurements': len(df_measurements),
        'method': 'hierarchical_bayesian',
        'quad_uncertainty_included': include_quad_uncertainty
    }


def validate_vwc_estimation_fully_bayesian(df_all, guide_dry, mapping_dry, ns=3000, **kwargs):
    """
    Comprehensive VWC validation using fully Bayesian estimation.
    """
    print("🚀 Starting FULLY BAYESIAN VWC validation...")
    
    unique_combos = df_all.groupby(['vwc', 'distance', 'frequencyMHz']).size().reset_index(name='count')
    print(f"📊 Found {len(unique_combos)} unique combinations")
    
    all_results = []
    failed_tests = 0
    
    for idx, combo in unique_combos.iterrows():
        vwc_true = combo['vwc']
        distance = combo['distance'] 
        frequency = combo['frequencyMHz']
        
        # Get test data
        test_data = df_all[
            (df_all['vwc'] == vwc_true) & 
            (np.abs(df_all['distance'] - distance) < 0.005) &
            (np.abs(df_all['frequencyMHz'] - frequency) < 0.1)
        ].copy()
        
        if len(test_data) == 0:
            continue
            
        try:
            # USE BAYESIAN ESTIMATION
            vwc_result = estimate_vwc_bayesian(
                test_data, guide_dry, mapping_dry,
                target_distance=distance, ns=ns, **kwargs
            )
            
            # Extract results
            vwc_est = vwc_result['vwc_mean']
            vwc_lo = vwc_result['vwc_lo'] 
            vwc_hi = vwc_result['vwc_hi']
            vwc_std = vwc_result['vwc_std']
            
            error = abs(vwc_est - vwc_true)
            coverage = 1 if (vwc_lo <= vwc_true <= vwc_hi) else 0
            ci_width = vwc_hi - vwc_lo
            
            # Store enhanced results
            all_results.append({
                'true_vwc': vwc_true,
                'estimated_vwc': vwc_est,
                'vwc_std': vwc_std,  # Posterior standard deviation
                'vwc_lo': vwc_lo,
                'vwc_hi': vwc_hi, 
                'error': error,
                'coverage': coverage,
                'ci_width': ci_width,
                'distance': distance,
                'frequency': frequency,
                'prob_dry': vwc_result['probabilities']['dry_soil'],
                'prob_wet': vwc_result['probabilities']['wet_soil'],
                'n_measurements': len(test_data),
                'n_posterior_samples': ns,
                'combo_id': f"VWC{vwc_true}_D{distance:.3f}_F{frequency:.1f}"
            })
            
        except Exception as e:
            failed_tests += 1
            print(f"❌ Failed: VWC={vwc_true}%, D={distance:.3f}m, F={frequency:.1f}MHz")
            continue
            
        if (idx + 1) % 50 == 0:
            print(f"Progress: {idx + 1}/{len(unique_combos)} ({100*(idx+1)/len(unique_combos):.1f}%)")
    
    # Process results
    results_df = pd.DataFrame(all_results)
    
    if len(results_df) > 0:
        # Enhanced metrics that emphasize the Bayesian nature
        metrics = {
            'total_tests': len(results_df),
            'failed_tests': failed_tests,
            'success_rate': len(results_df) / (len(results_df) + failed_tests) * 100,
            'mae': results_df['error'].mean(),
            'rmse': np.sqrt((results_df['error']**2).mean()),
            'coverage': results_df['coverage'].mean() * 100,
            'mean_posterior_std': results_df['vwc_std'].mean(),  # Average posterior uncertainty
            'mean_ci_width': results_df['ci_width'].mean(),
            'within_1_percent': (results_df['error'] <= 1.0).mean() * 100,
            'within_2_percent': (results_df['error'] <= 2.0).mean() * 100,
            'within_5_percent': (results_df['error'] <= 5.0).mean() * 100,
            'method': 'fully_bayesian_posterior_predictive'
        }
        
        print(f"\n🎯 === BAYESIAN VWC VALIDATION RESULTS ===")
        print(f"Method: Fully Bayesian Posterior Predictive")
        print(f"Total tests: {metrics['total_tests']}")
        print(f"Success rate: {metrics['success_rate']:.1f}%")
        print(f"MAE: {metrics['mae']:.2f}%")
        print(f"RMSE: {metrics['rmse']:.2f}%") 
        print(f"Coverage: {metrics['coverage']:.1f}%")
        print(f"Mean Posterior Std: {metrics['mean_posterior_std']:.2f}%")
        print(f"Within ±1%: {metrics['within_1_percent']:.1f}%")
        print(f"Within ±2%: {metrics['within_2_percent']:.1f}%")
        print(f"Within ±5%: {metrics['within_5_percent']:.1f}%")
        
        return {
            'results_df': results_df,
            'metrics': metrics
        }
    else:
        return {'error': 'No valid Bayesian comparisons found'}
# Replace the existing validate_vwc_estimation function with this enhanced version

# Add this debugging function to regression2_2.py

@torch.no_grad()
def estimate_vwc_bayesian_debug(df_measurements, guide_dry, mapping_dry, ns=5000, **kwargs):
    """
    Debug version of Bayesian VWC estimation with detailed error reporting.
    """
    print(f"🔍 DEBUG: Starting Bayesian estimation with {len(df_measurements)} measurements...")
    
    try:
        # Step 1: Check input data
        print(f"   Input data shape: {df_measurements.shape}")
        print(f"   RSSI range: {df_measurements['rssi'].min():.1f} to {df_measurements['rssi'].max():.1f}")
        print(f"   Distance range: {df_measurements['distance'].min():.3f} to {df_measurements['distance'].max():.3f}")
        
        # Step 2: Try posterior predictive
        print("   Attempting posterior predictive...")
        results_dry = posterior_predictive(
            df_measurements, guide_dry, mapping_dry, 
            ns=ns, return_full_samples=True, **kwargs
        )
        print("   ✅ Posterior predictive successful")
        
        # Step 3: Check results structure
        print(f"   Results keys: {list(results_dry.keys())}")
        y_samples_dry = results_dry['y'][3]  # Full sample tensor
        print(f"   Y samples shape: {y_samples_dry.shape}")
        
        # Step 4: Check observed data
        y_observed = torch.tensor(df_measurements['rssi'].values, dtype=torch.float32)
        print(f"   Observed RSSI shape: {y_observed.shape}")
        print(f"   Observed RSSI: {y_observed}")
        
        # Step 5: Try one sample calculation
        if y_samples_dry.dim() == 2:
            y_dry_sample = y_samples_dry[0]  # First sample
        else:
            y_dry_sample = y_samples_dry[0:1]
        
        print(f"   First dry sample: {y_dry_sample}")
        
        # Calculate attenuation
        attenuations = y_dry_sample - y_observed
        print(f"   Attenuations: {attenuations}")
        
        if len(attenuations) > 1:
            mean_attenuation = attenuations.mean()
        else:
            mean_attenuation = attenuations[0]
        
        print(f"   Mean attenuation: {mean_attenuation}")
        
        # Try VWC calculation
        vwc_sample = solve_vwc_quadratic(mean_attenuation.item())
        print(f"   VWC sample: {vwc_sample}")
        
        return {
            'status': 'success',
            'debug_info': {
                'n_measurements': len(df_measurements),
                'y_samples_shape': y_samples_dry.shape,
                'mean_attenuation': float(mean_attenuation),
                'vwc_sample': float(vwc_sample)
            }
        }
        
    except Exception as e:
        print(f"   ❌ ERROR: {str(e)}")
        print(f"   Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        
        return {
            'status': 'failed',
            'error': str(e),
            'error_type': type(e).__name__
        }


# Simplified working version
@torch.no_grad()
def estimate_vwc_bayesian_simple(df_measurements, guide_dry, mapping_dry, ns=1000, **kwargs):
    """
    Simplified Bayesian VWC estimation that should work.
    """
    print(f"🧮 Starting SIMPLE Bayesian VWC estimation with {ns} samples...")
    
    # Get posterior predictive samples for dry soil
    results_dry = posterior_predictive(
        df_measurements, guide_dry, mapping_dry, 
        ns=ns, return_full_samples=True, **kwargs
    )
    
    # Extract the mean and samples
    y_mean_dry, y_lo_dry, y_hi_dry, y_samples_dry = results_dry['y']
    
    # Observed RSSI values
    y_observed = torch.tensor(df_measurements['rssi'].values, dtype=torch.float32)
    
    # Calculate VWC for each posterior sample
    vwc_samples = []
    
    for i in range(ns):
        try:
            # Get prediction sample for this iteration
            if y_samples_dry.dim() == 2:  # [ns, n_measurements]
                y_pred_sample = y_samples_dry[i]
            else:  # [ns] single measurement
                y_pred_sample = y_samples_dry[i:i+1]
            
            # Calculate attenuation (dry prediction - observed)
            if len(y_observed) > 1:
                # Multiple measurements - use means
                attenuation = y_pred_sample.mean() - y_observed.mean()
            else:
                # Single measurement
                attenuation = y_pred_sample[0] - y_observed[0]
            
            # Convert to scalar
            atten_val = attenuation.item() if hasattr(attenuation, 'item') else float(attenuation)
            
            # Convert attenuation to VWC using quadratic model
            vwc_val = solve_vwc_quadratic(atten_val)
            
            # Ensure valid VWC range
            vwc_val = np.clip(vwc_val, 0, 100)
            
            vwc_samples.append(vwc_val)
            
        except Exception as e:
            # Skip failed samples
            continue
    
    if len(vwc_samples) == 0:
        raise ValueError("No valid VWC samples generated")
    
    # Convert to tensor and compute statistics
    vwc_tensor = torch.tensor(vwc_samples, dtype=torch.float32)
    vwc_mean, vwc_lo, vwc_hi = improved_ci(vwc_tensor.unsqueeze(-1))
    
    # Calculate some basic probabilities
    prob_dry = (vwc_tensor <= 2.0).float().mean()
    prob_wet = (vwc_tensor >= 15.0).float().mean()
    
    return {
        'vwc_mean': vwc_mean.squeeze().item(),
        'vwc_lo': vwc_lo.squeeze().item(),
        'vwc_hi': vwc_hi.squeeze().item(),
        'vwc_std': vwc_tensor.std().item(),
        'vwc_samples': vwc_tensor,
        'probabilities': {
            'dry_soil': prob_dry.item(),
            'wet_soil': prob_wet.item(),
        },
        'n_measurements': len(df_measurements),
        'n_posterior_samples': len(vwc_samples),
        'method': 'simple_bayesian'
    }

# Replace the validation function in regression2_2.py

def validate_vwc_estimation_working(df_all, guide_dry, mapping_dry, ns=1000, **kwargs):
    """
    Working VWC validation using simplified Bayesian estimation.
    """
    print("🚀 Starting WORKING Bayesian VWC validation...")
    
    unique_combos = df_all.groupby(['vwc', 'distance', 'frequencyMHz']).size().reset_index(name='count')
    print(f"📊 Found {len(unique_combos)} unique combinations")
    
    all_results = []
    failed_tests = 0
    
    # Test first 20 combinations to debug
    test_limit = min(20, len(unique_combos))
    print(f"🔬 Testing first {test_limit} combinations for debugging...")
    
    for idx, combo in unique_combos.iterrows():
        if idx >= test_limit:  # Limit for debugging
            break
            
        vwc_true = combo['vwc']
        distance = combo['distance'] 
        frequency = combo['frequencyMHz']
        
        # Get test data
        test_data = df_all[
            (df_all['vwc'] == vwc_true) & 
            (np.abs(df_all['distance'] - distance) < 0.005) &
            (np.abs(df_all['frequencyMHz'] - frequency) < 0.1)
        ].copy()
        
        if len(test_data) == 0:
            continue
            
        print(f"\n🧪 Testing VWC={vwc_true}%, D={distance:.3f}m, F={frequency:.1f}MHz")
        
        try:
            # First try debug version
            debug_result = estimate_vwc_bayesian_debug(
                test_data, guide_dry, mapping_dry, ns=100, **kwargs
            )
            
            if debug_result['status'] == 'success':
                # Now try the working version
                vwc_result = estimate_vwc_bayesian_simple(
                    test_data, guide_dry, mapping_dry, ns=ns, **kwargs
                )
                
                # Store results
                vwc_est = vwc_result['vwc_mean']
                vwc_lo = vwc_result['vwc_lo'] 
                vwc_hi = vwc_result['vwc_hi']
                
                error = abs(vwc_est - vwc_true)
                coverage = 1 if (vwc_lo <= vwc_true <= vwc_hi) else 0
                ci_width = vwc_hi - vwc_lo
                
                all_results.append({
                    'true_vwc': vwc_true,
                    'estimated_vwc': vwc_est,
                    'vwc_std': vwc_result['vwc_std'],
                    'vwc_lo': vwc_lo,
                    'vwc_hi': vwc_hi, 
                    'error': error,
                    'coverage': coverage,
                    'ci_width': ci_width,
                    'distance': distance,
                    'frequency': frequency,
                    'n_measurements': len(test_data),
                    'combo_id': f"VWC{vwc_true}_D{distance:.3f}_F{frequency:.1f}"
                })
                
                print(f"   ✅ Success: Est={vwc_est:.1f}%, True={vwc_true}%, Error={error:.2f}%")
            else:
                print(f"   ❌ Debug failed: {debug_result['error']}")
                failed_tests += 1
                
        except Exception as e:
            failed_tests += 1
            print(f"   ❌ Exception: {str(e)}")
            continue
    
    # Process results
    results_df = pd.DataFrame(all_results)
    
    if len(results_df) > 0:
        metrics = {
            'total_tests': len(results_df),
            'failed_tests': failed_tests,
            'mae': results_df['error'].mean(),
            'rmse': np.sqrt((results_df['error']**2).mean()),
            'coverage': results_df['coverage'].mean() * 100,
            'method': 'working_bayesian_debug'
        }
        
        print(f"\n🎯 === WORKING BAYESIAN RESULTS ===")
        print(f"Successful tests: {metrics['total_tests']}")
        print(f"Failed tests: {metrics['failed_tests']}")
        print(f"MAE: {metrics['mae']:.2f}%")
        print(f"RMSE: {metrics['rmse']:.2f}%")
        print(f"Coverage: {metrics['coverage']:.1f}%")
        
        return {
            'results_df': results_df,
            'metrics': metrics
        }
    else:
        return {'error': 'All tests failed - check debug output above'}

def validate_vwc_estimation_comprehensive(df_all, guide_dry, mapping_dry, ns=3000, **kwargs):
    """
    Comprehensive VWC estimation validation with extensive test cases.
    """
    # Get unique VWC levels and distances
    vwc_levels = sorted(df_all['vwc'].unique())
    available_distances = sorted(df_all['distance'].unique())
    frequencies = sorted(df_all['frequencyMHz'].unique())
    
    print(f"📊 Available VWC levels: {vwc_levels}")
    print(f"📊 Available distances: {len(available_distances)} points ({available_distances[0]:.3f} - {available_distances[-1]:.3f}m)")
    print(f"📊 Available frequencies: {frequencies}")
    
    # Test scenarios: More comprehensive coverage
    test_scenarios = []
    
    # Scenario 1: Regular distance sampling for each VWC
    distance_samples = available_distances[::4]  # Every 4th distance
    for vwc in vwc_levels:
        for dist in distance_samples:
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,  # All frequencies
                'description': f'Regular sampling: {vwc}% at {dist:.3f}m'
            })
    
    # Scenario 2: Close-range tests (challenging)
    close_distances = [d for d in available_distances if d < 1.5][:5]
    for vwc in [0, 8, 16]:  # Sample VWC levels
        for dist in close_distances:
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'Close range: {vwc}% at {dist:.3f}m'
            })
    
    # Scenario 3: Far-range tests
    far_distances = [d for d in available_distances if d > 3.0][-5:]
    for vwc in [0, 12, 20]:
        for dist in far_distances:
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'Far range: {vwc}% at {dist:.3f}m'
            })
    
    # Scenario 4: Frequency-specific tests
    for freq in frequencies:
        middle_distances = available_distances[len(available_distances)//3:2*len(available_distances)//3:3]
        for vwc in [4, 8, 16]:
            for dist in middle_distances[:2]:  # Limit to 2 distances per frequency
                test_scenarios.append({
                    'vwc': vwc,
                    'distance': dist,
                    'frequency': freq,
                    'description': f'Freq-specific: {vwc}% at {dist:.3f}m, {freq}MHz'
                })
    
    # Scenario 5: High VWC stress tests
    high_vwc_levels = [v for v in vwc_levels if v >= 16]
    stress_distances = available_distances[::8]  # Sparse sampling
    for vwc in high_vwc_levels:
        for dist in stress_distances:
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'High VWC stress: {vwc}% at {dist:.3f}m'
            })
    
    # Scenario 6: Multiple measurements at same point (robustness test)
    robust_test_points = [
        (4.0, available_distances[len(available_distances)//4]),
        (12.0, available_distances[len(available_distances)//2]),
        (20.0, available_distances[3*len(available_distances)//4])
    ]
    for vwc, dist in robust_test_points:
        # Add multiple entries to test consistency
        for i in range(3):
            test_scenarios.append({
                'vwc': vwc,
                'distance': dist,
                'frequency': None,
                'description': f'Robustness test {i+1}: {vwc}% at {dist:.3f}m'
            })
    
    print(f"🧪 Total test scenarios: {len(test_scenarios)}")
    
    results = []
    failed_tests = 0
    
    for i, scenario in enumerate(test_scenarios):
        if i % 50 == 0:  # Progress indicator
            print(f"Progress: {i}/{len(test_scenarios)} ({100*i/len(test_scenarios):.1f}%)")
        
        # Build filter conditions
        conditions = (
            (np.abs(df_all['vwc'] - scenario['vwc']) < 0.1) & 
            (np.abs(df_all['distance'] - scenario['distance']) < 0.05) &  # Tighter tolerance
            (df_all['antenna'] == 2)  # Use same antenna as training
        )
        
        if scenario['frequency'] is not None:
            conditions &= (np.abs(df_all['frequencyMHz'] - scenario['frequency']) < 0.5)
        
        df_subset = df_all[conditions].copy()
        
        if len(df_subset) < 1:  # More lenient requirement
            failed_tests += 1
            continue
            
        try:
            # Estimate VWC
            vwc_est = estimate_vwc_from_measurements(
                df_subset, guide_dry, mapping_dry, ns=ns, 
                target_distance=scenario['distance'], **kwargs
            )
            
            results.append({
                'true_vwc': scenario['vwc'],
                'distance': scenario['distance'],
                'frequency': scenario.get('frequency', 'All'),
                'estimated_vwc': vwc_est['vwc_mean'],
                'vwc_lo': vwc_est['vwc_lo'],
                'vwc_hi': vwc_est['vwc_hi'],
                'attenuation': vwc_est['attenuation_mean'],
                'observed_rssi': vwc_est['observed_rssi'],
                'predicted_dry_rssi': vwc_est['predicted_dry_rssi'],
                'n_measurements': vwc_est['n_measurements'],
                'coverage': (vwc_est['vwc_lo'] <= scenario['vwc'] <= vwc_est['vwc_hi']),
                'scenario': scenario['description']
            })
            
        except Exception as e:
            failed_tests += 1
            continue
    
    # Convert to DataFrame for analysis
    results_df = pd.DataFrame(results)
    
    print(f"\n📊 === COMPREHENSIVE VALIDATION RESULTS ===")
    print(f"Successful tests: {len(results_df)}")
    print(f"Failed tests: {failed_tests}")
    print(f"Success rate: {len(results_df)/(len(results_df)+failed_tests):.1%}")
    
    # Calculate validation metrics
    if len(results_df) > 0:
        mae = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']))
        rmse = np.sqrt(np.mean((results_df['estimated_vwc'] - results_df['true_vwc'])**2))
        coverage = np.mean(results_df['coverage'])
        
        # Additional detailed metrics
        within_1_percent = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']) <= 1.0)
        within_2_percent = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']) <= 2.0)
        within_5_percent = np.mean(np.abs(results_df['estimated_vwc'] - results_df['true_vwc']) <= 5.0)
        
        # Performance by VWC level
        print(f"\n📈 Overall Metrics:")
        print(f"   MAE: {mae:.2f}%")
        print(f"   RMSE: {rmse:.2f}%")
        print(f"   Coverage: {coverage:.2%}")
        print(f"   Within ±1%: {within_1_percent:.2%}")
        print(f"   Within ±2%: {within_2_percent:.2%}")
        print(f"   Within ±5%: {within_5_percent:.2%}")
        
        # Performance breakdown by VWC level
        print(f"\n📊 Performance by VWC Level:")
        vwc_performance = results_df.groupby('true_vwc').agg({
            'estimated_vwc': ['count', 'mean'],
            'coverage': 'mean'
        }).round(3)
        
        for vwc in sorted(results_df['true_vwc'].unique()):
            subset = results_df[results_df['true_vwc'] == vwc]
            mae_vwc = np.mean(np.abs(subset['estimated_vwc'] - subset['true_vwc']))
            coverage_vwc = np.mean(subset['coverage'])
            print(f"   VWC {vwc:4.1f}%: MAE={mae_vwc:.2f}%, Coverage={coverage_vwc:.2%}, N={len(subset)}")
        
        validation_metrics = {
            'mae': mae,
            'rmse': rmse, 
            'coverage': coverage,
            'within_1_percent': within_1_percent,
            'within_2_percent': within_2_percent,
            'within_5_percent': within_5_percent,
            'n_comparisons': len(results_df),
            'success_rate': len(results_df)/(len(results_df)+failed_tests)
        }
        
    else:
        validation_metrics = {'error': 'No valid comparisons found'}
        print("❌ No valid VWC comparisons found!")
    
    return {
        'results_df': results_df,
        'metrics': validation_metrics
    }
# =================================================================================================================================== #