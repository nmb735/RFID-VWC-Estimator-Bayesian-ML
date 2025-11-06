import torch, pyro, pandas as pd
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.optim import ClippedAdam
from pyro.infer.autoguide import AutoNormal
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# Data preparation
# =========================================================
def make_tensors(df, antenna_to_idx=None, tag_to_idx=None):
    y_rssi   = torch.tensor(df['rssi'].values,        dtype=torch.float32)
    ptx_meas = torch.tensor(df['power_dbm'].values,   dtype=torch.float32)
    lam      = torch.tensor(df['lambda'].values,      dtype=torch.float32)
    D        = torch.tensor(df['distance'].values,    dtype=torch.float32)

    # dB loss term (one-way). Beta will learn ~2 for backscatter round-trip.
    base_term = -20.0 * torch.log10(4.0 * torch.pi * D / lam)

    # Antenna index mapping
    if antenna_to_idx is None:
        ants = pd.Categorical(df["antenna"])
        antenna_idx = torch.tensor(ants.codes, dtype=torch.long)
        A = len(ants.categories)
        antenna_to_idx = {cat: i for i, cat in enumerate(ants.categories)}
    else:
        antenna_idx = torch.tensor([antenna_to_idx[a] for a in df["antenna"]], dtype=torch.long)
        A = len(set(antenna_to_idx.values()))

    # Tag index mapping (use EPC or tag_name)
    tag_key = "EPC" if "EPC" in df.columns else "tag_name"
    if tag_to_idx is None:
        tags = pd.Categorical(df[tag_key])
        tag_idx = torch.tensor(tags.codes, dtype=torch.long)
        T = len(tags.categories)
        tag_to_idx = {cat: i for i, cat in enumerate(tags.categories)}
    else:
        tag_idx = torch.tensor([tag_to_idx[t] for t in df[tag_key]], dtype=torch.long)
        T = len(set(tag_to_idx.values()))

    return y_rssi, ptx_meas, base_term, antenna_idx, A, antenna_to_idx, tag_idx, T, tag_to_idx

# =========================================================
# Model
# =========================================================
def model(y_rssi, ptx_meas, base_term, antenna_idx, A, tag_idx, T,
          obs_sigma=0.1, ptx_sigma=1.0, tie_rx_to_tx=True):
    N = ptx_meas.shape[0]

    # ----- Hyperpriors -----
    # Antenna TX gain (per antenna), centered near datasheet 6±2 dBi
    mu_gtx    = pyro.sample("mu_GTX",    dist.Normal(torch.tensor(6.0), torch.tensor(2.0)))
    sigma_gtx = pyro.sample("sigma_GTX", dist.HalfNormal(torch.tensor(2.0)))

    # Antenna cable loss (per antenna), center with your VNA later (1±2 dB as placeholder)
    mu_cl     = pyro.sample("mu_CL",     dist.Normal(torch.tensor(1.0), torch.tensor(2.0)))
    sigma_cl  = pyro.sample("sigma_CL",  dist.HalfNormal(torch.tensor(2.0)))

    # Optional separate reader RX gain (per antenna)
    if not tie_rx_to_tx:
        mu_grx    = pyro.sample("mu_GRX",    dist.Normal(torch.tensor(0.0), torch.tensor(3.0)))
        sigma_grx = pyro.sample("sigma_GRX", dist.HalfNormal(torch.tensor(3.0)))

    # Tag random effects (absorb σ_eff, polarization mismatch, etc.)
    sigma_tag = pyro.sample("sigma_tag", dist.HalfNormal(torch.tensor(5.0)))  # wide at first

    # Two-way coefficient ~ 2 (forward + return)
    beta = pyro.sample("beta", dist.Normal(torch.tensor(2.0), torch.tensor(0.5)))

    # ----- Plates -----
    with pyro.plate("antenna_plate", A):
        G_TX = pyro.sample("G_TX", dist.Normal(mu_gtx, sigma_gtx))  # per antenna
        C_L  = pyro.sample("C_L",  dist.Normal(mu_cl,  sigma_cl))   # per antenna
        if not tie_rx_to_tx:
            G_RX = pyro.sample("G_RX", dist.Normal(mu_grx, sigma_grx))  # per antenna

    with pyro.plate("tag_plate", T):
        b_tag = pyro.sample("b_tag", dist.Normal(torch.tensor(0.0), sigma_tag))  # per tag offset (dB)

    # Per-measurement latent "true" TX power (around instrument setting)
    with pyro.plate("data_plate", N):
        P_TX_true = pyro.sample("P_TX_true", dist.Normal(ptx_meas, ptx_sigma))

        gtx_i = G_TX.index_select(0, antenna_idx)
        cl_i  = C_L.index_select(0,  antenna_idx)
        if tie_rx_to_tx:
            grx_i = gtx_i
        else:
            grx_i = G_RX.index_select(0, antenna_idx)

        btag_i = b_tag.index_select(0, tag_idx)

        # Mean received power (dBm)
        mu = P_TX_true + gtx_i + grx_i - 2.0 * cl_i + beta * base_term + btag_i

        pyro.sample("y", dist.Normal(mu, obs_sigma), obs=y_rssi)

# =========================================================
# Fit / Predict
# =========================================================
def fit(df, num_steps=5000, lr=5e-3, seed=0, tie_rx_to_tx=True):
    pyro.set_rng_seed(seed)
    pyro.clear_param_store()
    y, ptx, base, ant_idx, A, ant_map, tag_idx, T, tag_map = make_tensors(df)

    guide = AutoNormal(lambda: model(y, ptx, base, ant_idx, A, tag_idx, T, tie_rx_to_tx=tie_rx_to_tx))
    svi = SVI(lambda: model(y, ptx, base, ant_idx, A, tag_idx, T, tie_rx_to_tx=tie_rx_to_tx),
              guide, ClippedAdam({"lr": lr}), Trace_ELBO())

    for step in range(num_steps):
        loss = svi.step()
        if step % 500 == 0:
            print(f"[{step:04d}] ELBO: {loss:.2f}")

    return guide, {"antenna": ant_map, "tag": tag_map, "A": A, "T": T}, (y, ptx, base, ant_idx, tag_idx)

@torch.no_grad()
def posterior_predictive(df, guide, mapping, ns=500, tie_rx_to_tx=True):
    import pyro.poutine as poutine
    
    # IMPORTANT: Recompute base_term for the NEW data
    y, ptx, base, ant_idx, A, _, tag_idx, T, _ = make_tensors(
        df, mapping["antenna"], mapping["tag"]
    )
    N_new = ptx.shape[0]
    
    # Rest of the function stays the same...
    global_params = ["mu_GTX", "sigma_GTX", "mu_CL", "sigma_CL", "sigma_tag", "beta",
                     "G_TX", "C_L", "b_tag"]
    if not tie_rx_to_tx:
        global_params.extend(["mu_GRX", "sigma_GRX", "G_RX"])
    
    posterior_samples = []
    for _ in range(ns):
        guide_trace = poutine.trace(guide).get_trace()
        sample_dict = {name: guide_trace.nodes[name]["value"] 
                      for name in global_params 
                      if name in guide_trace.nodes}
        posterior_samples.append(sample_dict)
    
    predictions = []
    for sample_dict in posterior_samples:
        conditioned_model = poutine.condition(
            lambda: model(y_rssi=None, ptx_meas=ptx, base_term=base,  # ← base is recomputed
                         antenna_idx=ant_idx, A=A, tag_idx=tag_idx, T=T,
                         tie_rx_to_tx=tie_rx_to_tx),
            data=sample_dict
        )
        trace = poutine.trace(conditioned_model).get_trace()
        predictions.append(trace.nodes["y"]["value"])
    
    y_s = torch.stack(predictions)
    y_mean = y_s.mean(0)
    y_lo = y_s.kthvalue(int(0.025 * ns), 0).values
    y_hi = y_s.kthvalue(int(0.975 * ns), 0).values
    
    return y_mean, y_lo, y_hi, y_s

@torch.no_grad()
def prior_predictive(df, mapping=None, ns=500, tie_rx_to_tx=True):
    # Sample from the prior (no guide). Useful for prior vs posterior plots.
    y, ptx, base, ant_idx, A, ant_map, tag_idx, T, tag_map = make_tensors(df, None if mapping is None else mapping["antenna"],
                                                                          None if mapping is None else mapping["tag"])
    pred = Predictive(lambda: model(y_rssi=None, ptx_meas=ptx, base_term=base,
                                    antenna_idx=ant_idx, A=A, tag_idx=tag_idx, T=T,
                                    tie_rx_to_tx=tie_rx_to_tx),
                      num_samples=ns)()
    return pred  # contains prior draws for parameters and y

@torch.no_grad()
def summarize_posterior_params(guide, params=("beta","mu_GTX","sigma_GTX","mu_CL","sigma_CL","sigma_tag")):
    summ = {}
    for p in params:
        loc = pyro.param(f"{p}_loc").detach().cpu().item() if f"{p}_loc" in pyro.get_param_store() else None
        scale = pyro.param(f"{p}_scale").detach().cpu().item() if f"{p}_scale" in pyro.get_param_store() else None
        summ[p] = {"mean": loc, "sd": scale}
    return summ

def validation_metrics(y_true, y_mean, y_lo, y_hi):
    y_true = y_true.detach().cpu().numpy()
    y_mean = y_mean.detach().cpu().numpy()
    y_lo   = y_lo.detach().cpu().numpy()
    y_hi   = y_hi.detach().cpu().numpy()

    resid = y_true - y_mean
    mae   = np.mean(np.abs(resid))
    rmse  = np.sqrt(np.mean(resid**2))
    within95 = np.mean((y_true >= y_lo) & (y_true <= y_hi))
    return {"MAE": mae, "RMSE": rmse, "PICP_95": within95}