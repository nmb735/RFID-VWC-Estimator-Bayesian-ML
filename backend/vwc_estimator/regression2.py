
"""
Regression 2 (soil attenuation) for the RFID VWC estimator pipeline.

This stage extends regression1 by introducing an additional attenuation term
that depends on burial depth d:

  P_RX = P_TX + 2*G_TX - 2*C_L + RCS_tag
         - 40*log10(4*pi/lambda) - 40*beta*log10(R) - 40*alpha*log10(d)

Key idea:
- Reuse posteriors from regression1 as priors (optionally "hard" Delta priors).
- Learn the new soil coefficient alpha with a Gaussian prior (Normal).

The API is intentionally kept similar to regression1.py so notebooks can reuse it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import pyro
import pyro.distributions as dist
import pyro.poutine as poutine
from pyro.infer import SVI, Trace_ELBO, Predictive
from pyro.infer.autoguide import AutoNormal
from pyro.optim import ClippedAdam


# ----------------------------- config -----------------------------
EPS = 1e-6
C0 = 3e8  # speed of light [m/s]

_REG1_PRIORS: Optional[Dict[str, Any]] = None        # dict: {site: {'mean': tensor, 'sd': tensor}}  (from regression1.save_posterior_for_next_stage)
_REG1_HARD_PRIOR: bool = True                        # if True -> Delta(mean) for sites present in _REG1_PRIORS
_REG1_HARD_SCALE: float = 0.10                       # if not hard -> scale std by this factor (tight prior)


# ----------------------------- helpers -----------------------------
def _as_tensor(x, dtype=torch.float32) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(dtype=dtype)
    return torch.tensor(x, dtype=dtype)


def _filter_df_for_antenna(
    df: pd.DataFrame,
    keep_only_ant: Optional[int] = None,
    force_monostatic: bool = False,
    require_tx_eq_rx: bool = False,
) -> pd.DataFrame:
    """Filter rows for a specific antenna id, supporting monostatic and bistatic schemas."""
    if keep_only_ant is None:
        return df.copy()

    df2 = df.copy()

    # Monostatic schema: single 'antenna' column (like your datasets / regression1)
    monostatic = force_monostatic or (("antenna" in df2.columns) and ("tx_ant" not in df2.columns) and ("rx_ant" not in df2.columns))
    if monostatic:
        if "antenna" not in df2.columns:
            raise ValueError("keep_only_ant requested but no 'antenna' column present.")
        df2 = df2[df2["antenna"] == keep_only_ant]
    else:
        # Bistatic schema: tx_ant / rx_ant
        if "rx_ant" not in df2.columns:
            raise ValueError("Bistatic filtering requested but 'rx_ant' column missing.")
        df2 = df2[df2["rx_ant"] == keep_only_ant]
        if require_tx_eq_rx and ("tx_ant" in df2.columns):
            df2 = df2[df2["tx_ant"] == keep_only_ant]

    if df2.empty:
        raise ValueError(f"No rows remain after filtering for antenna={keep_only_ant}.")
    return df2


def _get_depth_col(df: pd.DataFrame) -> str:
    """Return the column name for burial depth."""
    for c in ["depth", "burial_depth", "tag_depth", "d"]:
        if c in df.columns:
            return c
    raise KeyError("No burial depth column found. Expected one of: depth, burial_depth, tag_depth, d.")


def _get_freq_hz(df: pd.DataFrame) -> torch.Tensor:
    """Return frequency in Hz as a tensor, based on available columns."""
    if "frequencyHz" in df.columns:
        return _as_tensor(df["frequencyHz"].values)
    if "frequencyMHz" in df.columns:
        return _as_tensor(df["frequencyMHz"].values) * 1e6
    if "freq_hz" in df.columns:
        return _as_tensor(df["freq_hz"].values)
    raise KeyError("No frequency column found. Expected one of: frequencyMHz, frequencyHz, freq_hz.")

def _fixed_from_reg1(name: str, fallback_dist=None):
    """
    If Reg-1 posterior exists, return posterior mean as a Tensor (deterministic).
    Otherwise, sample from fallback_dist (if provided).
    """
    if (_REG1_PRIORS is not None) and (name in _REG1_PRIORS):
        m = _REG1_PRIORS[name]["mean"]
        # ensure tensor on correct device later (caller can .to(device))
        return torch.as_tensor(m)
    if fallback_dist is None:
        raise KeyError(f"Missing reg1 prior for '{name}' and no fallback_dist provided.")
    return pyro.sample(name, fallback_dist)



def make_tensors(
    df: pd.DataFrame,
    tx_map: Optional[Dict[Any, int]] = None,
    rx_map: Optional[Dict[Any, int]] = None,
    tag_map: Optional[Dict[Any, int]] = None,
    force_monostatic: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """
    Convert a dataframe into tensors needed by the model.

    Required columns:
      - rssi   (or RSSI)
      - power_dbm (or ptx_dbm)
      - distance (meters)
      - depth (meters)  [or burial_depth/tag_depth/d]
      - frequencyMHz or frequencyHz

    For indexing:
      - monostatic: 'antenna'
      - bistatic: 'tx_ant' and 'rx_ant'
      - tag: 'EPC' or 'tag_name'
    """
    # y (RSSI)
    y_key = "rssi" if "rssi" in df.columns else ("RSSI" if "RSSI" in df.columns else None)
    if y_key is None:
        raise KeyError("No RSSI column found. Expected 'rssi' or 'RSSI'.")
    y_rssi = _as_tensor(df[y_key].values)

    # measured TX power
    if "power_dbm" in df.columns:
        ptx_meas = _as_tensor(df["power_dbm"].values)
    elif "ptx_dbm" in df.columns:
        ptx_meas = _as_tensor(df["ptx_dbm"].values)
    else:
        raise KeyError("No TX power column found. Expected 'power_dbm' or 'ptx_dbm'.")

    # distance R
    if "distance" not in df.columns:
        raise KeyError("No 'distance' column found.")
    R = _as_tensor(df["distance"].values).clamp_min(EPS)

    # burial depth d
    d_col = _get_depth_col(df)
    d = _as_tensor(df[d_col].values).clamp_min(EPS)

    # wavelength lambda
    if "lambda" in df.columns:
        lam = _as_tensor(df["lambda"].values).clamp_min(EPS)
    else:
        f_hz = _get_freq_hz(df).clamp_min(EPS)
        lam = (C0 / f_hz).clamp_min(EPS)

    # optional empirical sigma per obs
    sigma_emp = None
    if "sigma_obs_emp" in df.columns:
        sigma_emp = _as_tensor(df["sigma_obs_emp"].values).clamp_min(1e-4)

    # monostatic vs bistatic indexing
    monostatic = force_monostatic or (("antenna" in df.columns) and ("tx_ant" not in df.columns) and ("rx_ant" not in df.columns))
    if monostatic:
        col = "antenna"
        if col not in df.columns:
            raise KeyError("Monostatic mode requires 'antenna' column.")
        if tx_map is None:
            ant_cat = pd.Categorical(df[col])
            ant_idx = torch.tensor(ant_cat.codes, dtype=torch.long)
            A = len(ant_cat.categories)
            tx_map_out = {c: i for i, c in enumerate(ant_cat.categories)}
        else:
            ant_idx = torch.tensor([tx_map[a] for a in df[col]], dtype=torch.long)
            A = len(set(tx_map.values()))
            tx_map_out = tx_map
        tx_idx = ant_idx
        rx_idx = ant_idx
        TXA = RXA = A
        rx_map_out = tx_map_out
    else:
        # TX antenna
        if "tx_ant" not in df.columns or "rx_ant" not in df.columns:
            raise KeyError("Bistatic mode requires 'tx_ant' and 'rx_ant' columns.")
        if tx_map is None:
            tx_cat = pd.Categorical(df["tx_ant"])
            tx_idx = torch.tensor(tx_cat.codes, dtype=torch.long)
            TXA = len(tx_cat.categories)
            tx_map_out = {c: i for i, c in enumerate(tx_cat.categories)}
        else:
            tx_idx = torch.tensor([tx_map[a] for a in df["tx_ant"]], dtype=torch.long)
            TXA = len(set(tx_map.values()))
            tx_map_out = tx_map

        # RX antenna
        if rx_map is None:
            rx_cat = pd.Categorical(df["rx_ant"])
            rx_idx = torch.tensor(rx_cat.codes, dtype=torch.long)
            RXA = len(rx_cat.categories)
            rx_map_out = {c: i for i, c in enumerate(rx_cat.categories)}
        else:
            rx_idx = torch.tensor([rx_map[a] for a in df["rx_ant"]], dtype=torch.long)
            RXA = len(set(rx_map.values()))
            rx_map_out = rx_map

    # tag index
    tag_key = "EPC" if "EPC" in df.columns else ("tag_name" if "tag_name" in df.columns else None)
    if tag_key is None:
        raise KeyError("No tag id column found. Expected 'EPC' or 'tag_name'.")
    if tag_map is None:
        tg_cat = pd.Categorical(df[tag_key])
        tag_idx = torch.tensor(tg_cat.codes, dtype=torch.long)
        T = len(tg_cat.categories)
        tag_map_out = {c: i for i, c in enumerate(tg_cat.categories)}
    else:
        tag_idx = torch.tensor([tag_map[t] for t in df[tag_key]], dtype=torch.long)
        T = len(set(tag_map.values()))
        tag_map_out = tag_map

    meta = dict(monostatic=monostatic, TXA=TXA, RXA=RXA, T=T, tx_map=tx_map_out, rx_map=rx_map_out, tag_map=tag_map_out, depth_col=d_col)
    return y_rssi, ptx_meas, lam, R, d, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta


def _prior_from_reg1(name: str, default: dist.Distribution) -> dist.Distribution:
    """
    Build a prior distribution, optionally tightened around a regression-1 posterior.
    """
    global _REG1_PRIORS, _REG1_HARD_PRIOR, _REG1_HARD_SCALE
    reg1_priors = _REG1_PRIORS
    hard_prior = _REG1_HARD_PRIOR
    hard_scale = _REG1_HARD_SCALE

    if reg1_priors is None or (name not in reg1_priors):
        return default

    entry = reg1_priors[name]

    # expected format: {'mean': tensor, 'sd': tensor}
    if isinstance(entry, dict):
        m = torch.as_tensor(entry.get("mean"))
        s = entry.get("sd", None)
        if hard_prior or (s is None):
            return dist.Delta(m, event_dim=m.dim())
        s = torch.as_tensor(s).clamp_min(EPS)
        return dist.Normal(m, (s * float(hard_scale)).clamp_min(EPS))

    # fallback: raw tensor/scalar meaning "mean"
    m = torch.as_tensor(entry)
    return dist.Delta(m, event_dim=m.dim())


# ----------------------------- model -----------------------------
def model(
    y_rssi: torch.Tensor,
    ptx_meas: torch.Tensor,
    lam: torch.Tensor,
    R: torch.Tensor,
    d: torch.Tensor,
    sigma_emp: Optional[torch.Tensor],
    tx_idx: torch.Tensor,
    TXA: int,
    rx_idx: torch.Tensor,
    RXA: int,
    tag_idx: torch.Tensor,
    T: int,
    *,
    tie_rx_to_tx: bool = True,
    learn_rssi_offset: bool = True,
    heteroscedastic: bool = True,
    alpha_prior_mean: float = 0.0,
    alpha_prior_sd: float = 10.0,
) -> None:
    """
    Two-way Friis backscatter model + soil attenuation.

    Notes:
    - Most parameters can be locked to regression-1 posteriors.
    - alpha is new and is learned here; its prior is Gaussian Normal(alpha_prior_mean, alpha_prior_sd).
    """
    device = y_rssi.device
    N = ptx_meas.shape[0]

    # --- global / hyper priors ---
    mu_gtx = pyro.sample("mu_GTX", _prior_from_reg1("mu_GTX", dist.Normal(_as_tensor(6.0), _as_tensor(2.0)))).to(device)
    sigma_gtx = pyro.sample("sigma_GTX", _prior_from_reg1("sigma_GTX", dist.HalfNormal(_as_tensor(2.0)))).to(device).clamp_min(EPS)

    if tie_rx_to_tx:
        mu_grx, sigma_grx = mu_gtx, sigma_gtx
    else:
        mu_grx = pyro.sample("mu_GRX", _prior_from_reg1("mu_GRX", dist.Normal(_as_tensor(6.0), _as_tensor(2.0)))).to(device)
        sigma_grx = pyro.sample("sigma_GRX", _prior_from_reg1("sigma_GRX", dist.HalfNormal(_as_tensor(2.0)))).to(device).clamp_min(EPS)

    mu_CL = pyro.sample("mu_CL", _prior_from_reg1("mu_CL", dist.Normal(_as_tensor(3.0), _as_tensor(2.5)))).to(device)
    sigma_CL = pyro.sample("sigma_CL", _prior_from_reg1("sigma_CL", dist.HalfNormal(_as_tensor(2.5)))).to(device).clamp_min(EPS)

    beta = pyro.sample("beta", _prior_from_reg1("beta", dist.Normal(_as_tensor(2.0), _as_tensor(0.3)))).to(device)

    # --- NEW parameter (soil attenuation coefficient) ---
    alpha = pyro.sample(
        "alpha",
        _prior_from_reg1("alpha", dist.Normal(_as_tensor(alpha_prior_mean), _as_tensor(alpha_prior_sd)))
    ).to(device)

    pol_loss = _as_tensor(3.0).to(device)  # fixed circular-to-linear mismatch [dB]

    # Global RCS hyperpriors (scalars)
    mu_RCS = pyro.sample("mu_RCS", _prior_from_reg1("mu_RCS", dist.Normal(_as_tensor(0.0), _as_tensor(3.0)))).to(device)
    sigma_RCS = pyro.sample("sigma_RCS", _prior_from_reg1("sigma_RCS", dist.HalfNormal(_as_tensor(3.0)))).to(device).clamp_min(EPS)

    # Tag RCS [dBsm]
    if (_REG1_PRIORS is not None) and _REG1_HARD_PRIOR and ("RCS_tag" in _REG1_PRIORS):
        RCS_tag = torch.as_tensor(_REG1_PRIORS["RCS_tag"]["mean"], device=device).reshape(T)
        pyro.deterministic("RCS_tag", RCS_tag)
    else:
        with pyro.plate("tag_plate", T):
            RCS_tag = pyro.sample("RCS_tag", _prior_from_reg1("RCS_tag", dist.Normal(mu_RCS, sigma_RCS)))

    # --- Per-antenna params ---
    # TX antenna params (IMPORTANT: only ONE tx plate, to avoid "Multiple sample sites named 'tx_ant_plate'")
    if (_REG1_PRIORS is not None) and _REG1_HARD_PRIOR and ("G_TX" in _REG1_PRIORS) and ("C_TX" in _REG1_PRIORS):
        G_TX = torch.as_tensor(_REG1_PRIORS["G_TX"]["mean"], device=device).reshape(TXA)
        C_TX = torch.as_tensor(_REG1_PRIORS["C_TX"]["mean"], device=device).reshape(TXA)
        pyro.deterministic("G_TX", G_TX)
        pyro.deterministic("C_TX", C_TX)
    else:
        with pyro.plate("tx_ant_plate", TXA):
            # Gain TX
            if (_REG1_PRIORS is not None) and _REG1_HARD_PRIOR and ("G_TX" in _REG1_PRIORS):
                G_TX = torch.as_tensor(_REG1_PRIORS["G_TX"]["mean"], device=device).reshape(TXA)
                pyro.deterministic("G_TX", G_TX)
            else:
                G_TX = pyro.sample("G_TX", _prior_from_reg1("G_TX", dist.Normal(mu_gtx, sigma_gtx)))

            # Cable TX loss
            if (_REG1_PRIORS is not None) and _REG1_HARD_PRIOR and ("C_TX" in _REG1_PRIORS):
                C_TX = torch.as_tensor(_REG1_PRIORS["C_TX"]["mean"], device=device).reshape(TXA)
                pyro.deterministic("C_TX", C_TX)
            else:
                C_TX = pyro.sample("C_TX", _prior_from_reg1("C_TX", dist.Normal(mu_CL, sigma_CL)))

    # RX loss always exists (C_RX)
    if (_REG1_PRIORS is not None) and _REG1_HARD_PRIOR and ("C_RX" in _REG1_PRIORS):
        C_RX = torch.as_tensor(_REG1_PRIORS["C_RX"]["mean"], device=device).reshape(RXA)
        pyro.deterministic("C_RX", C_RX)
    else:
        with pyro.plate("rx_ant_plate", RXA):
            C_RX = pyro.sample("C_RX", _prior_from_reg1("C_RX", dist.Normal(mu_CL, sigma_CL)))

    # RX gain
    if tie_rx_to_tx:
        G_RX = G_TX
    else:
        if (_REG1_PRIORS is not None) and _REG1_HARD_PRIOR and ("G_RX" in _REG1_PRIORS):
            G_RX = torch.as_tensor(_REG1_PRIORS["G_RX"]["mean"], device=device).reshape(RXA)
            pyro.deterministic("G_RX", G_RX)
        else:
            # Different plate name from rx_ant_plate if you already used it above.
            # (Reusing the same plate name twice in one model execution can crash.)
            with pyro.plate("rx_gain_plate", RXA):
                G_RX = pyro.sample("G_RX", _prior_from_reg1("G_RX", dist.Normal(mu_grx, sigma_grx)))

    # Reader RSSI per-RX offset
    if learn_rssi_offset:
        if (_REG1_PRIORS is not None) and _REG1_HARD_PRIOR and ("alpha_rx" in _REG1_PRIORS):
            alpha_rx = torch.as_tensor(_REG1_PRIORS["alpha_rx"]["mean"], device=device).reshape(RXA)
            pyro.deterministic("alpha_rx", alpha_rx)
        else:
            with pyro.plate("rx_cal_plate", RXA):
                alpha_rx = pyro.sample(
                    "alpha_rx",
                    _prior_from_reg1("alpha_rx", dist.Normal(_as_tensor(0.0), _as_tensor(1.0)))
                )
    else:
        alpha_rx = torch.zeros(RXA, device=device)

    # Likelihood (Student-T)
    nu_raw = pyro.sample("nu_raw", dist.Gamma(_as_tensor(2.0), _as_tensor(1.0))).to(device)
    nu = nu_raw + 2.0  # df >= 2 (safe)

    if heteroscedastic:
        # Keep same functional form as regression1 so priors transfer cleanly.
        sigma_base = pyro.sample("sigma_base", _prior_from_reg1("sigma_base", dist.HalfNormal(_as_tensor(1.5)))).to(device)
        sigma_scale = pyro.sample("sigma_scale", _prior_from_reg1("sigma_scale", dist.HalfNormal(_as_tensor(0.5)))).to(device)
        sigma_per_obs = (sigma_base * (1.0 + sigma_scale * torch.log10(R.clamp_min(0.1)))).clamp_min(EPS)
    else:
        sigma_obs = pyro.sample("sigma_obs", _prior_from_reg1("sigma_obs", dist.HalfNormal(_as_tensor(2.0)))).to(device).clamp_min(EPS)
        sigma_per_obs = sigma_obs

    if sigma_emp is not None:
        sigma_total = torch.sqrt(sigma_per_obs**2 + sigma_emp.to(device)**2)
    else:
        sigma_total = sigma_per_obs

    # Noise floor (prevents degenerate likelihood / inf ELBO)
    sigma_total = sigma_total.clamp_min(0.10)

    # Index selection OUTSIDE the data plate
    gtx = G_TX.index_select(0, tx_idx)
    grx = G_RX.index_select(0, rx_idx)
    ctx = C_TX.index_select(0, tx_idx)
    crx = C_RX.index_select(0, rx_idx)
    rcs = RCS_tag.index_select(0, tag_idx)
    a_rx = alpha_rx.index_select(0, rx_idx)

    with pyro.plate("data_plate", N, dim=-1):
        P_TX_true = pyro.sample("P_TX_true", dist.Normal(ptx_meas, _as_tensor(0.75)))

        loss_dist = 40.0 * beta * torch.log10(R.clamp_min(EPS))
        buried = (d > 0).float()
        d_eff = (d / 0.01).clamp_min(0.0)
        loss_soil = buried * 40.0 * alpha * torch.log10(1.0 + d_eff)
        loss_freq = 40.0 * torch.log10((4.0 * torch.pi / lam).clamp_min(EPS))

        mu_pr_dbm = P_TX_true + gtx - ctx + grx - crx + rcs - (loss_dist + loss_soil + loss_freq + pol_loss)
        mu_rssi = a_rx + mu_pr_dbm

        # if N <= 5000:
        #     print("sigma_total min/max:", float(sigma_total.min().detach()), float(sigma_total.max().detach()))
        #     print("mu_rssi min/max:", float(mu_rssi.min().detach()), float(mu_rssi.max().detach()))

        pyro.sample("y", dist.StudentT(nu, mu_rssi, sigma_total), obs=y_rssi)



# ----------------------------- training API -----------------------------
def fit(
    df: pd.DataFrame,
    *,
    num_steps: int = 6000,
    lr: float = 1e-2,
    seed: int = 0,
    tie_rx_to_tx: bool = True,
    learn_rssi_offset: bool = True,
    force_monostatic: bool = False,
    keep_only_ant: Optional[int] = None,
    require_tx_eq_rx: bool = False,
    tx_map: Optional[Dict[Any, int]] = None,
    rx_map: Optional[Dict[Any, int]] = None,
    tag_map: Optional[Dict[Any, int]] = None,
    clear_params: bool = True,
    heteroscedastic: bool = True,
    # regression-1 posterior -> priors
    reg1_priors: Optional[Dict[str, Any]] = None,
    hard_prior: bool = True,
    hard_scale: float = 0.10,
    # alpha prior
    alpha_prior_mean: float = 0.0,
    alpha_prior_sd: float = 10.0,
    verbose: bool = True,
) -> Tuple[AutoNormal, Dict[str, Any], Tuple[Any, ...]]:
    """
    Fit regression-2 model.

    Returns:
      guide, mapping, tensors
    where tensors is:
      (y_rssi, ptx_meas, lam, R, d, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)
    """
    if clear_params:
        pyro.set_rng_seed(seed)
        pyro.clear_param_store()

    global _REG1_PRIORS, _REG1_HARD_PRIOR, _REG1_HARD_SCALE
    _REG1_PRIORS = reg1_priors
    _REG1_HARD_PRIOR = bool(hard_prior)
    _REG1_HARD_SCALE = float(hard_scale)

    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)
    y_rssi, ptx_meas, lam, R, d, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, meta = make_tensors(
        df_use, tx_map=tx_map, rx_map=rx_map, tag_map=tag_map, force_monostatic=force_monostatic
    )

    def _model():
        return model(
            y_rssi, ptx_meas, lam, R, d, sigma_emp,
            tx_idx, TXA, rx_idx, RXA, tag_idx, T,
            tie_rx_to_tx=tie_rx_to_tx,
            learn_rssi_offset=learn_rssi_offset,
            heteroscedastic=heteroscedastic,
            alpha_prior_mean=alpha_prior_mean,
            alpha_prior_sd=alpha_prior_sd,
        )
    
    from pyro.infer.autoguide.initialization import init_to_mean
    guide = AutoNormal(_model, init_loc_fn=init_to_mean)
    #guide = AutoNormal(_model)
    svi = SVI(_model, guide, ClippedAdam({"lr": lr}), Trace_ELBO())

    losses = []
    for step in range(int(num_steps)):
        loss = svi.step()
        losses.append(loss)
        if verbose and (step % 500 == 0):
            w = min(200, len(losses))
            avg = float(np.mean(losses[-w:]))
            print(f"[{step:05d}] ELBO: {loss:.2f} | Avg({w}): {avg:.2f}")

    mapping = dict(
        tx=meta["tx_map"],
        rx=meta["rx_map"],
        tag=meta["tag_map"],
        TXA=meta["TXA"],
        RXA=meta["RXA"],
        T=meta["T"],
        monostatic=meta["monostatic"],
        depth_col=meta["depth_col"],
        keep_only_ant=keep_only_ant,
        require_tx_eq_rx=require_tx_eq_rx,
        force_monostatic=force_monostatic,
        heteroscedastic=heteroscedastic,
        alpha_prior_mean=float(alpha_prior_mean),
        alpha_prior_sd=float(alpha_prior_sd),
    )
    tensors = (y_rssi, ptx_meas, lam, R, d, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T)
    return guide, mapping, tensors


# ----------------------------- predictive utils -----------------------------
def friis_two_way_dbm(
    P_tx: torch.Tensor,
    Gt: torch.Tensor,
    Ct: torch.Tensor,
    Gr: torch.Tensor,
    Cr: torch.Tensor,
    RCS_dbsm: torch.Tensor,
    R: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor,
    d: torch.Tensor,
    pol_loss: float = 3.0,
) -> torch.Tensor:
    """Deterministic mean received power in dBm for regression-2 physics."""
    loss_dist = 40.0 * beta * torch.log10(R.clamp_min(EPS))
    buried = (d > 0).float()
    d0 = _as_tensor(0.01).to(d.device)
    loss_soil = buried * 40.0 * alpha * torch.log10(1.0 + d.clamp_min(0.0) / d0)
    #loss_soil = 40.0 * alpha * torch.log10(d.clamp_min(EPS))
    loss_freq = 40.0 * torch.log10((4.0 * torch.pi / lam).clamp_min(EPS))
    return P_tx + Gt - Ct + Gr - Cr + RCS_dbsm - (loss_dist + loss_soil + loss_freq + pol_loss)


@torch.no_grad()
def posterior_predictive(
    df: pd.DataFrame,
    guide: AutoNormal,
    mapping: Dict[str, Any],
    *,
    ns: int = 500,
    tie_rx_to_tx: bool = True,
    learn_rssi_offset: bool = True,
    force_monostatic: Optional[bool] = None,
    keep_only_ant: Optional[int] = None,
    require_tx_eq_rx: Optional[bool] = None,
) -> Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
    """Posterior predictive samples for y (RSSI) and the physics mean PR (dBm)."""
    if force_monostatic is None:
        force_monostatic = mapping.get("force_monostatic", False)
    if keep_only_ant is None:
        keep_only_ant = mapping.get("keep_only_ant", None)
    if require_tx_eq_rx is None:
        require_tx_eq_rx = mapping.get("require_tx_eq_rx", False)
    heteroscedastic = mapping.get("heteroscedastic", True)

    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)
    y, ptx, lam, R, d, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(
        df_use, mapping["tx"], mapping["rx"], mapping["tag"], force_monostatic=force_monostatic
    )

    wanted = {
        "mu_GTX","sigma_GTX","mu_CL","sigma_CL","beta","mu_RCS","sigma_RCS",
        "G_TX","C_TX","C_RX","RCS_tag","nu_raw","alpha"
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
    y_samples = []

    for _ in range(int(ns)):
        tr = poutine.trace(guide).get_trace()
        s = {k: tr.nodes[k]["value"] for k in wanted if k in tr.nodes}

        G_TX = s["G_TX"]; C_TX = s["C_TX"]; C_RX = s["C_RX"]; RCS = s["RCS_tag"]
        G_RX = G_TX if tie_rx_to_tx else s["G_RX"]
        beta = s["beta"]
        alpha = s["alpha"]

        gtx = G_TX.index_select(0, tx_idx)
        grx = G_RX.index_select(0, rx_idx)
        ctx = C_TX.index_select(0, tx_idx)
        crx = C_RX.index_select(0, rx_idx)
        rcs = RCS.index_select(0, tag_idx)

        mu_pr_dbm = friis_two_way_dbm(ptx, gtx, ctx, grx, crx, rcs, R, lam, beta, alpha, d, pol_loss=3.0)
        pr_samples.append(mu_pr_dbm)

        if learn_rssi_offset and ("alpha_rx" in s):
            a_rx = s["alpha_rx"].index_select(0, rx_idx)
        else:
            a_rx = torch.zeros_like(mu_pr_dbm)

        nu = s["nu_raw"] + 2.0

        if heteroscedastic:
            sig = s["sigma_base"] * (1.0 + s["sigma_scale"] * torch.log10(R.clamp_min(0.1)))
        else:
            sig = s["sigma_obs"]
        sig = sig.clamp_min(EPS)
        if sigma_emp is not None:
            sig = torch.sqrt(sig**2 + sigma_emp**2)

        mu_rssi = a_rx + mu_pr_dbm
        y_draw = dist.StudentT(nu, mu_rssi, sig).sample()
        y_samples.append(y_draw)

    pr_stack = torch.stack(pr_samples)
    y_stack = torch.stack(y_samples)

    def ci(stack: torch.Tensor):
        ns_ = stack.shape[0]
        lo = stack.kthvalue(max(1, int(0.025 * ns_)), dim=0).values
        hi = stack.kthvalue(max(1, int(0.975 * ns_)), dim=0).values
        return stack.mean(0), lo, hi

    pr_mean, pr_lo, pr_hi = ci(pr_stack)
    y_mean, y_lo, y_hi = ci(y_stack)

    return (y_mean, y_lo, y_hi, y_stack), (pr_mean, pr_lo, pr_hi, pr_stack)


@torch.no_grad()
def prior_predictive(
    df: pd.DataFrame,
    mapping: Optional[Dict[str, Any]] = None,
    *,
    ns: int = 500,
    tie_rx_to_tx: bool = True,
    learn_rssi_offset: bool = True,
    force_monostatic: bool = False,
    keep_only_ant: Optional[int] = None,
    require_tx_eq_rx: bool = False,
    heteroscedastic: bool = True,
    alpha_prior_mean: float = 0.0,
    alpha_prior_sd: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """Draw from the prior predictive distribution."""
    df_use = _filter_df_for_antenna(df, keep_only_ant, force_monostatic, require_tx_eq_rx)

    if mapping is None:
        y, ptx, lam, R, d, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(df_use, None, None, None, force_monostatic=force_monostatic)
    else:
        y, ptx, lam, R, d, sigma_emp, tx_idx, TXA, rx_idx, RXA, tag_idx, T, _ = make_tensors(df_use, mapping["tx"], mapping["rx"], mapping["tag"], force_monostatic=force_monostatic)

    def _model():
        return model(
            y, ptx, lam, R, d, sigma_emp,
            tx_idx, TXA, rx_idx, RXA, tag_idx, T,
            tie_rx_to_tx=tie_rx_to_tx,
            learn_rssi_offset=learn_rssi_offset,
            heteroscedastic=heteroscedastic,
            alpha_prior_mean=alpha_prior_mean,
            alpha_prior_sd=alpha_prior_sd,
        )

    pred = Predictive(_model, num_samples=int(ns))()
    return pred


# ----------------------------- metrics & saving -----------------------------
def validation_metrics(y_true: torch.Tensor, y_mean: torch.Tensor, y_lo: torch.Tensor, y_hi: torch.Tensor) -> Dict[str, float]:
    y_true = y_true.detach().cpu().numpy()
    y_mean = y_mean.detach().cpu().numpy()
    y_lo = y_lo.detach().cpu().numpy()
    y_hi = y_hi.detach().cpu().numpy()
    resid = y_true - y_mean
    mae = float(np.mean(np.abs(resid)))
    rmse = float(np.sqrt(np.mean(resid**2)))
    picp95 = float(np.mean((y_true >= y_lo) & (y_true <= y_hi)))
    return {"MAE": mae, "RMSE": rmse, "PICP_95": picp95}


def posterior_summary(guide: AutoNormal, model_fn, model_args: tuple, num_samples: int = 2000, site_names: Optional[Iterable[str]] = None, device: str = "cpu") -> Dict[str, Dict[str, torch.Tensor]]:
    predictive = Predictive(model_fn, guide=guide, num_samples=int(num_samples), return_sites=site_names)
    samples = predictive(*model_args)
    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in samples.items():
        if site_names is not None and k not in site_names:
            continue
        v = v.detach().to(device)
        out[k] = {"mean": v.mean(dim=0), "sd": v.std(dim=0).clamp_min(1e-6)}
    return out


def save_posterior_for_next_stage(path: str | Path, guide: AutoNormal, mapping: Dict[str, Any], model_args: tuple, num_samples: int = 3000, site_names: Optional[Iterable[str]] = None) -> str:
    """
    Save regression-2 posterior summary + mappings so regression-3 can reuse as priors.
    """
    if site_names is None:
        site_names = [
            "mu_GTX","sigma_GTX","mu_GRX","sigma_GRX","mu_CL","sigma_CL",
            "beta","alpha","mu_RCS","sigma_RCS",
            "nu_raw","sigma_base","sigma_scale","sigma_obs",
            "G_TX","G_RX","C_TX","C_RX","RCS_tag","alpha_rx",
        ]
    summ = posterior_summary(guide, model, model_args, num_samples=num_samples, site_names=site_names, device="cpu")
    payload = {"posterior": summ, "mapping": mapping, "site_names": list(site_names), "num_samples": int(num_samples)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)