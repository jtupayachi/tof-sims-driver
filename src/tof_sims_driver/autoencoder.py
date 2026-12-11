"""GPU-only PyTorch nonlinear autoencoder + KernelSHAP attributions for TOF-SIMS spectra.

Shares the exact preprocessing pipeline of :mod:`tof_sims_driver.pca`
(total-ion normalisation -> square-root transform -> drop constant features ->
mean centring). Setting ``activation="linear"`` recovers the PCA subspace as a
built-in ablation baseline.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn

from .pca import FRAC_MIN, N_LABELS, RATIO_MIN, _num, prepare_matrix, run_pca
from .store import MASS_MAX


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA GPU is required for SpectrumAutoencoder (GPU-only mode)")
    return torch.device("cuda")


class SpectrumAutoencoder(nn.Module):
    """GPU-only PyTorch symmetric autoencoder ``p -> hidden -> k -> hidden -> p``."""

    def __init__(self, input_dim: int, latent_dim: int = 2, hidden_dim: int = 32,
                 activation: str = "tanh", weight_decay: float = 1e-4, seed: int = 0):
        super().__init__()
        if activation not in ("tanh", "linear"):
            raise ValueError(f"unsupported activation {activation!r}; expected 'tanh' or 'linear'")
        self.device = _require_cuda()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.activation = activation
        self.weight_decay = float(weight_decay)

        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

        act_layer: nn.Module = nn.Tanh() if activation == "tanh" else nn.Identity()
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            act_layer,
            nn.Linear(self.hidden_dim, self.latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.Tanh() if activation == "tanh" else nn.Identity(),
            nn.Linear(self.hidden_dim, self.input_dim),
        )
        self.to(self.device)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

    @torch.no_grad()
    def encode(self, X: np.ndarray) -> np.ndarray:
        self.eval()
        xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        return self.encoder(xt).detach().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def decode(self, Z: np.ndarray) -> np.ndarray:
        self.eval()
        zt = torch.as_tensor(Z, dtype=torch.float32, device=self.device)
        return self.decoder(zt).detach().cpu().numpy().astype(np.float64)

    def fit(self, X: np.ndarray, epochs: int = 300, lr: float = 1e-2) -> list[float]:
        """Train on GPU with Adam on full-batch MSE + L2 weight decay. Returns loss history."""
        self.train()
        xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=float(lr), weight_decay=self.weight_decay)
        criterion = nn.MSELoss()
        losses: list[float] = []

        for _ in range(int(epochs)):
            optimizer.zero_grad(set_to_none=True)
            x_hat, _ = self.forward(xt)
            loss = criterion(x_hat, xt)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        return losses


def _shapley_kernel_weight(M: int, s: int) -> float:
    """Shapley kernel weight for a coalition of size ``s`` out of ``M`` players."""
    if s <= 0 or s >= M:
        return 0.0
    log_comb = math.lgamma(M + 1) - math.lgamma(s + 1) - math.lgamma(M - s + 1)
    denom = math.exp(log_comb) * s * (M - s)
    return (M - 1.0) / denom if denom > 0 else 0.0


def compute_kernel_shap(
    predict_fn,
    X: np.ndarray,
    background: np.ndarray | None = None,
    n_samples: int = 128,
    max_features: int = 40,
    seed: int = 0,
) -> np.ndarray:
    """Compute KernelSHAP attributions for ``predict_fn(X) -> (n, k)``.

    Returns an array of shape ``(n, k, p)``. When ``p > max_features``,
    KernelSHAP evaluates coalitions over the ``max_features`` highest-variance
    bins while holding the remaining bins at the background mean.
    """
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    bg = X.mean(axis=0) if background is None else np.asarray(background, dtype=np.float64)
    out0 = np.asarray(predict_fn(bg[None, :]), dtype=np.float64)[0]
    k = out0.shape[0]
    shap_vals = np.zeros((n, k, p), dtype=np.float64)

    if p == 0:
        return shap_vals

    if p > max_features:
        active = np.argsort(-X.var(axis=0))[:max_features]
    else:
        active = np.arange(p)
    M = len(active)
    if M == 1:
        fx = np.asarray(predict_fn(X), dtype=np.float64)
        shap_vals[:, :, active[0]] = fx - out0[None, :]
        return shap_vals

    rng = np.random.default_rng(seed)
    masks = []
    weights = []
    size_probs = np.array([_shapley_kernel_weight(M, s) for s in range(1, M)], dtype=np.float64)
    size_probs /= size_probs.sum()
    n_pairs = max(M + 2, int(n_samples) // 2)
    for _ in range(n_pairs):
        s = int(rng.choice(np.arange(1, M), p=size_probs))
        chosen = rng.choice(M, size=s, replace=False)
        mask = np.zeros(M, dtype=np.float64)
        mask[chosen] = 1.0
        w = _shapley_kernel_weight(M, s)
        masks.append(mask)
        weights.append(w)
        masks.append(1.0 - mask)
        weights.append(_shapley_kernel_weight(M, M - s))

    Z_mask = np.vstack(masks)
    w_vec = np.asarray(weights, dtype=np.float64)
    ZW = Z_mask.T * w_vec[None, :]
    A = ZW @ Z_mask + 1e-6 * np.eye(M)
    A_inv_ZW = np.linalg.solve(A, ZW)

    for i in range(n):
        X_coal = np.repeat(bg[None, :], len(Z_mask), axis=0)
        X_coal[:, active] = np.where(Z_mask > 0.5, X[i, active][None, :], bg[active][None, :])
        Y = np.asarray(predict_fn(X_coal), dtype=np.float64) - out0[None, :]
        phi_active = A_inv_ZW @ Y  # shape (M, k)
        shap_vals[i, :, active] = phi_active

    return shap_vals


def autoencoder_steps(st: dict | None = None) -> list[dict]:
    """Ordered preprocessing, GPU autoencoder training, and SHAP steps."""
    st = st or {}
    g = st.get
    return [
        dict(title="Preprocess spectra (shared with PCA)",
             formula="TIC normalisation &rarr; &radic; &rarr; drop constant bins &rarr; mean centre",
             detail=(f"n = {g('n')} samples &times; p&prime; = {g('p_kept')} features" if st else "")),
        dict(title="Train PyTorch GPU autoencoder",
             formula="z = Enc(x) &isin; &#8477;<sup>k</sup>,&nbsp; x&#770; = Dec(z),&nbsp; "
                     "L = ||x&#770; &minus; x||<sub>2</sub><sup>2</sup> + &alpha;||W||<sub>2</sub><sup>2</sup>",
             detail=(f"backend = {g('backend')}, activation = {g('activation')}, k = {g('K')}, "
                     f"hidden = {g('hidden_dim')}, epochs = {g('epochs')}, "
                     f"MSE = {g('ae_mse'):.3e} (PCA MSE = {g('pca_mse'):.3e})"
                     if st else "")),
        dict(title="KernelSHAP feature attributions",
             formula="&phi;<sub>jc</sub>(x) = Shapley attribution of m/z bin j to latent axis z<sub>c</sub>",
             detail=(f"{g('n_shap_samples')} coalitions per sample" if st else "")),
    ]


def compute_autoencoder_shap(
    store,
    names,
    labels,
    ncomp: int = 2,
    normalize: str = "tic",
    sqrt: bool = True,
    mode: str = "all",
    bin_width: float = 1.0,
    mass_max: float = MASS_MAX,
    peaks=None,
    ratio_min: float = RATIO_MIN,
    frac_min: float = FRAC_MIN,
    n_labels: int = N_LABELS,
    filter_peaks: bool = False,
    hidden_dim: int = 32,
    activation: str = "tanh",
    epochs: int = 300,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    seed: int = 0,
    n_shap_samples: int = 128,
    shap_features: int = 64,
    figures: bool = False,
) -> dict:
    """Fit a GPU-only PyTorch autoencoder on preprocessed TOF-SIMS spectra and explain via KernelSHAP.

    The result has the same keys as :func:`tof_sims_driver.pca.compute_pca` (so the browser, the session files and the
    zip export treat it like a PCA run), with the latent axes z1..zk in place of the PCs:

    * ``scores``    centred latent coordinates, axes ordered by variance;
    * ``explained`` share of the total variance the autoencoder reconstructs (R²), split over the axes by their variance;
    * ``comps``     signed SHAP weights: mean |SHAP| of each m/z bin on each axis, signed by its correlation with the axis,
                    scaled to unit length per axis (like PCA loadings).
    """
    _require_cuda()
    backend_name = f"PyTorch CUDA ({torch.cuda.get_device_name(0)})"

    prep = prepare_matrix(
        store, names, normalize=normalize, sqrt=sqrt, mode=mode,
        bin_width=bin_width, mass_max=mass_max, peaks=peaks,
        ratio_min=ratio_min, frac_min=frac_min, filter_peaks=filter_peaks,
    )
    Xk = prep["Xk"]
    n, p_kept = Xk.shape
    k = max(1, min(int(ncomp), n - 1, p_kept))
    hdim = max(k, min(int(hidden_dim), max(k, p_kept)))

    ae = SpectrumAutoencoder(
        input_dim=p_kept, latent_dim=k, hidden_dim=hdim,
        activation=activation, weight_decay=weight_decay, seed=seed,
    )
    # Train on unit-RMS spectra: preprocessed ToF-SIMS spectra are tiny (RMS ~ 1e-2), so the reconstruction loss
    # (~1e-4) would be swamped by the weight-decay penalty and the network would collapse to the mean spectrum.
    # One global factor changes no direction, so the linear model still spans the PCA subspace.
    xscale = float(np.sqrt(np.mean(Xk ** 2))) or 1.0
    Xs = Xk / xscale
    losses = ae.fit(Xs, epochs=epochs, lr=lr)
    scores = ae.encode(Xs)
    x_hat = ae.decode(scores) * xscale
    ae_mse = float(np.mean((x_hat - Xk) ** 2))

    pca_scores, evr, pca_comps, pca_backend = run_pca(Xk, k)
    pca_recon = np.asarray(pca_scores, dtype=np.float64) @ np.asarray(pca_comps, dtype=np.float64)
    pca_mse = float(np.mean((pca_recon - Xk) ** 2))

    # Rotate the latent space onto its own principal directions: a lossless rotation (the decoder can absorb it) that
    # makes the axes uncorrelated and ordered by variance, so z1, z2, ... are distinct directions like PC1, PC2, ...
    Zraw = np.asarray(scores, dtype=np.float64)
    zmu = Zraw.mean(axis=0)
    _, Sz, Vzt = np.linalg.svd(Zraw - zmu, full_matrices=False)
    R = Vzt.T                                          # k x k rotation

    def encode_rot(X):
        return (ae.encode(np.asarray(X, dtype=np.float64) / xscale) - zmu) @ R

    shap_vals = compute_kernel_shap(
        encode_rot, Xk, background=Xk.mean(axis=0),
        n_samples=n_shap_samples, max_features=max(1, int(shap_features)), seed=seed,
    )

    Z = (Zraw - zmu) @ R
    zvar = np.zeros(k)
    zvar[:len(Sz)] = Sz ** 2 / max(1, n - 1)
    shap_mean_abs = np.mean(np.abs(shap_vals), axis=0)
    sst = float((Xk ** 2).sum()) or 1.0
    r2 = max(0.0, 1.0 - float(((x_hat - Xk) ** 2).sum()) / sst)
    explained = r2 * zvar / (zvar.sum() or 1.0)
    sign = np.sign(Xk.T @ Z).T                        # k x p: + if the bin rises with the axis
    sign[sign == 0] = 1.0
    comps = shap_mean_abs * sign
    norm = np.linalg.norm(comps, axis=1, keepdims=True)
    comps = np.where(norm > 0, comps / np.where(norm > 0, norm, 1.0), comps)

    masses = prep["masses"]
    feat_names = prep["feat_names"]
    ratio = prep["ratio"]
    frac = prep["frac"]
    shap_ions = []
    for c in range(k):
        idx = np.argsort(-shap_mean_abs[c])[:10]
        shap_ions.append([
            {
                "mz": float(masses[i]),
                "shap": float(shap_mean_abs[c, i]),
                "name": feat_names[i],
                "ratio": _num(ratio[i]),
                "frac": float(frac[i]),
            }
            for i in idx
        ])

    loadings = []
    for c in range(k):
        idx = np.argsort(-np.abs(comps[c]))[:10]
        loadings.append([{"mz": float(masses[i]), "w": float(comps[c][i]), "name": feat_names[i],
                          "ratio": _num(ratio[i]), "frac": float(frac[i])} for i in idx])

    stats = dict(
        n=n, p_kept=p_kept, K=k, hidden_dim=hdim, activation=activation,
        epochs=int(epochs), ae_mse=ae_mse, pca_mse=pca_mse,
        n_shap_samples=int(n_shap_samples), backend=backend_name,
    )
    s = prep["s"]
    res = dict(
        method="ae",
        axis="z",
        backend=backend_name,
        names=list(names),
        labels=list(labels),
        mode=prep["mode"],
        bin=bin_width,
        normalize=str(normalize),
        sqrt=bool(sqrt),
        activation=activation,
        epochs=int(epochs),
        n_shap_samples=int(n_shap_samples),
        n_components=int(k),
        hidden_dim=int(hdim),
        n_features=int(p_kept),
        scores=Z.tolist(),
        explained=[float(e) for e in explained],
        comps=comps.tolist(),
        loadings=loadings,
        ae_mse=ae_mse,
        pca_mse=pca_mse,
        r2=r2,
        pca_backend=pca_backend,
        explained_pca=np.asarray(evr, float)[:k].tolist(),
        loss_history=losses,
        shap_mean_abs=shap_mean_abs.tolist(),
        shap_ions=shap_ions,
        peak_mz=[float(m) for m in masses],
        peak_names=list(feat_names),
        peak_lo=[float(v) for v in prep["lo_arr"]],
        peak_hi=[float(v) for v in prep["hi_arr"]],
        peak_counts=[float(v) for v in prep["inten"]],
        counts=np.rint(prep["raw"]).astype(np.int64).tolist(),
        total_ions=[int(store.total_ions(nm)) for nm in names],
        norm_totals=[float(v) for v in s[:, 0]] if prep["filtered"] else None,
        peak_ratio=[_num(r) for r in ratio],
        peak_frac=[float(f) for f in frac],
        mean_centered=True,
        center_check=prep["center_check"],
        ratio_min=float(ratio_min),
        frac_min=float(frac_min),
        filter_peaks=prep["filtered"],
        n_filtered=int(prep["n_filtered"]),
        n_pass=int(prep["n_pass"]),
        n_bins=int(prep["p"]),
        n_labels=int(n_labels),
        steps=autoencoder_steps(stats),
        selection_steps=[],
    )
    if figures:
        from .figures import make_figures
        res["figures"] = make_figures(res)
    return res
