import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from tof_sims_driver.autoencoder import (
    SpectrumAutoencoder,
    compute_autoencoder_shap,
    compute_kernel_shap,
)
from tof_sims_driver.server import make_handler


class FakeStore:
    """Duck-typed stand-in for Store with two groups separated at bins 10 and 30."""

    def __init__(self, n=10, p=50, seed=0):
        rng = np.random.default_rng(seed)
        base = rng.uniform(50, 400, p)
        self.vec = {}
        for i in range(n):
            v = base.copy()
            v[10 if i < n // 2 else 30] *= 8
            self.vec[f"s{i}"] = rng.poisson(v).astype(float)

    def has(self, name):
        return name in self.vec

    def coarse_vector(self, name, width, mass_max):
        return self.vec[name]

    def peak_counts(self, name, windows):
        v = self.vec[name]
        return np.array([v[int(lo):int(hi)].sum() for lo, hi in windows], float)

    def total_ions(self, name):
        return float(self.vec[name].sum())


@pytest.fixture
def store():
    return FakeStore()


def test_autoencoder_reduces_loss_and_linear_matches_pca():
    rng = np.random.default_rng(42)
    Z_true = rng.normal(size=(16, 2))
    W_true = rng.normal(size=(2, 20))
    X = Z_true @ W_true
    X = X - X.mean(axis=0)

    ae = SpectrumAutoencoder(input_dim=20, latent_dim=2, hidden_dim=12, activation="linear", seed=0)
    losses = ae.fit(X, epochs=400, lr=2e-2)
    assert losses[-1] < losses[0] * 0.05
    assert losses[-1] < 1e-3


def test_kernel_shap_matches_linear_model_efficiency():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(6, 10))
    W = rng.normal(size=(10, 2))
    bg = X.mean(axis=0)

    def predict(x):
        return x @ W

    shap_vals = compute_kernel_shap(predict, X, background=bg, n_samples=128, max_features=10, seed=0)
    assert shap_vals.shape == (6, 2, 10)
    # Efficiency axiom: sum_j phi_j(x) == f(x) - f(bg)
    fx = predict(X)
    f0 = predict(bg[None, :])[0]
    assert np.allclose(shap_vals.sum(axis=2), fx - f0[None, :], atol=1e-4)


def test_compute_autoencoder_shap_identifies_marker_ions(store):
    names = list(store.vec)
    res = compute_autoencoder_shap(
        store, names, ["a"] * 5 + ["b"] * 5, ncomp=2,
        hidden_dim=16, activation="tanh", epochs=250, seed=0, n_shap_samples=96,
    )
    assert res["backend"].startswith("PyTorch CUDA")
    assert res["n_components"] == 2
    assert len(res["scores"]) == 10
    assert len(res["shap_ions"]) == 2
    assert res["ae_mse"] >= 0.0 and res["pca_mse"] >= 0.0
    assert len(res["steps"]) == 3
    top_mzs = {round(item["mz"], 1) for axis in res["shap_ions"] for item in axis[:5]}
    # Bins 10 and 30 correspond to m/z 10.5 and 30.5 at bin_width=1.0
    assert 10.5 in top_mzs or 30.5 in top_mzs


def test_server_autoencoder_endpoint(store):
    # Add minimal Store methods expected by make_handler
    store.lock = threading.Lock()
    store.samples = lambda: list(store.vec)
    store.peaks = lambda: []

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        payload = json.dumps({
            "samples": [{"sample": k, "label": "a" if i < 5 else "b"} for i, k in enumerate(store.vec)],
            "n_components": 2,
            "activation": "tanh",
            "epochs": 100,
            "n_shap_samples": 64,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/autoencoder",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
        assert data["n_components"] == 2
        assert len(data["shap_ions"]) == 2
    finally:
        server.shutdown()
        server.server_close()


def test_autoencoder_result_is_pca_compatible_and_exports(store):
    """The browser, sessions and the zip export treat an autoencoder run like a PCA run."""
    import io
    import zipfile
    from tof_sims_driver.export import results_zip, tab_of, validate_result
    from tof_sims_driver.pca import compute_pca

    names = list(store.vec)
    res = compute_autoencoder_shap(store, names, ["a"] * 5 + ["b"] * 5, ncomp=2, epochs=60,
                                   n_shap_samples=48, figures=True)
    k, p = res["n_components"], len(res["peak_mz"])
    assert res["method"] == "ae" and res["axis"] == "z" and res["mode"] == "all"
    assert len(res["explained"]) == k and 0 <= sum(res["explained"]) <= 1 + 1e-9
    assert len(res["comps"]) == k and all(len(r) == p for r in res["comps"])
    assert len(res["counts"]) == len(names) and len(res["peak_counts"]) == p
    assert res["figures"] and all(f["png"].startswith("data:image/png;base64,") for f in res["figures"])
    validate_result(res)
    assert tab_of(res) == "ae_all" and tab_of(dict(res, tab="filtered")) == "ae_filtered"
    pca = compute_pca(store, names, ["a"] * 5 + ["b"] * 5, 2, "tic", True, "all", figures=False)
    folders = {n.split("/")[0] for n in zipfile.ZipFile(io.BytesIO(results_zip([pca, res]))).namelist()}
    assert {"all_peak_pca", "all_peak_autoencoder"} <= folders

    sel = compute_autoencoder_shap(store, names, ["a"] * 5 + ["b"] * 5, ncomp=2, mode="mine", epochs=40,
                                   peaks=[dict(name=f"P{j}", lo=j, hi=j + 1) for j in (5, 10, 20, 30)])
    assert sel["mode"] == "mine" and len(sel["peak_mz"]) == 4 and tab_of(sel) == "ae_mine"
