"""Unit tests for the core algorithms (run: python -m pytest -q tests)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.hai import attack_events, federated_moments, ClientData  # noqa: E402
from src.data.providers import TensorData, WindowData  # noqa: E402
from src.data.windows import WindowSet  # noqa: E402
from src.eval.localization import localisation_eval, process_scores  # noqa: E402
from src.eval.metrics import detection_metrics, point_adjust  # noqa: E402
from src.eval.scoring import Calibrator, causal_moving_average  # noqa: E402
from src.fl.aggregation import fedavg, krum, median, trimmed_mean  # noqa: E402
from src.fl.attacks import apply_attack  # noqa: E402
from src.fl.compression import Compressor  # noqa: E402
from src.fl.trainer import ClientSpec, FederatedTrainer, FLConfig  # noqa: E402
from src.models.ts_models import STGNN, TopKGraphAttention, build_model  # noqa: E402

DEV = torch.device("cpu")


# ---------------------------------------------------------------- data
def test_window_blocks_match_series():
    s = torch.arange(50 * 3, dtype=torch.float32).view(50, 3)
    ws = WindowSet(s, window=4, stride=1)
    assert len(ws) == 46
    blk = next(ws.iterate(100))
    assert blk.shape == (46, 5, 3)
    for i in (0, 17, 45):
        assert torch.equal(blk[i], s[i:i + 5])
    assert ws.target_index[0] == 4 and ws.target_index[-1] == 49


def test_windowdata_never_crosses_segments():
    a = torch.zeros(20, 2)
    b = torch.ones(20, 2)
    wd = WindowData([WindowSet(a, 5), WindowSet(b, 5)])
    for blk in wd.batches(7, shuffle=True, generator=torch.Generator().manual_seed(0)):
        per = blk.reshape(len(blk), -1)
        assert torch.all((per.min(1).values == per.max(1).values)), "window mixes two segments"


def test_federated_moments_equal_pooled():
    rng = np.random.default_rng(0)
    xs = [rng.normal(i, 1 + i, size=(100 + 10 * i, 4)).astype(np.float32) for i in range(3)]
    cl = [ClientData(i, str(i), x, x[:1]) for i, x in enumerate(xs)]
    m, s = federated_moments(cl)
    pooled = np.concatenate(xs).astype(np.float64)
    assert np.allclose(m, pooled.mean(0)) and np.allclose(s, pooled.std(0))


def test_attack_events():
    assert attack_events(np.array([0, 1, 1, 0, 0, 1, 0, 1])) == [(1, 3), (5, 6), (7, 8)]


# ---------------------------------------------------------------- aggregation
def test_fedavg_weighted():
    U = torch.tensor([[1.0, 0.0], [3.0, 4.0]])
    assert torch.allclose(fedavg(U, [1, 3]), torch.tensor([2.5, 3.0]))


def test_median_and_trimmed():
    U = torch.tensor([[1.0], [2.0], [100.0], [3.0]])
    assert median(U).item() == 2.5
    assert trimmed_mean(U, 0.25).item() == 2.5
    assert median(U[:3]).item() == 2.0


def test_krum_rejects_outlier():
    torch.manual_seed(0)
    U = torch.randn(6, 10) * 0.1
    U[2] += 50
    agg, sel = krum(U, f=1, m=1)
    assert 2 not in sel
    _, sel_m = krum(U, f=1, m=5)
    assert 2 not in sel_m


# ---------------------------------------------------------------- compression / attacks
def test_topk_error_feedback_conserves_mass():
    c = Compressor("topk", ratio=0.1, error_feedback=True)
    u = torch.randn(1000)
    sent, nbytes = c(0, u)
    assert (sent != 0).sum() == 100 and nbytes == 800
    assert torch.allclose(sent + c.residual[0], u)
    u2 = torch.randn(1000)
    sent2, _ = c(0, u2)
    assert torch.allclose(sent2 + c.residual[0], u2 + (u - sent))


def test_int8_unbiased_and_bytes():
    c = Compressor("int8", error_feedback=False, seed=1)
    u = torch.randn(4096)
    outs = torch.stack([c(0, u)[0] for _ in range(200)])
    assert (outs.mean(0) - u).abs().mean() < 0.01
    assert c(0, u)[1] == 4096 + 4 * 4


def test_alie_inside_benign_spread():
    torch.manual_seed(0)
    U = torch.randn(6, 20)
    A = apply_attack(U, [5], "alie", z=1.0)
    b = U[:5]
    assert torch.allclose(A[5], b.mean(0) - b.std(0))
    assert torch.equal(A[:5], U[:5])
    S = apply_attack(U, [0], "signflip", scale=3.0)
    assert torch.allclose(S[0], -3 * U[0])


# ---------------------------------------------------------------- models
@pytest.mark.parametrize("name", ["mlp", "gru", "grufact", "usad", "gdn", "stgnn", "hybrid"])
def test_models_shapes_and_backward(name):
    torch.manual_seed(0)
    m = build_model(name, 7, 12)
    blk = torch.randn(5, 13, 7)
    e = m.node_errors(blk)
    assert e.shape == (5, 7) and (e >= 0).all()
    opts = m.configure_optimizers(1e-3, 0.0)
    from contextlib import nullcontext
    l0 = m.training_step(blk, opts, 1, nullcontext)
    assert math.isfinite(l0)


def test_stgnn_residual_is_persistence_when_head_zero():
    m = STGNN(5, 10, residual=True)
    with torch.no_grad():
        m.out[-1].weight.zero_()
        m.out[-1].bias.zero_()
    h = torch.randn(3, 10, 5)
    assert torch.allclose(m(h), h[:, -1])


def test_topk_neighbours_exclude_self_duplicates():
    emb = torch.randn(9, 4)
    nb = TopKGraphAttention.neighbours(emb, 3)
    assert nb.shape == (9, 4)
    assert torch.equal(nb[:, 0], torch.arange(9))
    for i in range(9):
        assert i not in nb[i, 1:].tolist() and len(set(nb[i].tolist())) == 4


# ---------------------------------------------------------------- federated trainer
def _toy_clients(n=3, T=200, N=4, W=8):
    g = torch.Generator().manual_seed(0)
    specs = []
    for k in range(n):
        t = torch.linspace(0, 20, T).unsqueeze(1)
        s = torch.sin(t + k + torch.arange(N)) + 0.05 * torch.randn(T, N, generator=g)
        specs.append(ClientSpec(f"c{k}", WindowData([WindowSet(s[:150], W)]), WindowData([WindowSet(s[150:], W)])))
    return specs


def test_local_training_does_not_mutate_global():
    specs = _toy_clients()
    tr = FederatedTrainer(lambda: STGNN(4, 8, dim=8, topk=2), specs,
                          FLConfig(rounds=1, batch_size=32, train_frac=1.0), DEV)
    g0 = tr.global_vec.clone()
    u, _, _ = tr._local_train(0, 0)
    assert torch.equal(tr.global_vec, g0), "local training aliased the global model"
    assert u.abs().sum() > 0


def test_fedavg_round_equals_weighted_mean_of_local_models():
    specs = _toy_clients()
    cfg = FLConfig(rounds=1, batch_size=32, train_frac=1.0)
    tr = FederatedTrainer(lambda: STGNN(4, 8, dim=8, topk=2), specs, cfg, DEV, seed=1)
    g0 = tr.global_vec.clone()
    tr.run(verbose=False)
    # recompute with identical seeds
    tr2 = FederatedTrainer(lambda: STGNN(4, 8, dim=8, topk=2), specs, cfg, DEV, seed=1)
    ups = [tr2._local_train(k, 0)[0] for k in range(3)]
    expect = g0 + fedavg(torch.stack(ups), tr2.n_train)
    assert torch.allclose(tr.global_vec, expect, atol=1e-5)


def test_personalised_embeddings_stay_private_and_diverge():
    specs = _toy_clients()
    cfg = FLConfig(rounds=2, batch_size=32, train_frac=1.0, personalized=True)
    tr = FederatedTrainer(lambda: STGNN(4, 8, dim=8, topk=2), specs, cfg, DEV)
    assert tr.private_names == ["node_emb"]
    assert tr.global_vec.numel() == sum(p.numel() for p in tr.shared_params)
    tr.run(verbose=False)
    e0 = tr.client_model(0).node_emb.detach().clone()
    e1 = tr.client_model(1).node_emb.detach().clone()
    assert not torch.allclose(e0, e1)


def test_aggregator_changes_outcome_under_attack():
    specs = _toy_clients(n=5)
    base = dict(rounds=1, batch_size=32, train_frac=1.0, attack="signflip", malicious=(0,),
                attack_kwargs={"scale": 20.0})
    a = FederatedTrainer(lambda: STGNN(4, 8, dim=8, topk=2), specs, FLConfig(**base), DEV, seed=0)
    b = FederatedTrainer(lambda: STGNN(4, 8, dim=8, topk=2), specs, FLConfig(**base, aggregator="median"), DEV, seed=0)
    a.run(verbose=False)
    b.run(verbose=False)
    assert not torch.allclose(a.global_vec, b.global_vec)


# ---------------------------------------------------------------- evaluation
def test_causal_moving_average():
    x = np.array([1, 2, 3, 4, 5], dtype=np.float32)
    assert np.allclose(causal_moving_average(x, 3), [1, 1.5, 2, 3, 4])


def test_calibrator_threshold_is_max_val_score():
    rng = np.random.default_rng(0)
    val = [rng.random((100, 3)).astype(np.float32)]
    cal = Calibrator(smooth=1).fit(val)
    assert cal.threshold == pytest.approx(cal.score(val[0]).max())


def test_detection_metrics_toy():
    y = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0])
    s = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 0], dtype=float)
    m = detection_metrics(s, y, 0.5)
    assert m["n_events"] == 2 and m["event_recall"] == 0.5
    assert m["mean_delay_s"] == 1.0
    assert m["confusion"] == {"tn": 4, "fp": 1, "fn": 3, "tp": 2}
    assert np.array_equal(point_adjust((s > 0.5).astype(int), y), [0, 0, 1, 1, 1, 0, 1, 0, 0, 0])


def test_localisation_hits():
    class Seg:
        name = "t"
        x = np.zeros((10, 3))
        attack = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        proc = np.zeros((10, 3), dtype=np.int8)
    Seg.proc[2:4, 1] = 1                       # P2 attacked
    ne = np.zeros((10, 3))
    ne[2:4, 1] = 5.0                           # sensor 1 belongs to P2
    res = localisation_eval([ne], [np.arange(10)], [Seg], np.array([0, 1, 3]))
    assert res["ac@1"] == 1.0 and res["n_events"] == 1
    assert list(np.argsort(-process_scores(ne[2:4], np.array([0, 1, 3]))))[0] == 1


def test_grufact_private_parts_are_exactly_sensor_indexed():
    specs = _toy_clients()
    from src.models.ts_models import GRUFactorised
    cfg = FLConfig(rounds=1, batch_size=32, train_frac=1.0, personalized=True,
                   private_prefixes=("node_in", "node_out"), record_uploads=True)
    tr = FederatedTrainer(lambda: GRUFactorised(4, 8, hidden=8, layers=1), specs, cfg, DEV)
    assert set(tr.private_names) == {"node_in.weight", "node_in.bias", "node_out.weight", "node_out.bias"}
    tr.run(verbose=False)
    # what the server sees has no sensor-indexed tensor
    assert not any(n.startswith("node_") for n in tr.shared_slices())
    assert len(tr.server_view) == 3 and tr.server_view[0].numel() == tr.global_vec.numel()


def test_hybrid_private_parts_and_residual():
    from src.models.ts_models import HybridSTGNN
    specs = _toy_clients()
    cfg = FLConfig(rounds=1, batch_size=32, train_frac=1.0, personalized=True, private_prefixes=("node_",))
    tr = FederatedTrainer(lambda: HybridSTGNN(4, 8, dim=8, topk=2, hidden=8, gru_layers=1), specs, cfg, DEV)
    assert set(tr.private_names) == {"node_emb", "node_in.weight", "node_in.bias"}
    tr.run(verbose=False)
    m = HybridSTGNN(5, 10, dim=8, topk=2, hidden=8, gru_layers=1)
    with torch.no_grad():
        m.out[-1].weight.zero_()
        m.out[-1].bias.zero_()
    h = torch.randn(3, 10, 5)
    assert torch.allclose(m(h), h[:, -1])
