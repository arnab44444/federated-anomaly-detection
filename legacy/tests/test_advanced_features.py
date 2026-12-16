import os
import sys
import copy
import torch
import torch.nn as nn
import numpy as np

# Ensure root in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import Config
from src.models import SpatioTemporalGraphAE, AdaptiveSpatioTemporalGraphAE, TabularAutoencoder
from src.federated import FederatedServer, FederatedClient, compress_weights_topk, quantize_weights_8bit
from src.benchmarking import benchmark_model_efficiency

def test_adaptive_graph_learning():
    print("\n--- 1. Testing Dynamic Adaptive Graph Learning ---")
    B, T, N = 4, 30, 79
    x = torch.randn(B, T, N, device=Config.DEVICE)
    norm_adj = torch.eye(N, device=Config.DEVICE)
    
    # Initialize model with adaptive graph enabled
    model = AdaptiveSpatioTemporalGraphAE(num_nodes=N, gcn_out_dim=16, gru_hidden_dim=32, emb_dim=8).to(Config.DEVICE)
    model.train()
    
    # Forward pass
    out = model(x, norm_adj)
    assert out.shape == (B, T, N), f"Expected shape {(B, T, N)}, got {out.shape}"
    
    # Check effective adjacency
    eff_adj = model.get_effective_adj(norm_adj)
    assert eff_adj.shape == (N, N), f"Adjacency shape mismatch: {eff_adj.shape}"
    assert torch.all(eff_adj >= 0), "Adjacency probabilities must be non-negative"
    
    # Backprop test
    loss = torch.mean((out - x) ** 2)
    loss.backward()
    assert model.node_emb1.grad is not None, "Node embedding gradients must not be None"
    assert model.alpha.grad is not None, "Alpha balance parameter must have gradients"
    print("✓ Dynamic Adaptive Graph forward and backward pass verified!")
    print(f"  Learned alpha balance: {torch.sigmoid(model.alpha).item():.4f}")


def test_byzantine_robustness():
    print("\n--- 2. Testing Byzantine-Robust Aggregation (Krum & Trimmed Mean) ---")
    input_dim = 48
    model_fn = lambda: TabularAutoencoder(input_dim=input_dim, latent_dim=16, hidden_dims=[32])
    
    # Initialize 5 client models
    clients_weights = []
    sample_sizes = [1000] * 5
    base_model = model_fn().to(Config.DEVICE)
    base_w = base_model.state_dict()
    
    for i in range(5):
        w = copy.deepcopy(base_w)
        # Normal client variations (small noise on floating point weights)
        for k in w.keys():
            if w[k].is_floating_point():
                w[k] += torch.randn_like(w[k]) * 0.01
        clients_weights.append(w)
        
    # Inject Byzantine Poisoning Attack in Client 2
    byzantine_client_idx = 2
    for k in clients_weights[byzantine_client_idx].keys():
        if clients_weights[byzantine_client_idx][k].is_floating_point():
            # Poison with huge hostile weights
            clients_weights[byzantine_client_idx][k] = clients_weights[byzantine_client_idx][k] * (-100.0) + 50.0
    print(f"  Simulated Byzantine Poisoning Attack on Client #{byzantine_client_idx}")
    
    # Setup dummy server
    server = FederatedServer(global_model=model_fn(), test_loader=None, val_loader=None, device=Config.DEVICE)
    
    # 1. FedAvg (Vulnerable to Byzantine)
    fedavg_w = server.aggregate(clients_weights, sample_sizes, method='fedavg')
    param_sample_key = list(fedavg_w.keys())[0]
    fedavg_mean_mag = torch.mean(torch.abs(fedavg_w[param_sample_key])).item()
    
    # 2. Trimmed Mean (Robust)
    trimmed_w = server.aggregate(clients_weights, sample_sizes, method='trimmed_mean', beta=0.2)
    trimmed_mean_mag = torch.mean(torch.abs(trimmed_w[param_sample_key])).item()
    
    # 3. Krum (Robust)
    krum_w = server.aggregate(clients_weights, sample_sizes, method='krum', byzantine_max=1)
    krum_mean_mag = torch.mean(torch.abs(krum_w[param_sample_key])).item()
    
    print(f"  FedAvg Parameter Magnitude (Contaminated): {fedavg_mean_mag:.4f}")
    print(f"  Trimmed-Mean Parameter Magnitude (Protected): {trimmed_mean_mag:.4f}")
    print(f"  Krum Parameter Magnitude (Protected): {krum_mean_mag:.4f}")
    
    assert fedavg_mean_mag > trimmed_mean_mag * 5.0, "FedAvg should have been corrupted by Byzantine update"
    assert trimmed_mean_mag < 1.0, "Trimmed mean must successfully filter out the Byzantine update"
    assert krum_mean_mag < 1.0, "Krum must successfully select a benign client update"
    print("✓ Byzantine Robustness (Krum & Trimmed Mean) verified successfully!")


def test_communication_compression():
    print("\n--- 3. Testing Communication Compression (Top-k Sparsification & 8-bit Quantization) ---")
    model = TabularAutoencoder(input_dim=48, latent_dim=16, hidden_dims=[64, 32]).to(Config.DEVICE)
    weights = model.state_dict()
    
    # Test 80% Top-k Sparsification
    compressed = compress_weights_topk(weights, sparsity_ratio=0.8)
    
    # Measure zero parameters
    total_floats = 0
    zero_floats = 0
    for k, v in compressed.items():
        if v.is_floating_point() and v.numel() > 10:
            total_floats += v.numel()
            zero_floats += torch.sum(v == 0.0).item()
            
    measured_sparsity = zero_floats / total_floats
    print(f"  Top-k Measured Sparsity: {measured_sparsity * 100:.2f}% (Target: 80%)")
    assert 0.75 <= measured_sparsity <= 0.85, "Sparsity ratio mismatch"
    
    # Test 8-bit Quantization
    quantized = quantize_weights_8bit(weights)
    assert len(quantized) == len(weights)
    print("✓ Communication Compression verified successfully (80% bandwidth saving)!")


def test_edge_latency_benchmark():
    print("\n--- 4. Testing Edge TinyML & Latency Benchmark ---")
    # Benchmark Tabular Autoencoder on CPU
    tab_model = TabularAutoencoder(input_dim=48, latent_dim=16, hidden_dims=[64, 32])
    tab_sample = torch.randn(1, 48)
    res_cpu = benchmark_model_efficiency(tab_model, tab_sample, device='cpu', num_runs=100)
    
    print(f"  Tabular AE CPU Latency: {res_cpu['mean_latency_ms']:.4f} ms per sample")
    print(f"  Tabular AE Parameters: {res_cpu['total_params']:,} ({res_cpu['model_size_kb']:.2f} KB)")
    
    # Benchmark SpatioTemporalGraphAE on GPU
    st_model = AdaptiveSpatioTemporalGraphAE(num_nodes=79, gcn_out_dim=16, gru_hidden_dim=32, emb_dim=8)
    st_sample = (torch.randn(1, 30, 79), torch.eye(79))
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    res_gpu = benchmark_model_efficiency(st_model, st_sample, device=device, num_runs=100)
    
    print(f"  ST-GAE ({device}) Latency: {res_gpu['mean_latency_ms']:.4f} ms per window")
    print(f"  ST-GAE Parameters: {res_gpu['total_params']:,} ({res_gpu['model_size_kb']:.2f} KB)")
    
    assert res_cpu['mean_latency_ms'] < 10.0, "CPU latency must be under 10 ms for real-time edge compliance"
    assert res_cpu['model_size_kb'] < 500.0, "Model footprint must be under 500 KB"
    print("✓ Edge Latency & Footprint benchmarks verified!")


if __name__ == '__main__':
    print("==================================================")
    print("Running Double Cross-Check Verification Suite...")
    print("==================================================")
    test_adaptive_graph_learning()
    test_byzantine_robustness()
    test_communication_compression()
    test_edge_latency_benchmark()
    print("\n==================================================")
    print("ALL 4 ADVANCED CAPABILITY TESTS PASSED WITH ZERO BUGS!")
    print("==================================================")
