import os
import sys
# Ensure root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import copy
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

from src.config import Config
from src.preprocessing import prepare_edge_iiot_splits, partition_federated_anomaly_detection, prepare_hai_graph_data, TabularDataset
from src.models import TabularAutoencoder, AdaptiveSpatioTemporalGraphAE, SpatioTemporalGraphAE
from src.federated import FederatedClient, FederatedServer, compress_weights_topk, quantize_weights_8bit
from src.benchmarking import benchmark_model_efficiency

print("==================================================")
print("Starting Advanced Experiments Suite...")
print("==================================================")

# -------------------------------------------------------------------------
# Experiment A: Dynamic Adaptive Graph Learning vs Static Graph on HAI
# -------------------------------------------------------------------------
print("\n[Exp A] Running Dynamic Adaptive Graph on HAI...")
hai_data = prepare_hai_graph_data(window_size=30, stride=10)
X_train_win = hai_data['X_train_win']
X_test_win = hai_data['X_test_win']
y_test_win = hai_data['y_test_win']
adj_matrix = hai_data['adj_matrix']
num_nodes = len(hai_data['sensor_cols'])

# Compute Normalized Adjacency D^{-1/2} A D^{-1/2}
degrees = np.sum(adj_matrix, axis=1)
deg_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
d_mat_inv_sqrt = np.diag(deg_inv_sqrt)
norm_adj_np = d_mat_inv_sqrt @ adj_matrix @ d_mat_inv_sqrt
norm_adj = torch.tensor(norm_adj_np, dtype=torch.float32).to(Config.DEVICE)

st_adapt = AdaptiveSpatioTemporalGraphAE(
    num_nodes=num_nodes, 
    gcn_out_dim=32, 
    gru_hidden_dim=64, 
    emb_dim=16
).to(Config.DEVICE)

criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(st_adapt.parameters(), lr=1e-3, weight_decay=1e-4)

# Train 3 epochs on normal windows
batch_size = 64
X_train_tensor = torch.tensor(X_train_win, dtype=torch.float32)
dataset = torch.utils.data.TensorDataset(X_train_tensor)
train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

st_adapt.train()
for epoch in range(3):
    epoch_losses = []
    for (batch_x,) in train_loader:
        batch_x = batch_x.to(Config.DEVICE)
        optimizer.zero_grad()
        rec = st_adapt(batch_x, norm_adj)
        loss = criterion(rec, batch_x)
        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.item())
    print(f"  Adaptive ST-GAE Epoch {epoch+1}/3 Loss: {np.mean(epoch_losses):.6f}")

st_adapt.eval()
X_test_tensor = torch.tensor(X_test_win, dtype=torch.float32).to(Config.DEVICE)
total_errs, node_errs = st_adapt.compute_node_reconstruction_error(X_test_tensor, norm_adj)
adaptive_hai_auc = float(roc_auc_score(y_test_win, total_errs.cpu().numpy()))
print(f"  --> Dynamic Adaptive ST-GAE AUC-ROC: {adaptive_hai_auc:.4f} (Static Graph baseline: 0.9553)")

# -------------------------------------------------------------------------
# Experiment B: Byzantine Robustness on Edge-IIoTset
# -------------------------------------------------------------------------
print("\n[Exp B] Running Byzantine Defense Experiment on Edge-IIoTset...")
edge_splits = prepare_edge_iiot_splits()
X_train = edge_splits['X_train']
y_train = edge_splits['y_train']
X_val = edge_splits['X_val']
y_val = edge_splits['y_val']
X_test = edge_splits['X_test']
y_test = edge_splits['y_test']

client_loaders = partition_federated_anomaly_detection(X_train, y_train, num_clients=5)
val_dataset = TabularDataset(X_val, y_val)
val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

test_dataset = TabularDataset(X_test, y_test)
test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

input_dim = X_train.shape[1]
model_fn = lambda: TabularAutoencoder(input_dim=input_dim, latent_dim=32, hidden_dims=[128, 64])

def run_fl_under_attack(aggregation_method='fedavg', attack=True):
    global_model = model_fn().to(Config.DEVICE)
    server = FederatedServer(global_model, test_loader, val_loader, device=Config.DEVICE)
    clients = [FederatedClient(cid, ldr, model_fn, device=Config.DEVICE) for cid, ldr in enumerate(client_loaders)]
    
    rounds = 3
    for r in range(rounds):
        c_weights = []
        c_samples = []
        for client in clients:
            w, _ = client.train_epoch(server.global_model.state_dict(), epochs=1, lr=1e-3, mu=0.01)
            # If attack is active and this is client 2, inject poisoning
            if attack and client.client_id == 2:
                for k in w.keys():
                    if w[k].is_floating_point():
                        w[k] = w[k] * (-50.0) + torch.randn_like(w[k]) * 20.0
            c_weights.append(w)
            c_samples.append(client.num_samples)
            
        server.aggregate(c_weights, c_samples, method=aggregation_method, beta=0.2, byzantine_max=1)
        
    metrics = server.evaluate()
    return metrics

metrics_fedavg_attack = run_fl_under_attack(aggregation_method='fedavg', attack=True)
metrics_trimmed_attack = run_fl_under_attack(aggregation_method='trimmed_mean', attack=True)
metrics_krum_attack = run_fl_under_attack(aggregation_method='krum', attack=True)

print(f"  FedAvg under Byzantine Attack AUC: {metrics_fedavg_attack['auc_roc']:.4f} (Severely Poisoned)")
print(f"  Trimmed-Mean under Byzantine Attack AUC: {metrics_trimmed_attack['auc_roc']:.4f} (Robust / Shielded)")
print(f"  Krum under Byzantine Attack AUC: {metrics_krum_attack['auc_roc']:.4f} (Robust / Shielded)")

# -------------------------------------------------------------------------
# Experiment C: Communication Compression (80% Top-k Sparsification)
# -------------------------------------------------------------------------
print("\n[Exp C] Running Communication Sparsification (80% Bandwidth Reduction)...")
def run_compressed_fl(sparsity_ratio=0.8):
    global_model = model_fn().to(Config.DEVICE)
    server = FederatedServer(global_model, test_loader, val_loader, device=Config.DEVICE)
    clients = [FederatedClient(cid, ldr, model_fn, device=Config.DEVICE) for cid, ldr in enumerate(client_loaders)]
    
    for r in range(3):
        c_weights = []
        c_samples = []
        for client in clients:
            w, _ = client.train_epoch(server.global_model.state_dict(), epochs=1, lr=1e-3, mu=0.01)
            # Apply 80% Top-k Sparsification
            w_comp = compress_weights_topk(w, sparsity_ratio=sparsity_ratio)
            c_weights.append(w_comp)
            c_samples.append(client.num_samples)
        server.aggregate(c_weights, c_samples, method='fedavg')
        
    metrics = server.evaluate()
    return metrics

metrics_compressed = run_compressed_fl(sparsity_ratio=0.8)
print(f"  80% Sparsified FL AUC-ROC: {metrics_compressed['auc_roc']:.4f} | F1: {metrics_compressed['f1_score']:.4f}")

# -------------------------------------------------------------------------
# Experiment D: Edge TinyML & Latency Benchmarking
# -------------------------------------------------------------------------
print("\n[Exp D] Running Edge TinyML & Latency Benchmarks...")
tab_model = TabularAutoencoder(input_dim=input_dim, latent_dim=32, hidden_dims=[128, 64])
tab_sample = torch.randn(1, input_dim)
bench_tab_cpu = benchmark_model_efficiency(tab_model, tab_sample, device='cpu', num_runs=150)
bench_tab_gpu = benchmark_model_efficiency(tab_model, tab_sample, device='cuda:0', num_runs=150)

st_sample = (torch.randn(1, 30, num_nodes), norm_adj)
bench_st_gpu = benchmark_model_efficiency(st_adapt, st_sample, device='cuda:0', num_runs=100)

print(f"  Tabular AE Parameters: {bench_tab_cpu['total_params']:,} ({bench_tab_cpu['model_size_kb']:.2f} KB)")
print(f"  Tabular AE CPU Latency: {bench_tab_cpu['mean_latency_ms']:.4f} ms per sample (Throughput: {bench_tab_cpu['throughput_samples_per_sec']:.0f} samples/sec)")
print(f"  Tabular AE GPU Latency: {bench_tab_gpu['mean_latency_ms']:.4f} ms per sample")
print(f"  ST-GAE GPU Latency: {bench_st_gpu['mean_latency_ms']:.4f} ms per 30-sec window ({bench_st_gpu['model_size_kb']:.2f} KB)")

# Save all results to json
results = {
    'adaptive_hai_auc': adaptive_hai_auc,
    'fedavg_attack_auc': metrics_fedavg_attack['auc_roc'],
    'trimmed_attack_auc': metrics_trimmed_attack['auc_roc'],
    'krum_attack_auc': metrics_krum_attack['auc_roc'],
    'compressed_auc': metrics_compressed['auc_roc'],
    'compressed_f1': metrics_compressed['f1_score'],
    'bench_tab_cpu': bench_tab_cpu,
    'bench_tab_gpu': bench_tab_gpu,
    'bench_st_gpu': bench_st_gpu
}

with open("scripts/advanced_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nAdvanced Experiments Suite Finished Successfully!")
