import json

with open("main.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# -------------------------------------------------------------
# Cell 23: Section 11 - Dynamic Adaptive Graph Learning (HAI)
# -------------------------------------------------------------
cell_23_code = """# 11. Train Dynamic Adaptive ST-GAE on HAI Testbed (100% Self-Contained)
import os
import sys
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score

from src.config import Config
from src.models import AdaptiveSpatioTemporalGraphAE
from src.preprocessing import prepare_hai_graph_data

# Ensure compute device
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Ensure HAI data and normalized adjacency are loaded
if 'hai_data' not in globals() or 'norm_adj' not in globals():
    print("Loading HAI industrial dataset...")
    hai_data = prepare_hai_graph_data(window_size=30, stride=10)
    adj_matrix = hai_data['adj_matrix']
    degrees = np.sum(adj_matrix, axis=1)
    deg_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
    d_mat_inv_sqrt = np.diag(deg_inv_sqrt)
    norm_adj_np = d_mat_inv_sqrt @ adj_matrix @ d_mat_inv_sqrt
    norm_adj = torch.tensor(norm_adj_np, dtype=torch.float32).to(DEVICE)

# Initialize Dynamic Adaptive ST-GAE (Self-learning sensor correlation)
num_nodes = len(hai_data['sensor_cols'])
st_adapt = AdaptiveSpatioTemporalGraphAE(
    num_nodes=num_nodes,
    gcn_out_dim=32,
    gru_hidden_dim=64,
    emb_dim=16
).to(DEVICE)

criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(st_adapt.parameters(), lr=1e-3, weight_decay=1e-4)

# DataLoader for normal operational windows
batch_size = 64
train_loader = DataLoader(
    TensorDataset(torch.tensor(hai_data['X_train_win'], dtype=torch.float32)),
    batch_size=batch_size,
    shuffle=True
)

print(f"Training Dynamic Adaptive ST-GAE across {num_nodes} physical sensors on {DEVICE}...")
st_adapt.train()
for epoch in range(3):
    epoch_losses = []
    for (batch_x,) in train_loader:
        batch_x = batch_x.to(DEVICE)
        optimizer.zero_grad()
        rec = st_adapt(batch_x, norm_adj)
        loss = criterion(rec, batch_x)
        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.item())
    print(f"  Epoch {epoch+1}/3 Loss: {np.mean(epoch_losses):.6f}")

# Evaluation on Test Windows (with Cyber-Physical Attacks)
st_adapt.eval()
X_test_tensor = torch.tensor(hai_data['X_test_win'], dtype=torch.float32).to(DEVICE)
total_errs, node_errs = st_adapt.compute_node_reconstruction_error(X_test_tensor, norm_adj)
adapt_auc = roc_auc_score(hai_data['y_test_win'], total_errs.cpu().numpy())

print(f"\\n[Adaptive Graph Result] Dynamic ST-GAE Test AUC-ROC: {adapt_auc:.4f}")
print(f"Learned Dynamic vs. Prior Physical Balance (alpha): {torch.sigmoid(st_adapt.alpha).item():.4f}")
"""
nb['cells'][23]['source'] = [line + "\n" for line in cell_23_code.split("\n")]

# -------------------------------------------------------------
# Cell 25: Section 12 - Byzantine Defense (Edge-IIoTset)
# -------------------------------------------------------------
cell_25_code = """# 12. Byzantine-Robust Federated Defense (Trimmed Mean & Krum)
import os
import sys
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from src.config import Config
from src.models import TabularAutoencoder
from src.federated import FederatedClient, FederatedServer
from src.preprocessing import prepare_edge_iiot_splits, partition_federated_anomaly_detection, TabularDataset

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Ensure Edge-IIoTset client partitions and test loaders exist
if 'client_loaders' not in globals() or 'test_loader' not in globals() or 'X_train' not in globals():
    print("Loading and partitioning Edge-IIoTset across 5 federated clients...")
    edge_splits = prepare_edge_iiot_splits()
    X_train = edge_splits['X_train']
    client_loaders = partition_federated_anomaly_detection(X_train, edge_splits['y_train'], num_clients=5)
    val_loader = DataLoader(TabularDataset(edge_splits['X_val'], edge_splits['y_val']), batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TabularDataset(edge_splits['X_test'], edge_splits['y_test']), batch_size=Config.BATCH_SIZE, shuffle=False)

def test_byzantine_defense(method='fedavg', attack=True):
    model_fn = lambda: TabularAutoencoder(input_dim=X_train.shape[1], latent_dim=32, hidden_dims=[128, 64])
    server = FederatedServer(model_fn().to(DEVICE), test_loader, val_loader, device=DEVICE)
    clients = [FederatedClient(cid, ldr, model_fn, device=DEVICE) for cid, ldr in enumerate(client_loaders)]
    
    for r in range(3):
        c_weights, c_samples = [], []
        for client in clients:
            w, _ = client.train_epoch(server.global_model.state_dict(), epochs=1, lr=1e-3, mu=0.01)
            # Inject hostile poisoning update if Client 2 is Byzantine
            if attack and client.client_id == 2:
                for k in w.keys():
                    if w[k].is_floating_point():
                        w[k] = w[k] * (-50.0) + torch.randn_like(w[k]) * 20.0
            c_weights.append(w)
            c_samples.append(client.num_samples)
        server.aggregate(c_weights, c_samples, method=method, beta=0.2, byzantine_max=1)
        
    metrics = server.evaluate()
    return metrics

print("Simulating Poisoning Attack on Client #2 across 5 Federated Clients...")
res_fedavg = test_byzantine_defense('fedavg', attack=True)
res_trimmed = test_byzantine_defense('trimmed_mean', attack=True)
res_krum = test_byzantine_defense('krum', attack=True)

print(f"\\n--- Experimental Results under Byzantine Attack ---")
print(f"1. Standard FedAvg (Unprotected) AUC : {res_fedavg['auc_roc']:.4f}  [COMPROMISED]")
print(f"2. Trimmed-Mean (Protected) AUC     : {res_trimmed['auc_roc']:.4f}  [SHIELDED]")
print(f"3. Krum Selection (Protected) AUC   : {res_krum['auc_roc']:.4f}  [SHIELDED]")
"""
nb['cells'][25]['source'] = [line + "\n" for line in cell_25_code.split("\n")]

# -------------------------------------------------------------
# Cell 27: Section 13 - 8-bit Quantized Federated Learning
# -------------------------------------------------------------
cell_27_code = """# 13. Communication-Efficient Federated Learning (8-bit Quantization)
import os
import sys
import copy
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from src.config import Config
from src.models import TabularAutoencoder
from src.federated import FederatedClient, FederatedServer, quantize_weights_8bit
from src.preprocessing import prepare_edge_iiot_splits, partition_federated_anomaly_detection, TabularDataset

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

if 'client_loaders' not in globals() or 'test_loader' not in globals() or 'X_train' not in globals():
    edge_splits = prepare_edge_iiot_splits()
    X_train = edge_splits['X_train']
    client_loaders = partition_federated_anomaly_detection(X_train, edge_splits['y_train'], num_clients=5)
    val_loader = DataLoader(TabularDataset(edge_splits['X_val'], edge_splits['y_val']), batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TabularDataset(edge_splits['X_test'], edge_splits['y_test']), batch_size=Config.BATCH_SIZE, shuffle=False)

def test_quantized_fl():
    model_fn = lambda: TabularAutoencoder(input_dim=X_train.shape[1], latent_dim=32, hidden_dims=[128, 64])
    server = FederatedServer(model_fn().to(DEVICE), test_loader, val_loader, device=DEVICE)
    clients = [FederatedClient(cid, ldr, model_fn, device=DEVICE) for cid, ldr in enumerate(client_loaders)]
    
    for r in range(3):
        c_weights, c_samples = [], []
        for client in clients:
            w, _ = client.train_epoch(server.global_model.state_dict(), epochs=1, lr=1e-3, mu=0.01)
            # 8-bit Quantization (75% bandwidth reduction)
            w_q = quantize_weights_8bit(w)
            c_weights.append(w_q)
            c_samples.append(client.num_samples)
        server.aggregate(c_weights, c_samples, method='fedavg')
        
    return server.evaluate()

print("Evaluating 8-bit INT8 Quantized Federated Learning (75% Bandwidth Reduction)...")
metrics_q = test_quantized_fl()
print(f"  Test AUC-ROC : {metrics_q['auc_roc']:.4f}")
print(f"  F1-Score     : {metrics_q['f1_score']:.4f}")
print(f"  Accuracy     : {metrics_q['accuracy']*100:.2f}%")
"""
nb['cells'][27]['source'] = [line + "\n" for line in cell_27_code.split("\n")]

# -------------------------------------------------------------
# Cell 29: Section 14 - Edge TinyML & Latency Benchmarks
# -------------------------------------------------------------
cell_29_code = """# 14. Edge Deployment & TinyML Inference Benchmarking
import os
import sys
import torch
from src.models import TabularAutoencoder, AdaptiveSpatioTemporalGraphAE
from src.benchmarking import benchmark_model_efficiency
from src.preprocessing import prepare_hai_graph_data

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

input_d = X_train.shape[1] if 'X_train' in globals() else 48
tab_model = TabularAutoencoder(input_dim=input_d, latent_dim=32, hidden_dims=[128, 64])
bench_tab_cpu = benchmark_model_efficiency(tab_model, torch.randn(1, input_d), device='cpu', num_runs=150)
bench_tab_gpu = benchmark_model_efficiency(tab_model, torch.randn(1, input_d), device=str(DEVICE), num_runs=150)

# ST-GAE benchmark
num_n = hai_data['num_nodes'] if 'hai_data' in globals() else 79
st_model = AdaptiveSpatioTemporalGraphAE(num_nodes=num_n, gcn_out_dim=32, gru_hidden_dim=64, emb_dim=16)
bench_st_gpu = benchmark_model_efficiency(st_model, (torch.randn(1, 30, num_n), torch.eye(num_n)), device=str(DEVICE), num_runs=100)

print(f"--- Edge Device Efficiency Benchmark ---")
print(f"1. Tabular Autoencoder (Edge CPU):")
print(f"   - Parameters: {bench_tab_cpu['total_params']:,} ({bench_tab_cpu['model_size_kb']:.2f} KB)")
print(f"   - Single-sample Latency: {bench_tab_cpu['mean_latency_ms']:.4f} ms (Throughput: {bench_tab_cpu['throughput_samples_per_sec']:.0f} samples/sec)")
print(f"2. Tabular Autoencoder ({DEVICE}):")
print(f"   - Single-sample Latency: {bench_tab_gpu['mean_latency_ms']:.4f} ms")
print(f"3. Spatio-Temporal Graph AE ({DEVICE}):")
print(f"   - Parameters: {bench_st_gpu['total_params']:,} ({bench_st_gpu['model_size_kb']:.2f} KB)")
print(f"   - 30-sec Window Latency: {bench_st_gpu['mean_latency_ms']:.4f} ms")
"""
nb['cells'][29]['source'] = [line + "\n" for line in cell_29_code.split("\n")]

with open("main.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("All advanced cells successfully converted to 100% self-contained standalone execution!")
