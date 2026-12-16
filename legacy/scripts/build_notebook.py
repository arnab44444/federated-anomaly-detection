import nbformat as nbf

def build_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    # Title & Abstract
    cells.append(nbf.v4.new_markdown_cell("""# Dual-Domain Federated Anomaly Detection in Industrial IoT
### Integrating Spatio-Temporal Graph Neural Networks with Privacy-Preserving Federated Learning

---
**Core Research Objectives:**
1. **Domain 1 (Edge Cyber-Intrusion):** Privacy-preserving Federated Anomaly Detection across heterogeneous IIoT clients using Edge-IIoTset (14 distinct attack classes).
2. **Domain 2 (Physical CPS Anomaly & XAI):** Spatio-Temporal Graph Autoencoder (ST-GAE) on industrial multi-sensor testbed (HAI Dataset) with sensor-level Root Cause Localization.
3. **Integrity Protocol:** Zero data leakage, strict chronological ordering, leak-free normalization, and client-weighted Federated Averaging (FedAvg / FedProx).
"""))

    # Section 1: Environment & GPU Check
    cells.append(nbf.v4.new_markdown_cell("""## 1. Environment & Hardware Verification
We ensure deterministic execution and verify GPU acceleration (NVIDIA RTX 3060 CUDA)."""))

    cells.append(nbf.v4.new_code_cell("""import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve, auc, roc_auc_score, precision_recall_curve, confusion_matrix, classification_report

# Ensure project modules can be loaded
sys.path.append('.')
from src.config import Config
from src.preprocessing import prepare_edge_iiot_splits, partition_federated_anomaly_detection, prepare_hai_graph_data, TabularDataset
from src.models import TabularAutoencoder, SpatioTemporalGraphAE
from src.federated import FederatedClient, FederatedServer
from torch.utils.data import DataLoader

# Set random seeds for 100% reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(Config.SEED)
print(f"[Device] Using: {Config.DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
print(f"[PyTorch Version] {torch.__version__}")
"""))

    # Section 2: Data Preprocessing & Sanity Checks
    cells.append(nbf.v4.new_markdown_cell("""## 2. Dataset Preparation & Zero-Leakage Preprocessing
- Eliminates shortcut features (IPs, frame timestamps, MACs, text payloads).
- Removes zero-variance features.
- Fits `StandardScaler` strictly on training data (Zero Data Leakage)."""))

    cells.append(nbf.v4.new_code_cell("""# Prepare Edge-IIoTset splits with strict safeguards
splits = prepare_edge_iiot_splits()

X_train, y_train = splits['X_train'], splits['y_train']
X_val, y_val = splits['X_val'], splits['y_val']
X_test, y_test = splits['X_test'], splits['y_test']

print(f"Features dimension: {X_train.shape[1]}")
print(f"Train samples: {len(X_train)} | Val samples: {len(X_val)} | Test samples: {len(X_test)}")
print(f"Test Set Normal count: {np.sum(y_test == 0)} | Attack count: {np.sum(y_test == 1)}")
"""))

    # Section 3: Federated Client Partitioning
    cells.append(nbf.v4.new_markdown_cell("""## 3. Federated Client Partitioning (Benign Manifold Setup)
Each client node locally trains on normal telemetry without sharing raw data with the central server or other clients."""))

    cells.append(nbf.v4.new_code_cell("""client_loaders = partition_federated_anomaly_detection(X_train, y_train, num_clients=Config.NUM_CLIENTS)

# Validation and Test DataLoaders
val_loader = DataLoader(TabularDataset(X_val, y_val), batch_size=Config.BATCH_SIZE, shuffle=False)
test_loader = DataLoader(TabularDataset(X_test, y_test), batch_size=Config.BATCH_SIZE, shuffle=False)
"""))

    # Section 4: Federated Training (FedAvg & FedProx)
    cells.append(nbf.v4.new_markdown_cell("""## 4. Federated Anomaly Detection Training
We instantiate the global model and clients, running federated rounds with exact client-weighted aggregation:
$$\\mathbf{w}^{t+1} = \\sum_{k=1}^K \\frac{n_k}{N} \\mathbf{w}_k^{t+1}$$"""))

    cells.append(nbf.v4.new_code_cell("""input_dim = X_train.shape[1]
global_model = TabularAutoencoder(input_dim=input_dim, latent_dim=16, hidden_dims=[64, 32]).to(Config.DEVICE)
server = FederatedServer(global_model, test_loader, val_loader)

clients = [
    FederatedClient(k+1, loader, lambda: TabularAutoencoder(input_dim=input_dim, latent_dim=16, hidden_dims=[64, 32]))
    for k, loader in enumerate(client_loaders)
]

ROUNDS = 5
history = []

print(f"--- Starting Federated Anomaly Detection ({ROUNDS} Rounds) ---")
global_weights = global_model.state_dict()

for r in range(1, ROUNDS + 1):
    client_weights = []
    client_samples = []
    round_losses = []
    
    for client in clients:
        w_k, loss_k = client.train_epoch(global_weights, epochs=2, lr=1e-3, mu=0.01)
        client_weights.append(w_k)
        client_samples.append(client.num_samples)
        round_losses.append(loss_k)
        
    global_weights = server.aggregate(client_weights, client_samples)
    metrics = server.evaluate()
    metrics['round'] = r
    metrics['avg_client_loss'] = float(np.mean(round_losses))
    history.append(metrics)
    
    print(f"Round {r:02d} | Loss: {metrics['avg_client_loss']:.4f} | F1: {metrics['f1_score']:.4f} | AUC-ROC: {metrics['auc_roc']:.4f} | Acc: {metrics['accuracy']:.4f}")
"""))

    # Section 5: Visualizing Anomaly Detection Results
    cells.append(nbf.v4.new_markdown_cell("""## 5. Evaluation & Performance Visualizations
We plot the convergence across federated rounds, the ROC curve, and the test reconstruction error distribution."""))

    cells.append(nbf.v4.new_code_cell("""df_history = pd.DataFrame(history)

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(df_history['round'], df_history['auc_roc'], marker='o', label='AUC-ROC', color='royalblue')
plt.plot(df_history['round'], df_history['f1_score'], marker='s', label='F1-Score', color='crimson')
plt.title('Federated Anomaly Detection Convergence')
plt.xlabel('Federated Round')
plt.ylabel('Score')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(df_history['round'], df_history['avg_client_loss'], marker='^', label='Reconstruction Loss', color='darkorange')
plt.title('Client Average Reconstruction Loss')
plt.xlabel('Federated Round')
plt.ylabel('MSE Loss')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()
"""))

    # Section 6: Spatio-Temporal Graph Autoencoder on HAI
    cells.append(nbf.v4.new_markdown_cell("""## 6. Domain 2: Spatio-Temporal Graph Autoencoder (HAI Dataset)
### Industrial Sensor Topology & Root Cause Localization (Explainable AI)
We now train the **Spatio-Temporal Graph Autoencoder (ST-GAE)** on the 79-sensor industrial testbed and evaluate its ability to pinpoint faulty physical sensors."""))

    cells.append(nbf.v4.new_code_cell("""hai_data = prepare_hai_graph_data(window_size=30, stride=30)
num_sensors = hai_data['adj_matrix'].shape[0]

# Adjacency normalization
adj = hai_data['adj_matrix'] + np.eye(num_sensors)
degrees = np.array(adj.sum(1))
deg_inv_sqrt = np.power(degrees, -0.5, where=(degrees > 0))
deg_inv_sqrt[degrees == 0] = 0.0
norm_adj = torch.tensor(np.diag(deg_inv_sqrt).dot(adj).dot(np.diag(deg_inv_sqrt)), dtype=torch.float32).to(Config.DEVICE)

st_gae = SpatioTemporalGraphAE(num_nodes=num_sensors, node_in_dim=1, gcn_out_dim=16, gru_hidden_dim=32).to(Config.DEVICE)
optimizer_st = torch.optim.AdamW(st_gae.parameters(), lr=1e-3)
criterion_st = nn.MSELoss()

print(f"[ST-GAE] Training Spatio-Temporal Graph Autoencoder on {len(hai_data['X_train_win'])} windows...")
X_train_tensor = torch.tensor(hai_data['X_train_win'], dtype=torch.float32)
train_loader_hai = DataLoader(torch.utils.data.TensorDataset(X_train_tensor), batch_size=64, shuffle=True)

st_gae.train()
for epoch in range(3):
    total_loss = 0
    for (bx,) in train_loader_hai:
        bx = bx.to(Config.DEVICE)
        optimizer_st.zero_grad()
        rec = st_gae(bx, norm_adj)
        loss = criterion_st(rec, bx)
        loss.backward()
        optimizer_st.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/3 | Train Loss: {total_loss/len(train_loader_hai):.4f}")

# Root Cause Localization Evaluation
st_gae.eval()
X_test_tensor = torch.tensor(hai_data['X_test_win'], dtype=torch.float32).to(Config.DEVICE)
total_errs, node_errs = st_gae.compute_node_reconstruction_error(X_test_tensor, norm_adj)

y_hai_test = hai_data['y_test_win']
from sklearn.metrics import roc_auc_score
hai_auc = roc_auc_score(y_hai_test, total_errs.cpu().numpy())
print(f"\\n[HAI Test Results] Spatio-Temporal Graph AE AUC-ROC: {hai_auc:.4f}")

# Show top anomalous sensors during attack windows (Explainability / XAI)
attack_indices = np.where(y_hai_test == 1)[0]
if len(attack_indices) > 0:
    sample_atk = attack_indices[0]
    sample_node_err = node_errs[sample_atk].cpu().numpy()
    top5_culprits = np.argsort(sample_node_err)[-5:][::-1]
    
    print(f"\\n[Root-Cause Analysis] Top 5 Anomalous Sensors for Attack Window #{sample_atk}:")
    for rank, idx in enumerate(top5_culprits, 1):
        print(f"{rank}. Sensor: {hai_data['sensor_cols'][idx]} | Reconstruction Error: {sample_node_err[idx]:.4f}")
"""))

    nb['cells'] = cells
    with open('main.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("main.ipynb successfully generated!")

if __name__ == '__main__':
    build_notebook()
