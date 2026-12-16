import nbformat as nbf

def generate_self_contained_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    # Cell 1: Markdown Title
    cells.append(nbf.v4.new_markdown_cell("""# Dual-Domain Federated Anomaly Detection in Industrial IoT
### Integrating Spatio-Temporal Graph Neural Networks with Privacy-Preserving Federated Learning

---
**Core Research Pipeline & Methodology:**
1. **Self-Contained Architecture:** All preprocessing, neural models (Tabular Autoencoder & Spatio-Temporal Graph-AE), and Federated Learning engine (FedAvg / FedProx) are implemented directly in this notebook.
2. **Domain 1 (Edge Cyber-Intrusion):** Privacy-preserving Federated Anomaly Detection across heterogeneous IIoT clients using Edge-IIoTset (14 distinct attack classes).
3. **Domain 2 (Physical CPS Anomaly & XAI):** Spatio-Temporal Graph Autoencoder (ST-GAE) on industrial multi-sensor testbed (HAI Dataset) with sensor-level Root Cause Localization (Explainable AI).
4. **Integrity Protocol:** Zero data leakage, strict chronological ordering, leak-free normalization, and client-weighted Federated Averaging.
"""))

    # Cell 2: Code - Imports & Setup
    cells.append(nbf.v4.new_markdown_cell("## 1. Setup, Reproducibility & GPU Verification"))
    cells.append(nbf.v4.new_code_cell("""import os
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, confusion_matrix
)

# 100% Deterministic Reproducibility
SEED = 42
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(SEED)

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"[Compute Device] {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
print(f"[PyTorch Version] {torch.__version__}")
"""))

    # Cell 3: Code - Datasets & Leakage-Free Preprocessing
    cells.append(nbf.v4.new_markdown_cell("""## 2. Data Preprocessing & Zero-Leakage Pipeline
- Eliminates shortcut features (IPs, frame timestamps, MACs, text payloads).
- Removes zero-variance features.
- Fits `StandardScaler` strictly on training data (Zero Data Leakage)."""))
    cells.append(nbf.v4.new_code_cell("""class TabularDataset(Dataset):
    \"\"\"PyTorch Dataset for tabular IIoT telemetry.\"\"\"
    def __init__(self, X, y_bin):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_bin = torch.tensor(y_bin, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_bin[idx]


def clean_and_split_edge_iiot(csv_path='data/edge_iiotset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv', test_size=0.2, val_size=0.1):
    \"\"\"
    Loads and preprocesses Edge-IIoTset with zero data leakage.
    \"\"\"
    print(f"[Edge-IIoTset] Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    
    # 1. Drop Leaky and identity columns that cause shortcut learning
    drop_leaky = [
        'frame.time', 'ip.src_host', 'ip.dst_host', 'arp.dst.proto_ipv4', 'arp.src.proto_ipv4',
        'http.file_data', 'http.request.full_uri', 'icmp.transmit_timestamp', 'http.referer',
        'http.request.uri.query', 'tcp.options', 'tcp.payload', 'tcp.srcport', 'tcp.dstport',
        'udp.port', 'dns.qry.name', 'mqtt.msg'
    ]
    
    # 2. Drop constant / zero-variance features
    constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
    to_drop = list(set(drop_leaky + constant_cols))
    df_clean = df.drop(columns=[c for c in to_drop if c in df.columns], errors='ignore')
    
    # 3. Clean string anomalies in numerical columns
    df_clean['dns.qry.name.len'] = pd.to_numeric(df_clean['dns.qry.name.len'], errors='coerce').fillna(0)
    df_clean['mqtt.conack.flags'] = pd.to_numeric(df_clean['mqtt.conack.flags'], errors='coerce').fillna(0)
    
    # 4. One-hot encode legitimate protocol header fields
    cat_cols = ['http.request.method', 'http.request.version', 'mqtt.protoname', 'mqtt.topic']
    existing_cat = [c for c in cat_cols if c in df_clean.columns]
    df_clean = pd.get_dummies(df_clean, columns=existing_cat, drop_first=True)
    
    # 5. Extract strictly numeric features and labels
    feature_cols = [c for c in df_clean.columns if c not in ['Attack_label', 'Attack_type']]
    X = df_clean[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(np.float32).values
    y_bin = df_clean['Attack_label'].values.astype(np.int64)
    
    # Assertions for mathematical integrity
    assert not np.isnan(X).any(), "NaN detected in feature matrix!"
    assert not np.isinf(X).any(), "Inf detected in feature matrix!"
    
    # 6. Stratified Split: Train, Validation, Test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_bin, test_size=(test_size + val_size), random_state=SEED, stratify=y_bin
    )
    relative_test_ratio = test_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_ratio, random_state=SEED, stratify=y_temp
    )
    
    # 7. Scaler fit STRICTLY on Training Split (Zero Leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)
    
    print(f"[Data Split] Train: {X_train_scaled.shape}, Val: {X_val_scaled.shape}, Test: {X_test_scaled.shape}")
    print(f"[Edge-IIoTset] Test Normal: {np.sum(y_test == 0)}, Test Attack: {np.sum(y_test == 1)}")
    
    return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, feature_cols
"""))

    # Cell 4: Code - Neural Network Architectures
    cells.append(nbf.v4.new_markdown_cell("""## 3. Model Architectures
1. **Tabular Autoencoder:** Latent bottleneck encoder-decoder with Batch Normalization and LeakyReLU for reconstructing normal IIoT traffic.
2. **Spatio-Temporal Graph Autoencoder (ST-GAE):** Spatial Graph Convolution (GCN) + Temporal GRU for sensor graph anomaly detection & explainable root-cause localization."""))
    cells.append(nbf.v4.new_code_cell("""class TabularAutoencoder(nn.Module):
    \"\"\"Deep Autoencoder for IIoT tabular anomaly detection.\"\"\"
    def __init__(self, input_dim, latent_dim=16, hidden_dims=[64, 32], dropout_rate=0.1):
        super(TabularAutoencoder, self).__init__()
        
        # Encoder
        enc_layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            enc_layers.extend([
                nn.Linear(in_d, h_d),
                nn.BatchNorm1d(h_d),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout_rate)
            ])
            in_d = h_d
        enc_layers.append(nn.Linear(in_d, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)
        
        # Decoder
        dec_layers = []
        in_d = latent_dim
        for h_d in reversed(hidden_dims):
            dec_layers.extend([
                nn.Linear(in_d, h_d),
                nn.BatchNorm1d(h_d),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout_rate)
            ])
            in_d = h_d
        dec_layers.append(nn.Linear(in_d, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        latent = self.encoder(x)
        return self.decoder(latent)


class GraphConvolutionLayer(nn.Module):
    \"\"\"Spatial GCN message passing layer: Z = D^{-1/2} A D^{-1/2} X W\"\"\"
    def __init__(self, in_features, out_features):
        super(GraphConvolutionLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x, norm_adj):
        ax = torch.matmul(norm_adj, x)
        return self.linear(ax) + self.bias


class SpatioTemporalGraphAE(nn.Module):
    \"\"\"Spatio-Temporal Graph Autoencoder (ST-GAE) with sensor-level error decomposition.\"\"\"
    def __init__(self, num_nodes, node_in_dim=1, gcn_out_dim=16, gru_hidden_dim=32):
        super(SpatioTemporalGraphAE, self).__init__()
        self.num_nodes = num_nodes
        self.gcn_out_dim = gcn_out_dim
        
        self.spatial_gcn = GraphConvolutionLayer(node_in_dim, gcn_out_dim)
        self.temporal_gru = nn.GRU(
            input_size=num_nodes * gcn_out_dim,
            hidden_size=gru_hidden_dim,
            batch_first=True
        )
        self.decoder_linear = nn.Linear(gru_hidden_dim, num_nodes * gcn_out_dim)
        self.recon_proj = nn.Linear(gcn_out_dim, node_in_dim)

    def forward(self, x_seq, norm_adj):
        B, T, N = x_seq.shape
        x_reshaped = x_seq.unsqueeze(-1)
        
        spatial_feats = []
        for t in range(T):
            xt = x_reshaped[:, t, :, :]
            zt = F.relu(self.spatial_gcn(xt, norm_adj))
            spatial_feats.append(zt.view(B, N * self.gcn_out_dim))
            
        spatial_seq = torch.stack(spatial_feats, dim=1)
        gru_out, _ = self.temporal_gru(spatial_seq)
        
        dec = F.relu(self.decoder_linear(gru_out)).view(B, T, N, self.gcn_out_dim)
        reconstruction = self.recon_proj(dec).squeeze(-1)
        return reconstruction

    def compute_node_reconstruction_error(self, x_seq, norm_adj):
        with torch.no_grad():
            x_rec = self.forward(x_seq, norm_adj)
            node_errors = torch.mean((x_seq - x_rec) ** 2, dim=1)
            total_error = torch.mean(node_errors, dim=1)
        return total_error, node_errors
"""))

    # Cell 5: Code - Federated Learning Engine
    cells.append(nbf.v4.new_markdown_cell("""## 4. Federated Learning Framework (FedAvg & FedProx)
- `FederatedClient`: Local client training with optional proximal regularization $\\mu \\|\\mathbf{w} - \\mathbf{w}_{global}\\|^2$.
- `FederatedServer`: Mathematically exact sample-weighted parameter aggregation:
$$\\mathbf{w}^{t+1} = \\sum_{k=1}^K \\frac{n_k}{N} \\mathbf{w}_k^{t+1}$$"""))
    cells.append(nbf.v4.new_code_cell("""class FederatedClient:
    def __init__(self, client_id, dataloader, model_fn, device=DEVICE):
        self.client_id = client_id
        self.dataloader = dataloader
        self.device = device
        self.model = model_fn().to(device)
        self.num_samples = len(dataloader.dataset)

    def train_epoch(self, global_model_weights, epochs=2, lr=1e-3, mu=0.01):
        self.model.load_state_dict(copy.deepcopy(global_model_weights))
        self.model.train()
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-5)
        criterion = nn.MSELoss()
        global_params = [p.clone().detach() for p in self.model.parameters()]
        
        epoch_losses = []
        for _ in range(epochs):
            batch_losses = []
            for batch_X, _ in self.dataloader:
                batch_X = batch_X.to(self.device)
                optimizer.zero_grad()
                rec = self.model(batch_X)
                loss = criterion(rec, batch_X)
                
                # FedProx Proximal Term
                if mu > 0.0:
                    prox = sum(torch.sum((w - w_t) ** 2) for w, w_t in zip(self.model.parameters(), global_params))
                    loss += (mu / 2.0) * prox
                    
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                batch_losses.append(loss.item())
            epoch_losses.append(np.mean(batch_losses))
            
        return copy.deepcopy(self.model.state_dict()), float(np.mean(epoch_losses))


class FederatedServer:
    def __init__(self, global_model, test_loader, val_loader=None, device=DEVICE):
        self.global_model = global_model.to(device)
        self.test_loader = test_loader
        self.val_loader = val_loader
        self.device = device

    def aggregate(self, client_weights, client_sample_sizes):
        total_samples = sum(client_sample_sizes)
        averaged_weights = copy.deepcopy(client_weights[0])
        
        for key in averaged_weights.keys():
            averaged_weights[key] = torch.zeros_like(averaged_weights[key], dtype=torch.float32)
            
        for w_k, n_k in zip(client_weights, client_sample_sizes):
            factor = float(n_k) / float(total_samples)
            for key in averaged_weights.keys():
                averaged_weights[key] += w_k[key].to(self.device) * factor
                
        self.global_model.load_state_dict(averaged_weights)
        return copy.deepcopy(averaged_weights)

    def evaluate(self, threshold_percentile=98.0):
        self.global_model.eval()
        
        # 1. Validation Normal Threshold (Zero Leakage)
        val_errors = []
        if self.val_loader is not None:
            with torch.no_grad():
                for batch_X, batch_y in self.val_loader:
                    batch_X = batch_X.to(self.device)
                    normal_mask = (batch_y.squeeze() == 0)
                    if torch.sum(normal_mask) > 0:
                        norm_X = batch_X[normal_mask]
                        err = torch.mean((norm_X - self.global_model(norm_X)) ** 2, dim=1).cpu().numpy()
                        val_errors.extend(err)
                        
        threshold = np.percentile(val_errors, threshold_percentile) if len(val_errors) > 0 else 0.5
        
        # 2. Test Evaluation
        test_errors, test_labels = [], []
        with torch.no_grad():
            for batch_X, batch_y in self.test_loader:
                batch_X = batch_X.to(self.device)
                err = torch.mean((batch_X - self.global_model(batch_X)) ** 2, dim=1).cpu().numpy()
                test_errors.extend(err)
                test_labels.extend(batch_y.squeeze().numpy())
                
        test_errors = np.array(test_errors)
        test_labels = np.array(test_labels)
        preds = (test_errors > threshold).astype(int)
        
        return {
            'threshold': float(threshold),
            'accuracy': float(accuracy_score(test_labels, preds)),
            'precision': float(precision_score(test_labels, preds, zero_division=0)),
            'recall': float(recall_score(test_labels, preds, zero_division=0)),
            'f1_score': float(f1_score(test_labels, preds, zero_division=0)),
            'auc_roc': float(roc_auc_score(test_labels, test_errors)),
            'test_errors': test_errors,
            'test_labels': test_labels
        }
"""))

    # Cell 6: Code - Federated Partitioning & Execution
    cells.append(nbf.v4.new_markdown_cell("""## 5. Domain 1 Execution: Federated Anomaly Detection (Edge-IIoTset)
We partition the normal operational telemetry across 5 federated clients and train for 5 rounds using `FedProx`."""))
    cells.append(nbf.v4.new_code_cell("""# 1. Load Data
X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = clean_and_split_edge_iiot()

# 2. Partition Normal Data across 5 Federated Clients (Benign Manifold Learning)
NUM_CLIENTS = 5
normal_train_idx = np.where(y_train == 0)[0]
np.random.shuffle(normal_train_idx)
client_splits = np.array_split(normal_train_idx, NUM_CLIENTS)

client_loaders = []
for k in range(NUM_CLIENTS):
    X_k = X_train[client_splits[k]]
    y_k = y_train[client_splits[k]]
    loader_k = DataLoader(TabularDataset(X_k, y_k), batch_size=128, shuffle=True)
    client_loaders.append(loader_k)
    print(f"Client {k+1}: {len(X_k)} benign training samples")

val_loader = DataLoader(TabularDataset(X_val, y_val), batch_size=128, shuffle=False)
test_loader = DataLoader(TabularDataset(X_test, y_test), batch_size=128, shuffle=False)

# 3. Initialize Global Server & Clients
input_dim = X_train.shape[1]
global_model = TabularAutoencoder(input_dim=input_dim, latent_dim=16, hidden_dims=[64, 32]).to(DEVICE)
server = FederatedServer(global_model, test_loader, val_loader, device=DEVICE)

clients = [
    FederatedClient(k+1, loader, lambda: TabularAutoencoder(input_dim=input_dim, latent_dim=16, hidden_dims=[64, 32]), device=DEVICE)
    for k, loader in enumerate(client_loaders)
]

# 4. Federated Training Rounds
FL_ROUNDS = 5
history = []
global_weights = global_model.state_dict()

print(f"\\n--- Running Federated Training ({FL_ROUNDS} Rounds) ---")
for r in range(1, FL_ROUNDS + 1):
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
    metrics['avg_loss'] = float(np.mean(round_losses))
    history.append(metrics)
    
    print(f"Round {r:02d} | Avg Loss: {metrics['avg_loss']:.4f} | F1: {metrics['f1_score']:.4f} | AUC-ROC: {metrics['auc_roc']:.4f} | Acc: {metrics['accuracy']:.4f}")
"""))

    # Cell 7: Code - Evaluation Visualizations
    cells.append(nbf.v4.new_markdown_cell("## 6. Federated Convergence & ROC Curve Analysis"))
    cells.append(nbf.v4.new_code_cell("""df_hist = pd.DataFrame(history)

plt.figure(figsize=(15, 4))

# 1. Metric Convergence
plt.subplot(1, 3, 1)
plt.plot(df_hist['round'], df_hist['auc_roc'], marker='o', label='AUC-ROC', color='#1f77b4', lw=2)
plt.plot(df_hist['round'], df_hist['f1_score'], marker='s', label='F1-Score', color='#d62728', lw=2)
plt.plot(df_hist['round'], df_hist['accuracy'], marker='^', label='Accuracy', color='#2ca02c', lw=2)
plt.title('Federated Anomaly Detection Convergence')
plt.xlabel('Round')
plt.ylabel('Score')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()

# 2. Reconstruction Loss
plt.subplot(1, 3, 2)
plt.plot(df_hist['round'], df_hist['avg_loss'], marker='o', color='#ff7f0e', lw=2)
plt.title('Average Client Reconstruction Loss')
plt.xlabel('Round')
plt.ylabel('MSE Loss')
plt.grid(True, linestyle='--', alpha=0.5)

# 3. Final Round ROC Curve
plt.subplot(1, 3, 3)
final_metrics = history[-1]
fpr, tpr, _ = roc_curve(final_metrics['test_labels'], final_metrics['test_errors'])
plt.plot(fpr, tpr, color='#9467bd', lw=2, label=f"AUC = {final_metrics['auc_roc']:.4f}")
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.title('Final Global Model ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()

plt.tight_layout()
plt.show()
"""))

    # Cell 8: Code - Domain 2: Spatio-Temporal Graph AE on HAI
    cells.append(nbf.v4.new_markdown_cell("""## 7. Domain 2: Spatio-Temporal Graph Autoencoder (HAI Industrial Testbed)
### Physical Sensor Topology & Root Cause Localization (Explainable AI)
We train the **Spatio-Temporal Graph Autoencoder (ST-GAE)** on the 79-sensor industrial testbed and locate anomalous physical sensors during attacks."""))
    cells.append(nbf.v4.new_code_cell("""# 1. Load Chronological HAI Data
train_path = 'data/hai/hai-master/hai-21.03/train1.csv.gz'
test_path = 'data/hai/hai-master/hai-21.03/test1.csv.gz'

df_hai_train = pd.read_csv(train_path, compression='gzip')
df_hai_test = pd.read_csv(test_path, compression='gzip')

sensor_cols = [c for c in df_hai_train.columns if c != 'time' and 'attack' not in c.lower()]
print(f"[HAI] Identified {len(sensor_cols)} physical sensor channels.")

# Forward/Backward fill for industrial flatlines
train_raw = df_hai_train[sensor_cols].ffill().bfill().values.astype(np.float32)
test_raw = df_hai_test[sensor_cols].ffill().bfill().values.astype(np.float32)
test_labels_raw = df_hai_test['attack'].values.astype(np.int64) if 'attack' in df_hai_test.columns else np.zeros(len(df_hai_test))

# Scaler fit ONLY on normal train
hai_scaler = StandardScaler()
train_scaled = hai_scaler.fit_transform(train_raw)
test_scaled = hai_scaler.transform(test_raw)

# 2. Sensor Graph Adjacency Matrix
num_sensors = len(sensor_cols)
stds = np.std(train_scaled, axis=0)
valid_sensors = (stds > 1e-6)
corr_matrix = np.zeros((num_sensors, num_sensors), dtype=np.float32)
if np.any(valid_sensors):
    valid_corr = np.nan_to_num(np.corrcoef(train_scaled[:, valid_sensors].T), nan=0.0)
    corr_matrix[np.ix_(valid_sensors, valid_sensors)] = valid_corr

adj = np.where(np.abs(corr_matrix) > 0.4, np.abs(corr_matrix), 0.0)
np.fill_diagonal(adj, 1.0) # Self loops

# Normalized Adjacency D^{-1/2} A D^{-1/2}
degrees = np.array(adj.sum(1))
deg_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
norm_adj = torch.tensor(np.diag(deg_inv_sqrt).dot(adj).dot(np.diag(deg_inv_sqrt)), dtype=torch.float32).to(DEVICE)

# 3. Create Sliding Windows (Window=30s, Stride=30s)
def make_windows(data, labels=None, w=30, s=30):
    X_w, y_w = [], []
    for i in range(0, len(data) - w + 1, s):
        X_w.append(data[i:i+w])
        if labels is not None:
            y_w.append(1 if np.any(labels[i:i+w] == 1) else 0)
    return np.array(X_w, dtype=np.float32), np.array(y_w, dtype=np.int64) if labels is not None else np.zeros(len(X_w))

X_train_win, _ = make_windows(train_scaled)
X_test_win, y_test_win = make_windows(test_scaled, test_labels_raw)
print(f"[HAI Windows] Train: {X_train_win.shape} | Test: {X_test_win.shape}")

# 4. Train Spatio-Temporal Graph AE
st_gae = SpatioTemporalGraphAE(num_nodes=num_sensors, node_in_dim=1, gcn_out_dim=16, gru_hidden_dim=32).to(DEVICE)
optimizer_st = torch.optim.AdamW(st_gae.parameters(), lr=1e-3)
criterion_st = nn.MSELoss()

hai_train_loader = DataLoader(torch.utils.data.TensorDataset(torch.tensor(X_train_win)), batch_size=64, shuffle=True)
st_gae.train()

print(f"\\n--- Training Spatio-Temporal Graph Autoencoder (3 Epochs) ---")
for epoch in range(3):
    total_l = 0
    for (bx,) in hai_train_loader:
        bx = bx.to(DEVICE)
        optimizer_st.zero_grad()
        rec = st_gae(bx, norm_adj)
        loss = criterion_st(rec, bx)
        loss.backward()
        optimizer_st.step()
        total_l += loss.item()
    print(f"Epoch {epoch+1}/3 | Train Loss: {total_l/len(hai_train_loader):.4f}")

# 5. Evaluate Anomaly Detection & Sensor Root-Cause
st_gae.eval()
X_test_tensor = torch.tensor(X_test_win).to(DEVICE)
total_errs, node_errs = st_gae.compute_node_reconstruction_error(X_test_tensor, norm_adj)

hai_auc = roc_auc_score(y_test_win, total_errs.cpu().numpy())
print(f"\\n[HAI Evaluation] Spatio-Temporal Graph Autoencoder AUC-ROC: {hai_auc:.4f}")

# 6. Explainable AI: Top Root-Cause Sensors for Attack Event
attack_indices = np.where(y_test_win == 1)[0]
if len(attack_indices) > 0:
    sample_idx = attack_indices[0]
    sample_errors = node_errs[sample_idx].cpu().numpy()
    top5_idx = np.argsort(sample_errors)[-5:][::-1]
    
    print(f"\\n================ Root Cause Localization (XAI) ================")
    print(f"Attack Window #{sample_idx} - Top 5 Attributed Physical Sensors:")
    for rank, idx in enumerate(top5_idx, 1):
        print(f"  {rank}. Sensor: {sensor_cols[idx]:15s} | Anomaly Score: {sample_errors[idx]:.4f}")
"""))

    nb['cells'] = cells
    with open('main.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("main.ipynb successfully rebuilt as 100% self-contained!")

if __name__ == '__main__':
    generate_self_contained_notebook()
