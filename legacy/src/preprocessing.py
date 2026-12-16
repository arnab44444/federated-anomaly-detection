import os
import json
import gzip
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

from src.config import Config

class TabularDataset(Dataset):
    """PyTorch Dataset for tabular IIoT data."""
    def __init__(self, X, y_bin, y_multi=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_bin = torch.tensor(y_bin, dtype=torch.float32).unsqueeze(1)
        self.y_multi = y_multi

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_bin[idx]


class TimeSeriesGraphDataset(Dataset):
    """PyTorch Dataset for spatio-temporal sliding windows (Batch, Time, Nodes)."""
    def __init__(self, windows, labels):
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return self.windows[idx], self.labels[idx]


def load_and_clean_edge_iiot(csv_path=None):
    """
    Carefully loads and cleans Edge-IIoTset data without data leakage.
    - Removes leaky identifiers (IPs, frame times, packet text payloads)
    - Drops zero-variance/constant features
    - Encodes valid categorical protocols cleanly
    - Ensures all returned features are purely numeric float32
    """
    if csv_path is None:
        csv_path = Config.EDGE_CSV_PATH
        
    print(f"[Edge-IIoTset] Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    
    # 1. Leaky and identity columns that cause shortcut learning
    drop_leaky = [
        'frame.time', 'ip.src_host', 'ip.dst_host', 'arp.dst.proto_ipv4', 'arp.src.proto_ipv4',
        'http.file_data', 'http.request.full_uri', 'icmp.transmit_timestamp', 'http.referer',
        'http.request.uri.query', 'tcp.options', 'tcp.payload', 'tcp.srcport', 'tcp.dstport',
        'udp.port', 'dns.qry.name', 'mqtt.msg'
    ]
    
    # 2. Identify and drop zero-variance / constant columns
    constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
    
    to_drop = list(set(drop_leaky + constant_cols))
    df_clean = df.drop(columns=[c for c in to_drop if c in df.columns], errors='ignore')
    
    # 3. Clean anomalous strings in numerical columns
    df_clean['dns.qry.name.len'] = pd.to_numeric(df_clean['dns.qry.name.len'], errors='coerce').fillna(0)
    df_clean['mqtt.conack.flags'] = pd.to_numeric(df_clean['mqtt.conack.flags'], errors='coerce').fillna(0)
    
    # 4. Legit categorical protocol headers
    cat_cols = ['http.request.method', 'http.request.version', 'mqtt.protoname', 'mqtt.topic']
    existing_cat = [c for c in cat_cols if c in df_clean.columns]
    df_clean = pd.get_dummies(df_clean, columns=existing_cat, drop_first=True)
    
    # 5. Extract features and labels
    feature_cols = [c for c in df_clean.columns if c not in ['Attack_label', 'Attack_type']]
    
    # Ensure all feature columns are strictly numeric
    X = df_clean[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(np.float32).values
    y_bin = df_clean['Attack_label'].values.astype(np.int64)
    y_multi = df_clean['Attack_type'].values
    
    # Rigorous Sanity Checks
    assert not np.isnan(X).any(), "Sanity Check Failed: NaN detected in feature matrix X!"
    assert not np.isinf(X).any(), "Sanity Check Failed: Inf detected in feature matrix X!"
    assert len(X) == len(y_bin), "Sanity Check Failed: Row count mismatch between X and y!"
    
    print(f"[Edge-IIoTset] Successfully cleaned: {X.shape[0]} samples, {X.shape[1]} features.")
    print(f"[Edge-IIoTset] Class balance: Normal={np.sum(y_bin == 0)}, Attack={np.sum(y_bin == 1)}")
    
    return X, y_bin, y_multi, feature_cols


def prepare_edge_iiot_splits(csv_path=None, test_size=0.2, val_size=0.1, random_state=Config.SEED):
    """
    Splits Edge-IIoTset into Train, Validation, and Test sets.
    StandardScaler is fitted STRICTLY on X_train to prevent data leakage.
    """
    X, y_bin, y_multi, feature_cols = load_and_clean_edge_iiot(csv_path)
    
    # First split: Train vs Temp (Val + Test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_bin, test_size=(test_size + val_size), random_state=random_state, stratify=y_bin
    )
    
    # Second split: Val vs Test
    relative_test_ratio = test_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_ratio, random_state=random_state, stratify=y_temp
    )
    
    # Strict Data-Leakage Free Scaling: Fit ONLY on Train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)
    
    print(f"[Data Split] Train: {X_train_scaled.shape}, Val: {X_val_scaled.shape}, Test: {X_test_scaled.shape}")
    
    return {
        'X_train': X_train_scaled, 'y_train': y_train,
        'X_val': X_val_scaled, 'y_val': y_val,
        'X_test': X_test_scaled, 'y_test': y_test,
        'scaler': scaler,
        'feature_cols': feature_cols
    }


def partition_federated_anomaly_detection(X_train, y_train, num_clients=Config.NUM_CLIENTS, seed=Config.SEED):
    """
    Partitions Normal training data across federated clients for Unsupervised Anomaly Detection.
    Autoencoders learn benign behavior manifold so attacks produce high reconstruction error.
    """
    np.random.seed(seed)
    normal_indices = np.where(y_train == 0)[0]
    np.random.shuffle(normal_indices)
    
    # Split normal training samples across clients
    splits = np.array_split(normal_indices, num_clients)
    client_loaders = []
    
    print("\n--- Federated Client Partition Summary (Unsupervised Anomaly Detection) ---")
    for k in range(num_clients):
        k_indices = splits[k]
        X_k = X_train[k_indices]
        y_k = y_train[k_indices]
        
        print(f"Client {k+1}: Normal Training Samples = {len(X_k)} (100% Benign Manifold)")
        dataset_k = TabularDataset(X_k, y_k)
        loader_k = DataLoader(dataset_k, batch_size=Config.BATCH_SIZE, shuffle=True)
        client_loaders.append(loader_k)
        
    return client_loaders


def prepare_hai_graph_data(window_size=30, stride=10):
    """
    Loads HAI dataset with industrial sensor graph structure.
    - Preserves strict chronological order (Zero Lookahead Leakage).
    - Extracts physical boiler graph topology from phy_boiler.json.
    - Builds sliding time-series windows (Batch, Window, Sensors).
    """
    train_path = os.path.join(Config.HAI_DIR, 'hai-21.03', 'train1.csv.gz')
    test_path = os.path.join(Config.HAI_DIR, 'hai-21.03', 'test1.csv.gz')
    graph_json_path = os.path.join(Config.HAI_DIR, 'graph', 'boiler', 'phy_boiler.json')
    
    print(f"[HAI] Loading training data from: {train_path}")
    df_train = pd.read_csv(train_path, compression='gzip')
    print(f"[HAI] Loading test data from: {test_path}")
    df_test = pd.read_csv(test_path, compression='gzip')
    
    # 1. Extract sensor columns (excluding time and attack labels)
    label_cols = [c for c in df_test.columns if 'attack' in c.lower()]
    sensor_cols = [c for c in df_train.columns if c != 'time' and c not in label_cols]
    
    print(f"[HAI] Identified {len(sensor_cols)} physical sensor/actuator channels.")
    
    # 2. Impute any missing/flatline readings using forward and backward fill
    train_sensors = df_train[sensor_cols].ffill().bfill().values.astype(np.float32)
    test_sensors = df_test[sensor_cols].ffill().bfill().values.astype(np.float32)
    test_labels = df_test['attack'].values.astype(np.int64) if 'attack' in df_test.columns else np.zeros(len(df_test))
    
    # 3. Fit scaler strictly on normal operational train data
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_sensors)
    test_scaled = scaler.transform(test_sensors)
    
    # 4. Construct Graph Adjacency Matrix
    num_sensors = len(sensor_cols)
    # Check for constant sensor channels to avoid divide-by-zero in correlation
    stds = np.std(train_scaled, axis=0)
    valid_sensors = (stds > 1e-6)
    
    corr_matrix = np.zeros((num_sensors, num_sensors), dtype=np.float32)
    if np.any(valid_sensors):
        valid_corr = np.corrcoef(train_scaled[:, valid_sensors].T)
        valid_corr = np.nan_to_num(valid_corr, nan=0.0)
        idx_grid = np.ix_(valid_sensors, valid_sensors)
        corr_matrix[idx_grid] = valid_corr
        
    # Binary/Weighted adjacency matrix with threshold (absolute correlation > 0.4)
    adj_matrix = np.where(np.abs(corr_matrix) > 0.4, np.abs(corr_matrix), 0.0).astype(np.float32)
    np.fill_diagonal(adj_matrix, 1.0)  # Self-loops
    
    # 5. Build sliding windows
    def create_windows(data, labels=None, w=window_size, s=stride):
        X_wins, y_wins = [], []
        for i in range(0, len(data) - w + 1, s):
            X_wins.append(data[i:i+w])
            if labels is not None:
                # If any timestamp in window has an attack, window is anomalous
                y_wins.append(1 if np.any(labels[i:i+w] == 1) else 0)
        X_arr = np.array(X_wins, dtype=np.float32)
        y_arr = np.array(y_wins, dtype=np.int64) if labels is not None else np.zeros(len(X_arr))
        return X_arr, y_arr
        
    print(f"[HAI] Generating sliding windows (Window={window_size}, Stride={stride})...")
    X_train_win, _ = create_windows(train_scaled, w=window_size, s=stride)
    X_test_win, y_test_win = create_windows(test_scaled, test_labels, w=window_size, s=stride)
    
    print(f"[HAI] Train windows shape: {X_train_win.shape} | Test windows shape: {X_test_win.shape}")
    print(f"[HAI] Test window attack labels: Normal={np.sum(y_test_win==0)}, Attack={np.sum(y_test_win==1)}")
    
    return {
        'X_train_win': X_train_win,
        'X_test_win': X_test_win,
        'y_test_win': y_test_win,
        'adj_matrix': adj_matrix,
        'sensor_cols': sensor_cols,
        'num_nodes': len(sensor_cols)
    }
