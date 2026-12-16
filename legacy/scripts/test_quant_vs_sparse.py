import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import copy
import torch
from torch.utils.data import DataLoader
from src.config import Config
from src.preprocessing import prepare_edge_iiot_splits, partition_federated_anomaly_detection, TabularDataset
from src.models import TabularAutoencoder
from src.federated import FederatedClient, FederatedServer, quantize_weights_8bit, compress_weights_topk

edge_splits = prepare_edge_iiot_splits()
X_train = edge_splits['X_train']
y_train = edge_splits['y_train']
X_val = edge_splits['X_val']
y_val = edge_splits['y_val']
X_test = edge_splits['X_test']
y_test = edge_splits['y_test']

client_loaders = partition_federated_anomaly_detection(X_train, y_train, num_clients=5)
val_loader = DataLoader(TabularDataset(X_val, y_val), batch_size=Config.BATCH_SIZE, shuffle=False)
test_loader = DataLoader(TabularDataset(X_test, y_test), batch_size=Config.BATCH_SIZE, shuffle=False)

input_dim = X_train.shape[1]
model_fn = lambda: TabularAutoencoder(input_dim=input_dim, latent_dim=32, hidden_dims=[128, 64])

def test_quantization():
    global_model = model_fn().to(Config.DEVICE)
    server = FederatedServer(global_model, test_loader, val_loader, device=Config.DEVICE)
    clients = [FederatedClient(cid, ldr, model_fn, device=Config.DEVICE) for cid, ldr in enumerate(client_loaders)]
    
    for r in range(3):
        c_weights = []
        c_samples = []
        for client in clients:
            w, _ = client.train_epoch(server.global_model.state_dict(), epochs=1, lr=1e-3, mu=0.01)
            # 8-bit Quantization (75% bandwidth reduction)
            w_q = quantize_weights_8bit(w)
            c_weights.append(w_q)
            c_samples.append(client.num_samples)
        server.aggregate(c_weights, c_samples, method='fedavg')
        
    metrics = server.evaluate()
    print(f"8-bit Quantized FL AUC-ROC: {metrics['auc_roc']:.4f} | F1: {metrics['f1_score']:.4f}")
    return metrics

def test_mild_sparsification():
    global_model = model_fn().to(Config.DEVICE)
    server = FederatedServer(global_model, test_loader, val_loader, device=Config.DEVICE)
    clients = [FederatedClient(cid, ldr, model_fn, device=Config.DEVICE) for cid, ldr in enumerate(client_loaders)]
    
    for r in range(3):
        c_weights = []
        c_samples = []
        for client in clients:
            w, _ = client.train_epoch(server.global_model.state_dict(), epochs=1, lr=1e-3, mu=0.01)
            # 50% Top-k Sparsification
            w_s = compress_weights_topk(w, sparsity_ratio=0.5)
            c_weights.append(w_s)
            c_samples.append(client.num_samples)
        server.aggregate(c_weights, c_samples, method='fedavg')
        
    metrics = server.evaluate()
    print(f"50% Sparsified FL AUC-ROC: {metrics['auc_roc']:.4f} | F1: {metrics['f1_score']:.4f}")
    return metrics

test_quantization()
test_mild_sparsification()
