import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

from src.config import Config

class FederatedClient:
    """Represents an Edge / Industrial IoT client node in Federated Learning."""
    def __init__(self, client_id, dataloader, model_fn, device=Config.DEVICE):
        self.client_id = client_id
        self.dataloader = dataloader
        self.device = device
        self.model = model_fn().to(device)
        self.num_samples = len(dataloader.dataset)

    def train_epoch(self, global_model_weights, epochs=Config.LOCAL_EPOCHS, lr=Config.LEARNING_RATE, mu=0.0):
        """
        Local client training with optional FedProx proximal regularization.
        mu > 0 activates FedProx: Loss = MSE + (mu/2) * ||w - w_global||^2
        """
        # Load global model weights into local model
        self.model.load_state_dict(copy.deepcopy(global_model_weights))
        self.model.train()
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=Config.WEIGHT_DECAY)
        criterion = nn.MSELoss()
        
        # Convert global weights to tensors for proximal term
        global_params = [p.clone().detach() for p in self.model.parameters()]
        
        epoch_losses = []
        for epoch in range(epochs):
            batch_losses = []
            for batch_X, _ in self.dataloader:
                batch_X = batch_X.to(self.device)
                
                optimizer.zero_grad()
                reconstruction = self.model(batch_X)
                loss = criterion(reconstruction, batch_X)
                
                # FedProx Proximal Regularization Term
                if mu > 0.0:
                    proximal_term = 0.0
                    for w, w_t in zip(self.model.parameters(), global_params):
                        proximal_term += torch.sum((w - w_t) ** 2)
                    loss += (mu / 2.0) * proximal_term
                    
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                batch_losses.append(loss.item())
            epoch_losses.append(np.mean(batch_losses))
            
        return copy.deepcopy(self.model.state_dict()), np.mean(epoch_losses)


def compress_weights_topk(weights_dict, sparsity_ratio=0.8):
    """
    Top-k Sparsification for communication-efficient Federated Learning.
    Zeros out the lowest (sparsity_ratio * 100)% magnitude parameters.
    Reduces network transmission volume by sparsity_ratio while preserving key structural weights.
    """
    compressed = copy.deepcopy(weights_dict)
    with torch.no_grad():
        for key, tensor in compressed.items():
            if tensor.is_floating_point() and tensor.numel() > 10:
                k = max(1, int(tensor.numel() * (1.0 - sparsity_ratio)))
                # Find threshold
                flat = tensor.abs().flatten()
                threshold, _ = torch.kthvalue(flat, flat.numel() - k + 1)
                mask = tensor.abs() >= threshold
                compressed[key] = tensor * mask
    return compressed


def quantize_weights_8bit(weights_dict):
    """
    8-bit Min-Max Uniform Quantization.
    Compresses 32-bit floats into 8-bit integers + scale/zero-point metadata.
    Reduces memory and network footprint by 75%.
    """
    quantized_dict = {}
    with torch.no_grad():
        for key, tensor in weights_dict.items():
            if tensor.is_floating_point():
                min_val = tensor.min()
                max_val = tensor.max()
                scale = (max_val - min_val) / 255.0 if (max_val - min_val) > 1e-8 else torch.tensor(1.0)
                q_tensor = torch.clamp(torch.round((tensor - min_val) / scale), 0, 255).to(torch.uint8)
                # Dequantize back to float for simulation
                deq_tensor = (q_tensor.to(torch.float32) * scale) + min_val
                quantized_dict[key] = deq_tensor
            else:
                quantized_dict[key] = tensor
    return quantized_dict


class FederatedServer:
    """Central Aggregation Server orchestrating Federated Rounds."""
    def __init__(self, global_model, test_loader, val_loader=None, device=Config.DEVICE):
        self.global_model = global_model.to(device)
        self.test_loader = test_loader
        self.val_loader = val_loader
        self.device = device
        self.history = []

    def aggregate(self, client_weights, client_sample_sizes, method='fedavg', beta=0.2, byzantine_max=1):
        """
        Flexible Federated Aggregator supporting:
        1. 'fedavg': Mathematically exact sample-weighted averaging: sum (n_k / N) * w_k
        2. 'trimmed_mean': Coordinate-wise trimmed mean (robust against Byzantine poisoning)
        3. 'krum': Blanchard et al. geometric distance-based Byzantine resilient selection
        4. 'median': Coordinate-wise median aggregation
        """
        K = len(client_weights)
        if K == 1:
            self.global_model.load_state_dict(client_weights[0])
            return copy.deepcopy(client_weights[0])

        keys = list(client_weights[0].keys())

        # -------------------------------------------------------------
        # 1. Standard Weighted Federated Averaging (FedAvg)
        # -------------------------------------------------------------
        if method == 'fedavg':
            total_samples = sum(client_sample_sizes)
            averaged_weights = copy.deepcopy(client_weights[0])
            for key in keys:
                if averaged_weights[key].is_floating_point():
                    averaged_weights[key] = torch.zeros_like(averaged_weights[key], dtype=torch.float32)
            for w_k, n_k in zip(client_weights, client_sample_sizes):
                weight_factor = float(n_k) / float(total_samples)
                for key in keys:
                    if averaged_weights[key].is_floating_point():
                        averaged_weights[key] += w_k[key].to(self.device) * weight_factor
                    else:
                        averaged_weights[key] = w_k[key].to(self.device)
            self.global_model.load_state_dict(averaged_weights)
            return copy.deepcopy(averaged_weights)

        # -------------------------------------------------------------
        # 2. Trimmed Mean Aggregation (Byzantine Robust)
        # -------------------------------------------------------------
        elif method == 'trimmed_mean':
            m = max(1, int(K * beta))
            if 2 * m >= K:
                m = max(1, (K - 1) // 2)
            
            aggregated_weights = copy.deepcopy(client_weights[0])
            with torch.no_grad():
                for key in keys:
                    if aggregated_weights[key].is_floating_point():
                        stacked = torch.stack([w[key].to(self.device).float() for w in client_weights], dim=0) # (K, ...)
                        sorted_tensors, _ = torch.sort(stacked, dim=0)
                        trimmed = sorted_tensors[m : K - m]
                        aggregated_weights[key] = torch.mean(trimmed, dim=0)
                    else:
                        aggregated_weights[key] = client_weights[0][key].to(self.device)
            self.global_model.load_state_dict(aggregated_weights)
            return copy.deepcopy(aggregated_weights)

        # -------------------------------------------------------------
        # 3. Krum Aggregation (Blanchard et al., NeurIPS 2017)
        # -------------------------------------------------------------
        elif method == 'krum':
            # Flatten each client's floating-point parameters into a single 1D vector
            vectors = []
            for w in client_weights:
                flat_parts = [w[k].to(self.device).float().flatten() for k in keys if w[k].is_floating_point()]
                vectors.append(torch.cat(flat_parts))
            
            # Compute pairwise Euclidean distances
            dist_matrix = torch.zeros((K, K), device=self.device)
            for i in range(K):
                for j in range(i + 1, K):
                    d = torch.sum((vectors[i] - vectors[j]) ** 2)
                    dist_matrix[i, j] = d
                    dist_matrix[j, i] = d
            
            # For each client, sum closest (K - byzantine_max - 2) distances
            closest_count = max(1, K - byzantine_max - 2)
            scores = []
            for i in range(K):
                sorted_dists, _ = torch.sort(dist_matrix[i])
                # Skip self-distance at index 0
                score = torch.sum(sorted_dists[1 : 1 + closest_count])
                scores.append(score.item())
            
            best_client_idx = int(np.argmin(scores))
            selected_weights = copy.deepcopy(client_weights[best_client_idx])
            self.global_model.load_state_dict(selected_weights)
            return copy.deepcopy(selected_weights)

        # -------------------------------------------------------------
        # 4. Coordinate-wise Median
        # -------------------------------------------------------------
        elif method == 'median':
            aggregated_weights = copy.deepcopy(client_weights[0])
            with torch.no_grad():
                for key in keys:
                    if aggregated_weights[key].is_floating_point():
                        stacked = torch.stack([w[key].to(self.device).float() for w in client_weights], dim=0)
                        aggregated_weights[key] = torch.median(stacked, dim=0).values
                    else:
                        aggregated_weights[key] = client_weights[0][key].to(self.device)
            self.global_model.load_state_dict(aggregated_weights)
            return copy.deepcopy(aggregated_weights)

        else:
            raise ValueError(f"Unknown aggregation method: {method}")

    def evaluate(self, threshold_percentile=Config.ANOMALY_THRESHOLD_PERCENTILE):
        """
        Evaluates the global model for Anomaly Detection.
        Determines reconstruction error threshold from normal validation data (Zero Leakage),
        then computes test Accuracy, Precision, Recall, F1, and AUC-ROC.
        """
        self.global_model.eval()
        
        # 1. Determine Threshold from Validation Normal samples
        val_errors = []
        if self.val_loader is not None:
            with torch.no_grad():
                for batch_X, batch_y in self.val_loader:
                    batch_X = batch_X.to(self.device)
                    # Filter only normal samples for threshold setting
                    normal_mask = (batch_y.squeeze() == 0)
                    if torch.sum(normal_mask) > 0:
                        norm_X = batch_X[normal_mask]
                        rec = self.global_model(norm_X)
                        err = torch.mean((norm_X - rec) ** 2, dim=1).cpu().numpy()
                        val_errors.extend(err)
                        
        if len(val_errors) > 0:
            threshold = np.percentile(val_errors, threshold_percentile)
        else:
            threshold = 0.5  # Fallback
            
        # 2. Test Evaluation
        test_errors = []
        test_labels = []
        with torch.no_grad():
            for batch_X, batch_y in self.test_loader:
                batch_X = batch_X.to(self.device)
                rec = self.global_model(batch_X)
                err = torch.mean((batch_X - rec) ** 2, dim=1).cpu().numpy()
                test_errors.extend(err)
                test_labels.extend(batch_y.squeeze().numpy())
                
        test_errors = np.array(test_errors)
        test_labels = np.array(test_labels)
        
        # Binary prediction: Error > Threshold => Attack (1)
        preds = (test_errors > threshold).astype(int)
        
        acc = accuracy_score(test_labels, preds)
        prec = precision_score(test_labels, preds, zero_division=0)
        rec = recall_score(test_labels, preds, zero_division=0)
        f1 = f1_score(test_labels, preds, zero_division=0)
        
        try:
            auc = roc_auc_score(test_labels, test_errors)
            pr_auc = average_precision_score(test_labels, test_errors)
        except Exception:
            auc = 0.5
            pr_auc = 0.5
            
        metrics = {
            'threshold': float(threshold),
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1_score': float(f1),
            'auc_roc': float(auc),
            'pr_auc': float(pr_auc)
        }
        return metrics
