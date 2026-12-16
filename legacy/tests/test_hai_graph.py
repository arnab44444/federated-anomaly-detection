import sys
sys.path.append('.')
import torch
import numpy as np
from src.config import Config
from src.preprocessing import prepare_hai_graph_data
from src.models import SpatioTemporalGraphAE

def normalize_adjacency(adj):
    """Computes symmetric normalized adjacency: D^{-1/2} * A * D^{-1/2}"""
    adj = adj + np.eye(adj.shape[0])  # Add self-loops
    degrees = np.array(adj.sum(1))
    deg_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
    deg_matrix_inv_sqrt = np.diag(deg_inv_sqrt)
    norm_adj = deg_matrix_inv_sqrt.dot(adj).dot(deg_matrix_inv_sqrt)
    return torch.tensor(norm_adj, dtype=torch.float32)

def run_test():
    print('Testing Spatio-Temporal Graph Autoencoder on device:', Config.DEVICE)
    hai_data = prepare_hai_graph_data(window_size=30, stride=30)
    
    num_nodes = hai_data['adj_matrix'].shape[0]
    norm_adj = normalize_adjacency(hai_data['adj_matrix']).to(Config.DEVICE)
    
    # Initialize Spatio-Temporal Graph AE
    model = SpatioTemporalGraphAE(
        num_nodes=num_nodes,
        node_in_dim=1,
        gcn_out_dim=16,
        gru_hidden_dim=32
    ).to(Config.DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()
    
    # Test on a small batch of sliding windows
    batch_X = torch.tensor(hai_data['X_train_win'][:32], dtype=torch.float32).to(Config.DEVICE)
    print(f'Input Batch Shape: {batch_X.shape} (Batch, Time, Nodes)')
    
    model.train()
    optimizer.zero_grad()
    reconstruction = model(batch_X, norm_adj)
    print(f'Reconstruction Shape: {reconstruction.shape}')
    
    loss = criterion(reconstruction, batch_X)
    loss.backward()
    optimizer.step()
    print(f'Train Step Successful! Initial Loss: {loss.item():.4f}')
    
    # Test Explainability / Root-Cause Localization
    model.eval()
    total_err, node_errors = model.compute_node_reconstruction_error(batch_X, norm_adj)
    print(f'Total Sequence Error shape: {total_err.shape}')
    print(f'Node-level Error shape (For XAI Root-Cause): {node_errors.shape}')
    
    top_culprit_node = torch.argmax(node_errors[0]).item()
    print(f'Sample 0 Root-Cause Sensor Index: {top_culprit_node} ({hai_data["sensor_cols"][top_culprit_node]}) with error {node_errors[0, top_culprit_node].item():.4f}')
    print('\nSpatio-Temporal Graph Anomaly Detection test PASSED!')

if __name__ == '__main__':
    run_test()
