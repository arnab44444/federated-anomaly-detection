import sys
sys.path.append('.')
import torch
from src.config import Config
from src.preprocessing import prepare_edge_iiot_splits, partition_federated_anomaly_detection, TabularDataset
from src.models import TabularAutoencoder
from src.federated import FederatedClient, FederatedServer
from torch.utils.data import DataLoader

def run_test():
    print('Testing on device:', Config.DEVICE)
    splits = prepare_edge_iiot_splits()
    client_loaders = partition_federated_anomaly_detection(splits['X_train'], splits['y_train'])

    val_loader = DataLoader(TabularDataset(splits['X_val'], splits['y_val']), batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TabularDataset(splits['X_test'], splits['y_test']), batch_size=Config.BATCH_SIZE, shuffle=False)

    input_dim = splits['X_train'].shape[1]
    global_model = TabularAutoencoder(input_dim=input_dim)
    server = FederatedServer(global_model, test_loader, val_loader)

    clients = [
        FederatedClient(k+1, loader, lambda: TabularAutoencoder(input_dim=input_dim))
        for k, loader in enumerate(client_loaders)
    ]

    print('\nStarting Quick 2-Round Federated Test...')
    global_weights = global_model.state_dict()
    for round_idx in range(1, 3):
        client_weights = []
        client_samples = []
        for client in clients:
            w_k, loss_k = client.train_epoch(global_weights, epochs=1, lr=1e-3, mu=0.01)
            client_weights.append(w_k)
            client_samples.append(client.num_samples)
        
        global_weights = server.aggregate(client_weights, client_samples)
        metrics = server.evaluate()
        print(f"Round {round_idx} Complete: Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, AUC={metrics['auc_roc']:.4f}")

    print('\nFederated engine test PASSED!')

if __name__ == '__main__':
    run_test()
