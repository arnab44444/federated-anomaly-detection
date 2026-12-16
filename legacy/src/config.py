import os
import torch

class Config:
    # Random seed for full reproducibility
    SEED = 42
    
    # Compute Device (NVIDIA RTX 3060 CUDA)
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # Directories
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    EDGE_IIOT_DIR = os.path.join(DATA_DIR, 'edge_iiotset', 'Selected dataset for ML and DL')
    HAI_DIR = os.path.join(DATA_DIR, 'hai', 'hai-master')
    OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
    
    # Edge-IIoTset Settings
    EDGE_CSV_PATH = os.path.join(EDGE_IIOT_DIR, 'ML-EdgeIIoT-dataset.csv')
    NUM_CLIENTS = 5
    DIRICHLET_ALPHA = 0.5  # Non-IID parameter
    
    # Federated Hyperparameters
    FL_ROUNDS = 10
    LOCAL_EPOCHS = 3
    BATCH_SIZE = 128
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5
    FEDPROX_MU = 0.01  # Proximal regularization term
    
    # Anomaly Detection Evaluation
    ANOMALY_THRESHOLD_PERCENTILE = 98.0  # Threshold on validation normal reconstruction error
