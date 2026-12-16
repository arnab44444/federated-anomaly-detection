import torch
import torch.nn as nn
import torch.nn.functional as F

class TabularAutoencoder(nn.Module):
    """
    Deep Autoencoder for IIoT tabular anomaly detection.
    Trained on normal traffic to reconstruct benign patterns.
    High reconstruction error on test samples indicates anomalous / attack traffic.
    """
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128, 64], dropout_rate=0.1):
        super(TabularAutoencoder, self).__init__()
        
        # Build Encoder
        encoder_layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout_rate)
            ])
            in_dim = h_dim
        encoder_layers.append(nn.Linear(in_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Build Decoder
        decoder_layers = []
        in_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(dropout_rate)
            ])
            in_dim = h_dim
        decoder_layers.append(nn.Linear(in_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction

    def compute_anomaly_score(self, x):
        """Computes sample-wise Mean Squared Reconstruction Error."""
        with torch.no_grad():
            x_rec = self.forward(x)
            mse = torch.mean((x - x_rec) ** 2, dim=1)
        return mse


class GraphConvolutionLayer(nn.Module):
    """
    Graph Convolutional Network (GCN) layer for spatial sensor relationships.
    Z = D^{-1/2} * A * D^{-1/2} * X * W
    """
    def __init__(self, in_features, out_features):
        super(GraphConvolutionLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x, norm_adj):
        # x: (Batch, Num_Nodes, In_Features)
        # norm_adj: (Num_Nodes, Num_Nodes)
        # Spatial message passing across nodes
        ax = torch.matmul(norm_adj, x) # (Batch, Num_Nodes, In_Features)
        out = self.linear(ax) + self.bias
        return out


class SpatioTemporalGraphAE(nn.Module):
    """
    Novelty Model: Spatio-Temporal Graph Autoencoder (ST-GAE).
    Captures physical sensor topology (Spatial GCN) and continuous dynamics (Temporal GRU).
    Supports Dynamic Adaptive Graph Learning (Self-learning inter-sensor correlations)
    as well as prior physical blueprint integration.
    Outputs node-level reconstruction error to provide Root-Cause Localization / Explainability.
    """
    def __init__(self, num_nodes, node_in_dim=1, gcn_out_dim=32, gru_hidden_dim=64, num_gru_layers=1, 
                 use_adaptive=True, emb_dim=16):
        super(SpatioTemporalGraphAE, self).__init__()
        self.num_nodes = num_nodes
        self.gcn_out_dim = gcn_out_dim
        self.use_adaptive = use_adaptive
        
        # Dynamic Adaptive Graph Embeddings (Self-learning sensor correlation)
        if use_adaptive:
            self.node_emb1 = nn.Parameter(torch.randn(num_nodes, emb_dim))
            self.node_emb2 = nn.Parameter(torch.randn(num_nodes, emb_dim))
            self.alpha = nn.Parameter(torch.tensor(0.5))  # Balance weight between prior and dynamic
        
        # 1. Spatial Feature Extractor (GCN)
        self.spatial_gcn = GraphConvolutionLayer(node_in_dim, gcn_out_dim)
        
        # 2. Temporal Sequence Encoder (GRU)
        self.temporal_gru = nn.GRU(
            input_size=num_nodes * gcn_out_dim,
            hidden_size=gru_hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True
        )
        
        # 3. Temporal Decoder (Expands back to sequence)
        self.decoder_linear = nn.Linear(gru_hidden_dim, num_nodes * gcn_out_dim)
        
        # 4. Reconstruction Projection back to original sensor values
        self.recon_proj = nn.Linear(gcn_out_dim, node_in_dim)

    def get_effective_adj(self, norm_adj=None):
        """Computes the effective adjacency matrix, combining prior graph with learned dynamic graph."""
        if not self.use_adaptive:
            return norm_adj
        
        # A_adaptive = Softmax(ReLU(E1 * E2^T))
        dyn_adj = F.softmax(F.relu(torch.mm(self.node_emb1, self.node_emb2.t())), dim=-1)
        
        if norm_adj is None:
            return dyn_adj
        
        # Convex combination of prior physical graph and dynamic learned graph
        alpha_val = torch.sigmoid(self.alpha)
        eff_adj = alpha_val * norm_adj + (1.0 - alpha_val) * dyn_adj
        return eff_adj

    def forward(self, x_seq, norm_adj=None):
        # x_seq: (Batch, Time, Num_Nodes)
        B, T, N = x_seq.shape
        x_reshaped = x_seq.unsqueeze(-1)  # (Batch, Time, Num_Nodes, 1)
        
        # Compute effective adjacency matrix (prior + adaptive)
        eff_adj = self.get_effective_adj(norm_adj)
        
        # Spatial encoding across each timestep
        spatial_feats = []
        for t in range(T):
            xt = x_reshaped[:, t, :, :] # (Batch, Num_Nodes, 1)
            zt = F.relu(self.spatial_gcn(xt, eff_adj)) # (Batch, Num_Nodes, gcn_out_dim)
            spatial_feats.append(zt.view(B, N * self.gcn_out_dim))
            
        spatial_seq = torch.stack(spatial_feats, dim=1) # (Batch, Time, N * gcn_out_dim)
        
        # Temporal encoding via GRU
        gru_out, _ = self.temporal_gru(spatial_seq) # (Batch, Time, gru_hidden_dim)
        
        # Decoding and reconstruction
        dec = F.relu(self.decoder_linear(gru_out)) # (Batch, Time, N * gcn_out_dim)
        dec = dec.view(B, T, N, self.gcn_out_dim)
        reconstruction = self.recon_proj(dec).squeeze(-1) # (Batch, Time, Num_Nodes)
        
        return reconstruction

    def compute_node_reconstruction_error(self, x_seq, norm_adj=None):
        """
        Computes Mean Squared Error per sensor node.
        Returns:
            total_error: (Batch,) overall sequence anomaly score
            node_errors: (Batch, Num_Nodes) error per sensor for Root Cause Analysis
        """
        with torch.no_grad():
            x_rec = self.forward(x_seq, norm_adj)
            # Squared error per node across time
            node_errors = torch.mean((x_seq - x_rec) ** 2, dim=1) # (Batch, Num_Nodes)
            total_error = torch.mean(node_errors, dim=1) # (Batch,)
        return total_error, node_errors


class AdaptiveSpatioTemporalGraphAE(SpatioTemporalGraphAE):
    """Alias for clear semantic identification in publications."""
    def __init__(self, num_nodes, node_in_dim=1, gcn_out_dim=32, gru_hidden_dim=64, num_gru_layers=1, emb_dim=16):
        super(AdaptiveSpatioTemporalGraphAE, self).__init__(
            num_nodes=num_nodes,
            node_in_dim=node_in_dim,
            gcn_out_dim=gcn_out_dim,
            gru_hidden_dim=gru_hidden_dim,
            num_gru_layers=num_gru_layers,
            use_adaptive=True,
            emb_dim=emb_dim
        )
