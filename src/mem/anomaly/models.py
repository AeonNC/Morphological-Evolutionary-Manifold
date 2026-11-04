import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import numpy as np

class AnomalyDetector:
    """
    High-level interface for anomaly detection.
    """
    def __init__(self, config_path: str = "configs/base.yaml"):
        self.config_path = config_path
        # Initialize a basic DeepSVDD model
        self.model = DeepSVDD(input_dim=128)
        self.trainer = SVDDTrainer(self.model)
        # Mock center for smoke run
        self.trainer.center = torch.randn(128)

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Generates anomaly scores for embeddings.
        """
        x = torch.from_numpy(embeddings).float()
        scores = self.trainer.compute_anomaly_score(x)
        return scores.detach().numpy()

class DeepSVDD(nn.Module):

    """
    Deep Support Vector Data Description (Deep SVDD).
    Learns a mapping that maps 'normal' data into a minimum volume hypersphere.
    """
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        return self.encoder(x)

class SVDDTrainer:
    """
    Trainer for Deep SVDD.
    """
    def __init__(self, model: DeepSVDD, lr: float = 1e-3):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.center = None

    def init_center(self, train_loader):
        """
        Initialize the hypersphere center as the mean of the embeddings of the training set.
        """
        self.model.eval()
        embeddings = []
        with torch.no_grad():
            for batch in train_loader:
                x = batch[0] # Assuming (data, label)
                embeddings.append(self.model(x))

        all_embeddings = torch.cat(embeddings, dim=0)
        self.center = all_embeddings.mean(dim=0)
        print(f"Hypersphere center initialized.")

    def train_step(self, x):
        self.model.train()
        self.optimizer.zero_grad()

        embeddings = self.model(x)
        # SVDD Loss: Mean squared distance to center
        loss = torch.mean(torch.sum((embeddings - self.center)**2, dim=1))

        loss.backward()
        self.optimizer.step()
        return loss.item()

    def compute_anomaly_score(self, x):
        self.model.eval()
        with torch.no_grad():
            embeddings = self.model(x)
            # Distance to center is the anomaly score
            return torch.sum((embeddings - self.center)**2, dim=1)
