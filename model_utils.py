import torch
import torch.nn as nn

class DiabetesModel(nn.Module):

    def __init__(self, input_size):
        super(DiabetesModel, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 12),
            nn.ReLU(),

            nn.Linear(12, 8),
            nn.ReLU(),

            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

def build_model(input_size):
    return DiabetesModel(input_size)