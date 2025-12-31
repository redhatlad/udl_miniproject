import torch
import torch.nn as nn
import torch.nn.functional as F

class ELBOCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # store log of variances for numerical stability and also to ensure variance is > 0
        self.log_sigma_squared = nn.Parameter(torch.tensor(-2.3)) # sigma^2 = 0.1
        self.log_s_squared = nn.Parameter(torch.tensor(0.0))   # s^2 = 1
        
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, padding=1)   # 32×26×26
        self.conv2 = nn.Conv2d(32, 32, kernel_size=4)             # 32×24×24
        self.dropout1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(4608, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.M = nn.Linear(128, 10)
        self.log_S = nn.Linear(128, 10)
        
        
        nn.init.constant_(self.log_S.weight, -2.3)
        nn.init.constant_(self.log_S.bias, 0.0)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        feature_vector = F.relu(self.fc1(x))
        feature_vector = self.dropout2(feature_vector)
        pred = self.M(feature_vector)
        return pred, feature_vector