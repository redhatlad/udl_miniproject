import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, padding=1)   #32×26×26
        self.conv2 = nn.Conv2d(32, 32, kernel_size=4)  #32×24×24
        self.dropout1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(4608, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)
        

    def forward(self, x, get_feature_vector=False):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        if get_feature_vector:
            return x
        x = self.dropout2(x)
        x = self.fc2(x)

        return x # https://discuss.pytorch.org/t/softmax-before-or-after-loss-calculation/187537 Softmax is appliead internally in Cross Entropy loss
