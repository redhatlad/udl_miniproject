from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import torch.optim as optim


class ELBOTrainer:
    def __init__(self, model, device, train_loader, test_loader=None, lr=0.001, epochs=50):
        self.device = device
        self.epochs = epochs
        self.model = model.to(device)
        self.lr = lr
        
        self.train_loader = train_loader
        self.test_loader = test_loader
        
        self.standard_criterion = nn.MSELoss() 
        self.eval_loss = nn.MSELoss()

    def _set_trainable_params(self, phase):
        if phase == "feature_extraction":
            for param in self.model.parameters():
                param.requires_grad = True
            return optim.Adam(self.model.parameters(), lr=self.lr)
        
        elif phase == "bayesian":
            # freezing wheights, how to taken from:
            # https://discuss.pytorch.org/t/how-the-pytorch-freeze-network-in-some-layers-only-the-rest-of-the-training/7088
            for name, param in self.model.named_parameters():
                if "M" in name or "log_S" in name or "log_sigma" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
            
            bayesian_params = (list(self.model.M.parameters()) + list(self.model.log_S.parameters()) + [self.model.log_sigma_squared])
            return optim.Adam(bayesian_params, lr=self.lr*5)

    def _elbo_loss(self, target, predictions, feature_vec):
        N, D = target.shape
        
        sigma_squared = torch.exp(self.model.log_sigma_squared)
        s_squared = torch.exp(self.model.log_s_squared)
        M = self.model.M.weight.t()
        S = torch.exp(self.model.log_S.weight.t())
        
        sq_error = (target - predictions) ** 2
        var_term = (feature_vec ** 2) @ S
        expected_log_likelyhood = -0.5 * torch.sum(sq_error + var_term) / sigma_squared
        log_norm = -0.5 * N * D * (torch.log(torch.tensor(2 * torch.pi, device=sigma_squared.device)) + self.model.log_sigma_squared)        
        kl = 0.5 * torch.sum((S + M**2) / s_squared - 1 + self.model.log_s_squared - self.model.log_S.weight.t())
        
        return -(expected_log_likelyhood + log_norm - kl)

    def train_epoch(self, optimizer, is_bayesian=False, verbose=2):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        progress_bar = tqdm(self.train_loader, disable=verbose < 3)
        
        for data, target in progress_bar:
            data, target = data.to(self.device), target.to(self.device)

            optimizer.zero_grad()
            output, feature_vec = self.model(data)
            
            if is_bayesian:
                loss = self._elbo_loss(target, output, feature_vec)
            else:
                loss = self.standard_criterion(output, target)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * data.size(0)
            correct += (output.argmax(dim=1) == target.argmax(dim=1)).sum().item()
            total += target.size(0)

        return running_loss / total, 100 * correct / total

    def evaluate(self, loader):
        self.model.eval()
        loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in loader:
                data = data.to(self.device)
                target = target.to(self.device)

                output, _ = self.model(data)
                loss = self.eval_loss(output, target)

                loss_sum += loss.item() * data.size(0)
                pred = output.argmax(dim=1)
                correct += (pred == target.argmax(dim=1)).sum()
                total += target.size(0)

        avg_loss = loss_sum / total
        accuracy = 100 * correct / total

        return avg_loss, accuracy
    
    def train(self, verbose=2):

        optimizer = self._set_trainable_params("feature_extraction")
        for epoch in range(self.epochs):
            train_loss, train_acc = self.train_epoch(optimizer, is_bayesian=False, verbose=verbose)
            if verbose > 1:
                tqdm.write(f"Epoch {epoch+1}: Loss {train_loss:.4f}, Acc {train_acc:.2f}%")

        optimizer = self._set_trainable_params("bayesian")
        for epoch in range(self.epochs):
            loss, acc = self.train_epoch(optimizer, is_bayesian=True, verbose=verbose)
            if verbose > 1:
                tqdm.write(f"Epoch {epoch+1}: ELBO Loss {loss:.4f}, Acc {acc:.2f}%")

        if self.test_loader:
            test_loss, test_acc = self.evaluate(self.test_loader)
            tqdm.write(f"\nFinal Test Accuracy: {test_acc:.2f}%")
            return train_loss, train_acc, None, None, test_loss, test_acc
        
        return train_loss, train_acc, None, None, test_loss, test_acc