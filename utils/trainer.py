from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim


class Trainer:
    def __init__(self, model, device, train_loader, loss_fn=nn.CrossEntropyLoss(), task="classification", val_loader=None, test_loader=None, optimizer=None, lr=0.001, epochs=50):
        self.device = device
        self.epochs = epochs # 50 was used in original experiments
        self.task = task

        self.model = model.to(device)
        self.optimizer = optimizer if optimizer else optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = loss_fn

        self.train_loader = train_loader
        self.val_loader = val_loader # if set to None, the models aren't evaluated with a validation set during training
        self.test_loader = test_loader
        

    def train_epoch(self, verbose=2):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        progress_bar = tqdm(self.train_loader, disable=verbose<3)
        # training loop
        for data, target in progress_bar:
            data = data.to(self.device)
            target = target.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item() * data.size(0)
            pred = output.argmax(dim=1)
            if self.task == "regression":
                target = target.argmax(dim=1)
            correct += (pred == target).sum()
            total += target.size(0)


        avg_loss = running_loss / total
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def evaluate(self, loader):
        self.model.eval()
        loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in loader:
                data = data.to(self.device)
                target = target.to(self.device)

                output = self.model(data)
                loss = self.criterion(output, target)

                loss_sum += loss.item() * data.size(0)
                pred = output.argmax(dim=1)

                if self.task == "regression":
                    target = target.argmax(dim=1)
                correct += (pred == target).sum()
                total += target.size(0)

        avg_loss = loss_sum / total
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def train(self, verbose=2):
        """
        verbosity:
        0 = none
        1 = only epochs and final info
        2 = training stats over epochs
        3 = progress during epoch
        """

        epoch_bar = tqdm(range(1, self.epochs + 1), desc="Epochs", disable=verbose<1)

        tqdm.write("Training model")
        for epoch in epoch_bar:
            train_loss, train_acc = self.train_epoch(verbose=verbose)

            if self.val_loader is not None :
                val_loss, val_acc = self.evaluate(self.val_loader)
                if verbose > 1:
                    tqdm.write(f"train_loss: {train_loss:.4f} train_acc: {train_acc:.2f} val_loss: {val_loss:.4f} val_acc: {val_acc:.2f}")
            else:
                val_loss, val_acc = None, None
                if verbose > 1:
                    tqdm.write(f"train_loss: {train_loss:.4f} train_acc: {train_acc:.2f}")

        if self.test_loader is not None:
            test_loss, test_acc = self.evaluate(self.test_loader)
            if verbose > 0:
                tqdm.write(f"\n========Training finished:   Test Loss = {test_loss:.4f}, Test Accuracy = {test_acc:.2f} ===")

        return train_loss, train_acc, val_loss, val_acc, test_loss, test_acc

    def save(self, path):
        torch.save(self.model.state_dict(), path)
