import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


class FullDataLoader:
    def __init__(self,data_dir, train_fraction = 1, batch_size=64, test_batch_size=1000, val_split=0.1, seed=1, small_test=False):
        torch.manual_seed(seed)

        # normalisations from PyTorch example
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        full_train_dataset = datasets.MNIST( data_dir, train=True, download=True, transform=transform)

        subset_size = int(len(full_train_dataset) * train_fraction)
        subset_dataset, _ = random_split( full_train_dataset, [subset_size, len(full_train_dataset) - subset_size])
        val_size = int(len(subset_dataset) * val_split)
        train_size = len(subset_dataset) - val_size
        train_dataset, val_dataset = random_split( subset_dataset, [train_size, val_size])

        test_dataset = datasets.MNIST(
            data_dir,
            train=False,
            transform=transform
        )

        if small_test:
            subset_size = int(len(full_train_dataset) * 0.1)
            test_dataset, _ = random_split( full_train_dataset, [subset_size, len(full_train_dataset) - subset_size])

        self.training_loader = DataLoader(train_dataset)
        self.validation_loader = DataLoader(val_dataset)
        self.test_set = DataLoader(test_dataset)
