import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset
import numpy as np
import random

class ActiveLearningDataLoader:

    def __init__(self, data_dir, task="classification", noiser=None, initial_train_size=100, batch_size=64, test_batch_size=1000, val_split=0.1, seed=1, small_test=False):
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        self.train_batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.task = task
        self.num_classes = 10
        # https://stackoverflow.com/questions/63342147/how-to-transform-labels-in-pytorch-to-onehot labels to onehot encodings
        if task == "classification":
            self.target_transform_fn = lambda y: y
        else:
            self.target_transform_fn = lambda y: torch.zeros(self.num_classes, dtype=torch.float).scatter_(0, torch.tensor(y), value=1)
            
        # transformations for faster training, taken from Pytorch MNIST example
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        # load training dataset
        full_train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform,target_transform=self.target_transform_fn)
        
        # split into training pool and validation set
        val_size = int(len(full_train_dataset) * val_split)
        pool_size = len(full_train_dataset) - val_size
        pool_dataset, val_dataset = random_split(full_train_dataset, [pool_size, val_size])
        
        # store the base dataset and indices
        self.base_dataset = full_train_dataset
        self.pool_indices = pool_dataset.indices.copy()
        self.train_indices = []
        self.val_indices = val_dataset.indices.copy()
        

        num_classes = 10
        samples_per_class = initial_train_size // num_classes
        selected_per_class = {i: [] for i in range(num_classes)}

        # iterate over pool, add to class until we have enough
        for pool_pos, dataset_idx in enumerate(self.pool_indices):
            label = self.base_dataset.targets[dataset_idx].item()
            if len(selected_per_class[label]) < samples_per_class:
                selected_per_class[label].append(pool_pos)
            
            if all(len(selected_per_class[c]) >= samples_per_class for c in range(num_classes)):
                break
        
        # add chosen indeces to training set and remove them from the pool
        for pos in [item for l in selected_per_class.values() for item in l]:
            self.train_indices.append(self.pool_indices.pop(pos))

        if noiser:
            noiser.add_noise(dataloader=self)
        
        # load test dataset
        test_dataset = datasets.MNIST(data_dir, train=False, transform=transform,target_transform=self.target_transform_fn)
        
        if small_test:
            subset_size = int(len(full_train_dataset) * 0.1)
            test_dataset, _ = random_split(
                full_train_dataset, 
                [subset_size, len(full_train_dataset) - subset_size]
            )
        
        # create initial dataloaders
        self._update_dataloaders()
        self.test_set = DataLoader(
            test_dataset, 
            batch_size=test_batch_size, 
            shuffle=False
        )


    def _one_hot(self, y):
        vec = torch.zeros(self.num_classes)
        vec[y] = 1.0
        return vec
    
    def _update_dataloaders(self):
        # retrievng dataset by indecies: https://discuss.pytorch.org/t/selecting-data-from-dataset-by-indices/55290/3

        self.training_loader = DataLoader(
            Subset(self.base_dataset, self.train_indices),
            batch_size=self.train_batch_size,
            shuffle=True
        )
        
        self.pool_loader = DataLoader(
            Subset(self.base_dataset, self.pool_indices),
            batch_size=self.train_batch_size,
            shuffle=False
        )
        
        self.validation_loader = DataLoader(
            Subset(self.base_dataset, self.val_indices),
            batch_size=self.test_batch_size,
            shuffle=False
        )
    
    def generate_pool(self, num_samples):
        
        pool_subsample_indices = np.random.choice(len(self.pool_indices), size=num_samples, replace=False)
        subsample_dataset_indices = [self.pool_indices[i] for i in pool_subsample_indices]
        
        subsample_loader = DataLoader(
            Subset(self.base_dataset, subsample_dataset_indices),
            batch_size=self.train_batch_size,
            shuffle=False
        )
        
        return subsample_loader, pool_subsample_indices
    
    def update_training_loader(self, pool_subsample_indices, selected_indices):
        # convert subsample indices to pool indices
        pool_indeces = pool_subsample_indices[selected_indices]
        
        # move from pool to training set
        for pos in sorted(pool_indeces, reverse=True):
            self.train_indices.append(self.pool_indices.pop(pos))
        
        self._update_dataloaders()