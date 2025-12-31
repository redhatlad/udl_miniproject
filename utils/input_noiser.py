import torch
import numpy as np
import random
from torchvision import transforms
from torchvision.transforms import functional as TF

class InputNoiser:
    """Replaces a percentage of the training pool with noisy examples:
    - random
    - overlay_images
    - augmentation
    - all (splits across the three methods)
    """

    def __init__(self, noising_method, percentage_noisy, seed=1):
        self.noising_method = noising_method
        self.percentage_noisy = percentage_noisy
        self.noised_indices = {
            "random": set(),
            "overlay_images": set(),
            "augmentation": set()
        }

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def add_noise(self, dataloader):

        base_dataset = dataloader.base_dataset
        pool_indices = dataloader.pool_indices

        num_to_noise = int(len(pool_indices) * self.percentage_noisy)
        pool_positions = np.random.choice(len(pool_indices), size=num_to_noise, replace=False)
        selected_base_indices = [pool_indices[i] for i in pool_positions]

        if self.noising_method == "all":
            self._apply_all_methods(base_dataset, selected_base_indices)

        elif self.noising_method == "random":
            self._random(base_dataset, selected_base_indices)
            self.noised_indices["random"].update(selected_base_indices)

        elif self.noising_method == "overlay_images":
            self._overlay_images(base_dataset, selected_base_indices)
            self.noised_indices["overlay_images"].update(selected_base_indices)

        elif self.noising_method == "augmentation":
            self._augmentation(base_dataset, selected_base_indices)
            self.noised_indices["augmentation"].update(selected_base_indices)

        else:
            raise ValueError("Invalid noising method")

        return dataloader

    def count_noised_training_examples(self, train_indices):

        return { method: sum(idx in indices for idx in train_indices) for method, indices in self.noised_indices.items()}


    def _random(self, dataset, indices):
        for idx in indices:
            noise = torch.randn_like(dataset.data[idx].float())
            dataset.data[idx] = noise.clamp(0, 255).byte()

    def _overlay_images(self, dataset, indices):

        class_to_indices = {c: torch.where(dataset.targets == c)[0] for c in range(10)}

        for idx in indices:
            overlay_images = []

            for c in range(10):
                class_indices = class_to_indices[c]
                random_pos = torch.randint(len(class_indices), (1,))
                chosen_index = class_indices[random_pos].item()
                overlay_images.append(dataset.data[chosen_index].float())

            overlay_image = torch.stack(overlay_images).mean(dim=0)
            dataset.data[idx] = overlay_image.clamp(0, 255).byte()

    def _augmentation(self, dataset, indices):
        for idx in indices:
            img = dataset.data[idx]
            pil_img = transforms.ToPILImage()(img)

            angle = random.randint(30, 60)
            if random.randint(0, 1) == 1:
                angle = -angle

            rotated = TF.rotate(pil_img, angle)
            dataset.data[idx] = transforms.ToTensor()(rotated).mul(255).byte()

    def _apply_all_methods(self, dataset, indices):

        random.shuffle(indices)
        splits = np.array_split(indices, 3)

        random_indices = splits[0].tolist()
        overlay_indices = splits[1].tolist()
        augmentation_indices = splits[2].tolist()

        if random_indices:
            self._random(dataset, random_indices)
            self.noised_indices["random"].update(random_indices)

        if overlay_indices:
            self._overlay_images(dataset, overlay_indices)
            self.noised_indices["overlay_images"].update(overlay_indices)

        if augmentation_indices:
            self._augmentation(dataset, augmentation_indices)
            self.noised_indices["augmentation"].update(augmentation_indices)
