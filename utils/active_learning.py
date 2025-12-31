import json
from datetime import datetime
import os
import math
from tqdm import tqdm
import shutil

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import numpy as np

from utils.al_dataloader import ActiveLearningDataLoader
from utils.trainer import Trainer
from utils.elbo_trainer import ELBOTrainer
from utils.acquisition_function import acquisition_function, analytic_inference_acquisition, mfvi_inference_acquisition
from models.cnn import CNN
from models.elbo_cnn import ELBOCNN

def spec_to_name(sampling_method, stochastic, noiser):
    stochastic_str = "_stochastic" if stochastic else ""
    noising_name = f"_{noiser.noising_method}_{str(round(100*noiser.percentage_noisy))}" if noiser else ""
    return sampling_method+stochastic_str+noising_name

def active_learning_loop( 
    data_dir="../data", 
    device="mps" if torch.mps.is_available() else "cpu", 
    initial_train_size=20, 
    target_train_size=1000,
    acquisition_batch_size=2000,
    add_per_iteration=10,
    epochs_per_round=50,
    method="bald",
    stochastic=True,
    dropout_iterations=50,
    visualise_new=False,
    noiser=None
):
    

    save_dir = "logs"
    training_name = spec_to_name(method, stochastic, noiser)

    progress_images_path = f"{save_dir}/chosen_images/{training_name}"
    logs_path = f"{save_dir}/{training_name}.json"
    if os.path.exists(progress_images_path):
        shutil.rmtree(progress_images_path)
    os.makedirs(progress_images_path)

    # initial data
    al_data = ActiveLearningDataLoader(
        data_dir=data_dir,
        initial_train_size=initial_train_size,
        noiser=noiser,
        task="regression" if method in ["analytic_inference","MFVI"] else "classification"
    )

    # empty the logs
    with open(logs_path, "w") as f:
            json.dump([], f, indent=4)
    current_train_size = len(al_data.train_indices)
    round_id = 0

    num_rounds = math.ceil((target_train_size - current_train_size)/add_per_iteration)

    for round_id in tqdm(range(num_rounds), desc="Active Learning Progress"):

        round_id += 1
        current_train_size = len(al_data.train_indices)

        model = CNN() if method != "MFVI" else ELBOCNN()

        if stochastic:
            weight_decay = 2.5 / float(current_train_size)

            optimizer = torch.optim.Adam([
                {'params': model.conv1.parameters(), 'weight_decay': 0.0},
                {'params': model.conv2.parameters(), 'weight_decay': 0.0},
                {'params': model.fc1.parameters(), 'weight_decay': weight_decay},
                {'params': model.fc2.parameters(), 'weight_decay': 0.0},
            ], lr=0.001)
        else:
            optimizer = None

        if method != "MFVI":
            trainer = Trainer(
                model=model,
                device=device,
                loss_fn=nn.MSELoss() if method in ["analytic_inference"] else nn.CrossEntropyLoss(),
                task="regression" if method in ["analytic_inference"] else "classification",
                train_loader=al_data.training_loader,
                val_loader=None, #al_data.validation_loader, DONT NEED VALIDATIONS FOR LATER EXPERIMENTS
                test_loader=al_data.test_set,
                optimizer=optimizer,
                epochs=epochs_per_round,
            )
        else:
            trainer = ELBOTrainer(
                model=model,
                device=device,
                train_loader=al_data.training_loader,
                test_loader=al_data.test_set,
                epochs=epochs_per_round,
            )

        # train
        train_loss, train_acc, val_loss, val_acc, test_loss, test_acc = trainer.train(verbose=2)
        
        # acquiring new samples
        pool_loader, pool_subsample_indices = al_data.generate_pool(num_samples=acquisition_batch_size)

        if method not in ["analytic_inference","MFVI"]:
            ranked_indices, scores = acquisition_function(
                model=model,
                dataloader=pool_loader,
                method=method,
                device=device,
                dropout_iterations=dropout_iterations,
                top_k=add_per_iteration,
                stochastic=stochastic
            )
        elif method == "analytic_inference":
            ranked_indices, scores = analytic_inference_acquisition(
                model=model,
                train_dataloader=al_data.training_loader,
                pool_dataloader=pool_loader,
                device=device,
                top_k=add_per_iteration,
            )
        elif method == "MFVI":
            ranked_indices, scores = mfvi_inference_acquisition(
                model=model,
                pool_dataloader=pool_loader,
                device=device,
                top_k=add_per_iteration,
            )

        
        pool_images = np.array([img for img, _ in pool_loader.dataset]) 
        num_to_show = len(ranked_indices)
        plt.figure(figsize=(15, 2))
        plt.suptitle(f"Round {round_id} - New Acquisitions", fontsize=16)
        for i in range(num_to_show):
            idx = ranked_indices[i]
            plt.subplot(1, num_to_show, i + 1)
            plt.imshow(pool_images[idx].squeeze(), cmap="gray")
            plt.axis("off")
            plt.title(f"{scores[idx]:.4f}")
            
        # save images of newly selected samples
        save_path = os.path.join(progress_images_path,f"round_{round_id:02d}.png")
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        if visualise_new:
            plt.show()
        plt.close()

        # update the training set
        al_data.update_training_loader(
            pool_subsample_indices=pool_subsample_indices,
            selected_indices=ranked_indices
        )

        # count noised_examples
        num_noised = noiser.count_noised_training_examples(al_data.train_indices) if noiser else 0

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "round": round_id,
            "training_sample_size": current_train_size,
            "added_samples": add_per_iteration,
            "acquisition_function": method,
            "stochastic": stochastic,
            "dropout_iterations": dropout_iterations,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_acc),
            "val_loss": float(val_loss) if val_loss is not None else None,
            "val_accuracy": float(val_acc) if val_acc is not None else None,
            "test_loss": float(test_loss),
            "test_accuracy": float(test_acc),
            "noise": noiser.noising_method if noiser else None,
            "percentage_noisy": noiser.percentage_noisy if noiser else None,
            "num_noised": num_noised
        }

        if os.path.exists(logs_path):
            with open(logs_path, "r") as f:
                logs = json.load(f)
        else:
            logs = []

        logs.append(log_entry)

        with open(logs_path, "w") as f:
            json.dump(logs, f, indent=4)

    print("Training Finished")

    return logs
