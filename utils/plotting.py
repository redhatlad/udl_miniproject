import json
import time

import matplotlib.pyplot as plt
import numpy as np

method_colors = {
    "max_entropy": "blue",
    "variation_ratio": "orange",
    "bald": "green",
    "mean_std": "gold",
    "analytic_inference": "red",
    "least_confidence": "purple",
    "MFVI": "teal",
    "random": "black",
}

noisy_colors = {
    0.0:"#000000",
    0.01:"#440154",
    0.05:"#482777",
    0.1:"#31688E",
    0.25:"#26828E",
    0.5:"#1F9E89",
    0.75:"#35B779",
    0.9:"#6CCE59",
    0.95:"#B4DE2C",
    0.99:"#FDE725",
}

non_stochastics = ["analytic_inference", "random", "MFVI"]


def plot_noise_logs(log_names, full_y=False, title = None):

    plt.figure()

    for log_name in log_names:
        try:
            with open(f"logs/{log_name}.json", "r") as f:
                logs = json.load(f)
        except FileNotFoundError:
            continue

        if not logs:
            continue

        training_sizes = [log["training_sample_size"] for log in logs]
        test_acc = [log["test_accuracy"] for log in logs]

        noise_percentage = logs[0].get("percentage_noisy",0)
        method = logs[0].get("acquisition_function",None)
        color = noisy_colors.get(noise_percentage, "black")

        linestyle = "-"

        base_label = f"{round(noise_percentage*100)}%"


        plt.plot(
            training_sizes,
            test_acc,
            color=color,
            linestyle=linestyle,
            marker="None",
            label=f"{base_label}"
        )

    if not title:
        title = f"{method} performance over noisy datasets"

    plt.xlabel("Training Sample Size")
    plt.ylabel("Accuracy (%)")
    plt.title(title)
    plt.xlim(0, 1000)
    plt.ylim(0 if full_y else 80, 105 if full_y else 100)
    plt.grid(True)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.show()

def plot_logs(log_names, plot_train_accuracy=False, plot_accuracy=True, full_y=False, title = "Active Learning Performance: Accuracy over AL Iterations", crowded_alpha=False, deterministic_dashed=True):

    plt.figure()

    for log_name in log_names:
        try:
            with open(f"logs/{log_name}.json", "r") as f:
                logs = json.load(f)
        except FileNotFoundError:
            continue

        if not logs:
            continue

        training_sizes = [log["training_sample_size"] for log in logs]
        test_acc = [log["test_accuracy"] if plot_accuracy else log["test_loss"] for log in logs]

        if plot_train_accuracy:
            train_acc = [log["train_accuracy"] for log in logs]

        method = logs[0]["acquisition_function"]
        stochastic = logs[0]["stochastic"]

        color = method_colors.get(method, "black")
        if deterministic_dashed:
            linestyle = "-" if stochastic or method in non_stochastics else ":" 
        else:
            linestyle = "-"

        base_label = f"{'deterministic ' if not stochastic and method not in non_stochastics else ''}{method}"


        plt.plot(
            training_sizes,
            test_acc,
            color=color,
            linestyle=linestyle,
            marker="None",
            alpha=0.75 if crowded_alpha else 1,
            label=f"{base_label} {"(test)" if plot_train_accuracy else ""}",
        )

        if plot_train_accuracy:
            plt.plot(
                training_sizes,
                train_acc,
                color=color,
                linestyle=linestyle,
                marker="None",
                alpha=0.6,
                label=f"{base_label} {"(train)"}",
            )

    plt.xlabel("Training Sample Size")
    plt.ylabel("Accuracy (%)" if plot_accuracy else "RMSE error")
    plt.title(title)
    plt.xlim(0, 1000)
    plt.ylim(0 if full_y else 80, 105 if full_y else 100)
    if not plot_accuracy:
        plt.ylim(0, 0.08)
    plt.grid(True)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.show()


def plot_noisy_counts(log_names):

    # Line styles per noise type
    noise_linestyles = {
        "augmentation": "-",
        "overlay_images": "--",
        "random": ":"
    }

    plt.figure()

    for log_name in log_names:
        with open(f"logs/{log_name}.json", "r") as f:
            logs = json.load(f)

        training_sizes = [log["training_sample_size"] for log in logs]
        num_noised_dicts = [log["num_noised"] for log in logs]

        method = logs[0]["acquisition_function"]
        stochastic = logs[0]["stochastic"]

        color = method_colors.get(method, "black")
        base_label = f"{'deterministic ' if not stochastic and method not in non_stochastics else ''}{method}"

        # Plot each noise type separately
        for noise_type, linestyle in noise_linestyles.items():
            counts = [n.get(noise_type, 0) for n in num_noised_dicts]
            plt.plot(
                training_sizes,
                counts,
                color=color,
                linestyle=linestyle,
                marker=None,
                label=f"{base_label} ({noise_type})"
            )

    plt.xlabel("Training Sample Size")
    plt.ylabel("Number of Noisy Samples")
    plt.title("Number of Samples per Noise Type Over AL Iterations")
    plt.grid(True)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.show()


def live_plots(log_names, interval_seconds=60, plot_train_accuracy=False, full_y=True):

    plt.ion()
    
    while True:
        plt.clf()

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # accuracy on the left
        plt.sca(axes[0])
        plot_logs(log_names, plot_train_accuracy=plot_train_accuracy, full_y=full_y)

        # noisy counts on the right
        plt.sca(axes[1])
        plot_noisy_counts(log_names)

        plt.tight_layout()
        plt.draw()
        time.sleep(interval_seconds)