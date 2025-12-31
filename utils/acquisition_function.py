import torch
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np


def _extract_features(model, dataloader, device, elbo=False):
    model.eval()
    features = []

    for x, _ in dataloader:
        x = x.to(device)
        if elbo:
            _, feature_vec = model(x)
        else:
            feature_vec = model(x, get_feature_vector=True)
        features.append(feature_vec if elbo else feature_vec.cpu())

    return torch.cat(features, dim=0)

def analytic_inference_acquisition(model, train_dataloader, pool_dataloader, device, sigma=0.15, s=1.0, top_k=10):

    feature_vec_train = _extract_features(model, train_dataloader, device)
    feature_vec_pool  = _extract_features(model, pool_dataloader, device)

    N, k = feature_vec_train.shape

    I_k = torch.eye(k)
    A = (1.0 / sigma**2) * (feature_vec_train.T @ feature_vec_train) + (1.0 / s) * I_k
    Sigma_w = torch.linalg.inv(A)

    epistemic_var = torch.sum((feature_vec_pool @ Sigma_w) * feature_vec_pool, dim=1)
    predictive_var = (sigma**2 + epistemic_var)

    ranked_indices = torch.argsort(predictive_var)

    if top_k is not None:
        ranked_indices = ranked_indices[-top_k:]

    return ranked_indices.cpu().detach().numpy(), predictive_var.cpu().detach().numpy()

def mfvi_inference_acquisition(model, pool_dataloader, device, top_k=10):
    
    with torch.no_grad():
        sigma_squared = torch.exp(model.log_sigma_squared).item()
        feature_vecs = _extract_features(model, pool_dataloader, device, elbo=True)
        
        S = torch.exp(model.log_S.weight.t())
        
        feature_vecs_squared = feature_vecs ** 2
        epistemic_var = feature_vecs_squared @ S
        
        total_var_per_dim = epistemic_var + sigma_squared

        # sum over classes to combine into single acquisition score
        predictive_var = torch.sum(total_var_per_dim, dim=1)

        ranked_indices = torch.argsort(predictive_var)
        if top_k is not None:
            ranked_indices = ranked_indices[-top_k:]
        
        return ranked_indices.cpu().detach().numpy(), predictive_var.cpu().detach().numpy()


def _compute_max_entropy(predictions):

    avg_probabilities = np.mean(predictions, axis=0)
    avg_probabilities_log = np.log(avg_probabilities + 1e-10)
    entropy_scores = -np.sum(avg_probabilities * avg_probabilities_log, axis=1)
    
    return entropy_scores


def _compute_variation_ratio(predictions):
    # the definition of variation_ratio in the paper seems wrong
    # used definition from wikipedia instead: https://en.wikipedia.org/wiki/Variation_ratio
    
    num_mc_samples, num_inputs, num_classes = predictions.shape

    class_preds = np.argmax(predictions, axis=2) 
    
    # store the count of the mode for each image
    mode_counts = np.zeros(num_inputs, dtype=int)
    
    # loop over mc sampling and classes to calculate mode and its count
    for i in range(num_inputs):
        current_input_votes = class_preds[:, i]
        current_mode_count = 0
        
        for c in range(num_classes):
            count_class_c = np.sum(current_input_votes == c)
            if count_class_c > current_mode_count:
                current_mode_count = count_class_c
        
        mode_counts[i] = current_mode_count

    num_disagree = num_mc_samples - mode_counts
    vr_scores = num_disagree / num_mc_samples
    
    return vr_scores


def _compute_bald(predictions):

    print(predictions.shape)
    avg_probabilities = np.mean(predictions, axis=0)
    
    avg_probabilities_log = np.log(avg_probabilities + 1e-10)
    H_E = -np.sum(avg_probabilities * avg_probabilities_log, axis=1)
    
    pred_log = np.log(predictions + 1e-10)
    entropy_per_iteration = -np.sum(predictions * pred_log, axis=2)
    E_H = np.mean(entropy_per_iteration, axis=0)

    information_gain = H_E - E_H
    
    print(np.max(information_gain))

    return information_gain


def _compute_mean_std(predictions):

    stds = np.std(predictions, axis=0) 
    scores = np.mean(stds, axis=1)
    return scores
    
def _compute_random(predictions):

    dataset_size = predictions.shape[1]
    random_scores = np.random.rand(dataset_size)
    
    return random_scores


def acquisition_function(model, dataloader, method="bald", device="cpu", dropout_iterations=50, top_k=None, stochastic=True):

    model.to(device)
    model.train() if stochastic else model.eval()
    
    # calculate predictions
    iterations = dropout_iterations if stochastic else 1
    # skip predictions for randdom sampling
    iterations = iterations if method != "random" else 0
    all_predictions = []

    for d in tqdm(range(iterations), desc="MC sampling predictions"):
        batch_scores = []
        for batch_idx, (x, _) in enumerate(dataloader):
            x = x.to(device)
            with torch.no_grad():
                pred = model(x)
                probabilities = F.softmax(pred, dim=1)
                batch_scores.append(probabilities.cpu().numpy())
        
        mc_pred = np.concatenate(batch_scores, axis=0)
        all_predictions.append(mc_pred)
    
    # if random sampling carried out, fill in zeros for the preds
    predictions = np.array(all_predictions) if method != "random" else np.zeros((1, len(dataloader.dataset), 10))

    # shape of predictions is (num_mc_samples, num_inputs, 10)

    # compute uncertainty scores based on method
    if method == "max_entropy":
        scores = _compute_max_entropy(predictions)
    elif method == "variation_ratio":
        scores = _compute_variation_ratio(predictions)
    elif method == "bald":
        scores = _compute_bald(predictions)
    elif method == "mean_std":
        scores = _compute_mean_std(predictions)
        
    elif method == "random":
        scores = _compute_random(predictions)
    else:
        raise ValueError(f"Unknown method {method}.")
    
    ranked_indices = np.argsort(scores)

    if top_k is not None:
        ranked_indices = ranked_indices[-top_k:]
    
    return ranked_indices, scores