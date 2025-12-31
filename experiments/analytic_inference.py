from utils.active_learning import active_learning_loop

active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    epochs_per_round=100
)