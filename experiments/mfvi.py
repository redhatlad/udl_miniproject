from utils.active_learning import active_learning_loop

active_learning_loop( 
    method="MFVI",
    stochastic=False,
    epochs_per_round=50,
    add_per_iteration=10
)