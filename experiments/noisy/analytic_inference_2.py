from utils.active_learning import active_learning_loop
from utils.input_noiser import InputNoiser

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.8)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)