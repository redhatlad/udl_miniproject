from utils.active_learning import active_learning_loop
from utils.input_noiser import InputNoiser

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.01)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.05)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.1)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.25)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.5)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.75)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.9)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.95)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)

noiser = InputNoiser(noising_method="overlay_images", percentage_noisy=0.99)
active_learning_loop( 
    method="analytic_inference",
    stochastic=False,
    noiser=noiser
)