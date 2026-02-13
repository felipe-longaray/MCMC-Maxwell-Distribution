import numpy as np
import matplotlib.pyplot as plt

def target_normal(x: float) -> float:
    """
    Standard Normal distribution PDF (target distribution).
    Note: Constants can be ignored in MCMC, but included here for completeness.
    """
    return (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x**2)

def maxwell_kernel(v: float, delta: float) -> float:
    """
    Kernel of the Maxwell-Boltzmann distribution.
    """
    return (v**2) * np.exp(-v**2 / (2 * delta**2))

def metropolis_hastings_normal(n_iterations: int, initial_value: float) -> np.ndarray:
    """
    Metropolis algorithm to sample from a standard normal distribution.
    """
    samples = np.zeros(n_iterations)
    samples[0] = initial_value
    accepted_count = 0
    
    # Using numpy's modern random number generator
    rng = np.random.default_rng(42)

    for i in range(1, n_iterations):
        current_state = samples[i-1]
        
        # Proposal distribution: Normal centered at current state
        proposed_state = rng.normal(loc=current_state, scale=1.0)
        
        # Calculate acceptance ratio (alpha)
        ratio = target_normal(proposed_state) / target_normal(current_state)
        alpha = min(1.0, ratio)
        
        # Acceptance step
        if rng.uniform(0, 1) < alpha:
            samples[i] = proposed_state
            accepted_count += 1
        else:
            samples[i] = current_state # Chain stays at the current state if rejected
            
    acceptance_rate = accepted_count / n_iterations
    print(f"Standard Normal MCMC Acceptance Rate: {acceptance_rate:.4f}")
    
    return samples

def maxwell_mcmc(n_iterations: int, initial_v: float, delta1: float = 10.0, delta2: float = 20.0):
    """
    Metropolis-Hastings algorithm to sample from a Maxwell-Boltzmann distribution.
    
    Parameters:
    - n_iterations: Number of MCMC steps.
    - initial_v: Starting velocity.
    - delta1: Target distribution scale parameter.
    - delta2: Proposal distribution standard deviation.
    """
    samples = np.zeros(n_iterations)
    current_v = initial_v
    accepted_count = 0
    
    rng = np.random.default_rng(123)

    for i in range(n_iterations):
        # Propose new state (absolute value ensures velocity v > 0)
        candidate_v = np.abs(rng.normal(loc=current_v, scale=delta2))
        
        # Calculate acceptance ratio
        ratio = maxwell_kernel(candidate_v, delta1) / maxwell_kernel(current_v, delta1)
        alpha = min(1.0, ratio)
        
        # Acceptance step
        if rng.uniform(0, 1) <= alpha:
            current_v = candidate_v
            accepted_count += 1
            
        samples[i] = current_v
        
    acceptance_rate = accepted_count / n_iterations
    print(f"Maxwell-Boltzmann MCMC Acceptance Rate: {acceptance_rate:.4f}")
    
    return samples

def plot_maxwell_results(samples: np.ndarray, delta1: float):
    """
    Visualizes the MCMC trace and the sampled distribution against the theoretical curve.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Trace plot (to check for chain mixing/convergence)
    axes[0].plot(samples, lw=0.5, color='royalblue', alpha=0.8)
    axes[0].set_title("MCMC Trace Plot")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Velocity (v)")
    
    # 2. Histogram vs Theoretical Distribution
    axes[1].hist(samples, bins=50, density=True, alpha=0.6, color='skyblue', edgecolor='black', label="Sampled MCMC")
    
    # Calculate theoretical curve
    v_vals = np.linspace(0, max(samples), 500)
    theoretical_pdf = np.sqrt(2 / np.pi) * (v_vals**2 / delta1**3) * np.exp(-v_vals**2 / (2 * delta1**2))
    
    axes[1].plot(v_vals, theoretical_pdf, 'r-', lw=2, label="Theoretical Maxwell-Boltzmann")
    axes[1].set_title("Sampled vs. Theoretical Distribution")
    axes[1].set_xlabel("Velocity (v)")
    axes[1].set_ylabel("Probability Density")
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 1. Test Standard Normal MCMC
    normal_samples = metropolis_hastings_normal(n_iterations=5000, initial_value=0.0)
    
    # 2. Test Maxwell-Boltzmann MCMC
    TARGET_DELTA = 10.0
    PROPOSAL_DELTA = 20.0
    ITERATIONS = 10000
    INITIAL_VELOCITY = 1.0
    
    maxwell_samples = maxwell_mcmc(ITERATIONS, INITIAL_VELOCITY, TARGET_DELTA, PROPOSAL_DELTA)
    
    # 3. Visualize
    plot_maxwell_results(maxwell_samples, TARGET_DELTA)
