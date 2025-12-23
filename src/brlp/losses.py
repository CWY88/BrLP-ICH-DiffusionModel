import torch
from torch import Tensor
# --- Modified: import torch.nn ---
import torch.nn as nn
# --------------------------

class KLDivergenceLoss:
    """
    A class for computing the Kullback-Leibler divergence loss.
    """
    
    def __call__(self, z_mu: Tensor, z_sigma: Tensor) -> Tensor:
        """
        Computes the KL divergence loss for the given parameters.

        Args:
            z_mu (Tensor):  The mean of the distribution.
            z_sigma (Tensor): The standard deviation of the distribution.

        Returns:
            Tensor: The computed KL divergence loss, averaged over the batch size.
        """

        kl_loss = 0.5 * torch.sum(z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1, dim=[1, 2, 3, 4])
        return torch.sum(kl_loss) / kl_loss.shape[0]
    

# --- Modified: Added self-adaptive loss weighting class ---
class UncertaintyLossWrapper(nn.Module):
    """
    Wrapper for learning multi-task loss weights based on homoscedastic uncertainty.
    Reference: Kendall, Alex, et al. "Multi-task learning using uncertainty to weigh losses..."
    """
    def __init__(self, num_losses: int = 4):
        super().__init__()
        # Create a learnable parameter vector for log variances.
        # Initializing with 0.0 implies a weight of approx 0.5 (since 1/(2*e^0) = 0.5).
        self.log_vars = nn.Parameter(torch.zeros(num_losses))

    def forward(self, *losses: Tensor) -> Tensor:
        """
        Computes the weighted sum of losses.
        
        Args:
            *losses: Variable number of loss tensors (raw values without manual weights).
            
        Returns:
            Tensor: The final weighted loss scalar.
        """
        if len(losses) != len(self.log_vars):
            raise ValueError(f"Expected {len(self.log_vars)} losses, but got {len(losses)}")

        total_loss = 0.0
        for i, loss in enumerate(losses):
            # Calculate precision: 1 / (2 * sigma^2) = 1 / (2 * exp(s))
            precision = 0.5 * torch.exp(-self.log_vars[i])
            
            # The loss formula: precision * loss + log_sigma
            # Since log(sigma^2) = s, log(sigma) = 0.5 * s
            # Note: We add the regularization term (0.5 * s) to prevent the model from 
            # simply maximizing sigma (minimizing precision) to reduce the loss to zero.
            total_loss += precision * loss + 0.5 * self.log_vars[i]
            
        return total_loss
# --------------------------