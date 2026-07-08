from typing import List

import torch
import torch.nn as nn


class CVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        z_dim: int, 
        hidden_dims_encode: List[int],
        hidden_dims_decode: List[int],
        use_dropout: bool = False,
        dropout_rate: float = 0.3,
        beta_annealing: bool = False,
        free_bits: bool = False,
        lamda_nats_decay_rate: float = 1.,
        fourier_loss: bool = False,
        fourier_coeff: float = 0.1,
    ):
        super(CVAE, self).__init__()
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.z_dim = z_dim

        # Encoder
        for i, hidden_dim in enumerate(hidden_dims_encode):
            if i == 0:
                encoder_layers = [
                    nn.Linear(input_dim + condition_dim, hidden_dim),
                    nn.ReLU(),
                ]
            else:
                encoder_layers += [
                    nn.Linear(hidden_dims_encode[i - 1], hidden_dim),
                    nn.ReLU(),
                ]
            if use_dropout:
                encoder_layers.append(nn.Dropout(dropout_rate))
        self.encoder = nn.Sequential(*encoder_layers)

        self.encoder_fc_mu = nn.Linear(hidden_dims_encode[-1], z_dim)
        self.encoder_fc_logvar = nn.Linear(hidden_dims_encode[-1], z_dim)

        # Decoder
        for i, hidden_dim in enumerate(hidden_dims_decode):
            if i == 0:
                decoder_layers = [
                    nn.Linear(z_dim + condition_dim, hidden_dim),
                    nn.ReLU(),
                ]
            else:
                decoder_layers += [
                    nn.Linear(hidden_dims_decode[i - 1], hidden_dim),
                    nn.ReLU(),
                ]
            if use_dropout:
                decoder_layers.append(nn.Dropout(dropout_rate))
        decoder_layers.append(nn.Linear(hidden_dims_decode[-1], input_dim)) # Output layer
        self.decoder = nn.Sequential(*decoder_layers)

        # KL loss flags
        self.beta_annealing = beta_annealing

        self.free_bits = free_bits
        self.lamda_nats_decay_rate = lamda_nats_decay_rate

        self.fourier_loss = fourier_loss
        self.fourier_coeff = fourier_coeff

    def encode(self, x, c):
        h = self.encoder(torch.cat([x, c], dim=-1))
        z_mu = self.encoder_fc_mu(h)
        z_logvar = self.encoder_fc_logvar(h)
        return z_mu, z_logvar
    
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick to sample z from N(mu, var).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        return self.decoder(torch.cat([z, c], dim=-1))

    def forward(self, x, c):
        """
        Forward pass through the CVAE.
        """
        # Encode input x and condition c
        z_mu, z_logvar = self.encode(x, c)
        # Reparameterize to obtain latent variable z
        z = self.reparameterize(z_mu, z_logvar)
        # Decode latent variable z and condition c
        x_reconstructed = self.decode(z, c)
        return x_reconstructed, (z_mu, z_logvar)

    
    def sample(self, c, num_samples=1, z=None):
        """
        Sample from the CVAE model.

        Args:
            c (torch.Tensor): Conditional data.
            num_samples (int): Number of samples to generate.
            z (torch.Tensor, optional): Latent variable. If None, a new latent variable will be sampled.
                Expected size (c.size(0), z_dim).

        Returns:
            torch.Tensor: The generated samples. Size will be (num_samples, input_dim).
        """
        if c.dim() == 1:
            c = c.unsqueeze(0)
        c = c.repeat(num_samples, 1)
        # Sample from the prior distribution
        if z is None:
            # Sample from the prior distribution
            z = torch.randn(c.size(0), self.z_dim).to(c.device)
        # Decode the latent variable and condition
        x_reconstructed = self.decode(z, c)
        return x_reconstructed
