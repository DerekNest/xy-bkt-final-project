"""PCA wrapper, convolutional autoencoder, and beta-VAE for XY configurations.

All three share one interface so Stage 5 can treat them interchangeably:

    model.encode(x)      -> (n, latent_dim)      latent code (the mean, for the VAE)
    model.reconstruct(x) -> (n, 2, L, L)         reconstruction, unit-normalised

Inputs are the two-channel ``(cos theta, sin theta)`` encoding from Stage 2.

Periodic boundaries
-------------------
Every convolution uses ``padding_mode="circular"``.  The Hamiltonian is
periodic in both directions, so a zero-padded convolution would tell the
network that the lattice has edges where it does not, and the network would
spend capacity modelling a boundary artefact.  Circular padding makes the
encoder's receptive field wrap exactly as the physics does.

The decoder upsamples with ``Upsample`` followed by a circularly-padded
convolution rather than ``ConvTranspose2d``, because PyTorch's transposed
convolution has no circular padding mode -- using it would break periodicity
on the way back out, which is precisely where vortices near the boundary would
be damaged.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}


def normalise_spins(raw: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Project a 2-channel field onto unit vectors, channel-wise.

    The decoder's job is to produce an angle field, and an angle is a direction,
    not a vector of arbitrary length.  Normalising in the architecture rather
    than penalising non-unit output in the loss means the model CANNOT emit an
    invalid spin configuration, so every reconstruction is a legitimate XY
    state whose vortices can be counted -- which is the central Stage 5
    measurement.

    ``eps`` sits INSIDE the square root, which keeps the gradient finite at the
    origin (a bare sqrt has infinite derivative there).  It is 1e-12 rather
    than the more usual 1e-8 because the floor it imposes on the computed norm
    is sqrt(eps): at eps = 1e-8 any output vector shorter than 1e-4 would come
    back visibly non-unit.  For a decoder that is not an issue in practice, but
    the guarantee above should hold exactly rather than nearly, and the price
    is a gradient bounded by 1/sqrt(eps) in the degenerate case, which the
    configured gradient clipping absorbs.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    norm = torch.sqrt(raw[:, 0:1] ** 2 + raw[:, 1:2] ** 2 + eps)
    return raw / norm


def normalise_spins_numpy(raw: np.ndarray, tiny: float = 1e-12) -> np.ndarray:
    """Unit-normalise a 2-channel numpy field, exactly.

    Separate from the torch version because there is no gradient to protect
    here, so the degenerate case can be handled exactly instead of softened:
    a vector shorter than ``tiny`` has no defined direction, and is replaced by
    the arbitrary but valid unit vector (1, 0).  This matters for PCA
    specifically -- a 4-component reconstruction of near-zero-mean data really
    can produce near-zero vectors, where an eps-in-the-sqrt guard would return
    something that is not unit length at all.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    raw = np.asarray(raw, dtype=np.float32)
    norm = np.sqrt(raw[:, 0:1] ** 2 + raw[:, 1:2] ** 2)
    degenerate = norm < tiny
    out = np.divide(raw, norm, out=np.zeros_like(raw), where=~degenerate)
    if degenerate.any():
        mask = np.broadcast_to(degenerate[:, 0], out[:, 0].shape)
        out[:, 0][mask] = 1.0
        out[:, 1][mask] = 0.0
    return out


# ---------------------------------------------------------------------------
# Shared convolutional trunk
# ---------------------------------------------------------------------------

class ConvEncoder(nn.Module):
    """Downsample (2, L, L) to a flat feature vector of size channels[-1]*(L/4)^2.

    Two stride-2 convolutions then one stride-1 convolution, so the spatial
    extent ends at L/4.  Three stride-2 stages were rejected: at L=8 that would
    reach a 1x1 feature map, and circular padding requires the pad width to be
    smaller than the input extent, so a 3x3 circular convolution on a 1x1 map is
    not even expressible.  L/4 keeps the smallest lattice at 2x2 and divides
    all four sizes exactly (8, 16, 24, 32 -> 2, 4, 6, 8).

    Space complexity: O(channels[-1] * (L/4)^2) activations per sample.
    """

    def __init__(self, size: int, channels: list[int], kernel_size: int,
                 activation: str, padding_mode: str):
        super().__init__()
        if size % 4 != 0:
            raise ValueError(f"lattice size must be divisible by 4, got {size}")
        self.size = size
        self.spatial_out = size // 4
        self.channels_out = channels[-1]

        act = ACTIVATIONS[activation]
        padding = kernel_size // 2
        layers: list[nn.Module] = []
        in_channels = 2
        for index, out_channels in enumerate(channels):
            stride = 2 if index < 2 else 1
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size,
                                    stride=stride, padding=padding,
                                    padding_mode=padding_mode))
            layers.append(act())
            in_channels = out_channels
        self.net = nn.Sequential(*layers)
        self.flat_dim = self.channels_out * self.spatial_out**2

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs).flatten(1)


class ConvDecoder(nn.Module):
    """Mirror of :class:`ConvEncoder`: latent -> (2, L, L), unit-normalised.

    Space complexity: O(channels[0] * (L/4)^2) activations per sample.
    """

    def __init__(self, size: int, latent_dim: int, channels: list[int],
                 kernel_size: int, activation: str, padding_mode: str,
                 normalise_output: bool = True):
        super().__init__()
        self.size = size
        self.spatial_in = size // 4
        self.channels_in = channels[-1]
        self.normalise_output = normalise_output

        act = ACTIVATIONS[activation]
        padding = kernel_size // 2
        self.project = nn.Linear(latent_dim, self.channels_in * self.spatial_in**2)

        reversed_channels = list(reversed(channels))
        layers: list[nn.Module] = [act()]
        for index in range(len(reversed_channels) - 1):
            # Stage 0 of the decoder matches the encoder's stride-1 layer, so it
            # does not upsample; the remaining stages each double the extent.
            if index > 0:
                layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
            layers.append(nn.Conv2d(reversed_channels[index],
                                    reversed_channels[index + 1], kernel_size,
                                    padding=padding, padding_mode=padding_mode))
            layers.append(act())
        layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
        layers.append(nn.Conv2d(reversed_channels[-1], 2, kernel_size,
                                padding=padding, padding_mode=padding_mode))
        self.net = nn.Sequential(*layers)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        hidden = self.project(latent).view(-1, self.channels_in,
                                           self.spatial_in, self.spatial_in)
        raw = self.net(hidden)
        return normalise_spins(raw) if self.normalise_output else raw


# ---------------------------------------------------------------------------
# Autoencoder
# ---------------------------------------------------------------------------

class Autoencoder(nn.Module):
    """Plain convolutional autoencoder -- the deterministic baseline.

    Identical trunk to the beta-VAE, with a deterministic bottleneck in place
    of the Gaussian latent.  It is the ``beta_kl -> 0`` reference point: whatever
    the VAE loses relative to this is attributable to the KL term and not to
    the architecture or the training budget.

    Loss: ``mean_over_batch( sum_over_channels_and_sites (x - x_hat)^2 )``.
    The same per-sample sum used by the VAE, so the two reconstruction numbers
    are directly comparable.

    Time complexity: O(n * N * C) per forward pass.  Space: O(n * N * C).
    """

    def __init__(self, size: int, latent_dim: int, channels: list[int],
                 kernel_size: int, activation: str, padding_mode: str):
        super().__init__()
        self.size = size
        self.latent_dim = latent_dim
        self.encoder = ConvEncoder(size, channels, kernel_size, activation, padding_mode)
        self.to_latent = nn.Linear(self.encoder.flat_dim, latent_dim)
        self.decoder = ConvDecoder(size, latent_dim, channels, kernel_size,
                                   activation, padding_mode)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.encoder(inputs))

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        latent = self.encode(inputs)
        return {"reconstruction": self.decoder(latent), "latent": latent}

    def reconstruct(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(inputs))

    def loss(self, inputs: torch.Tensor, outputs: dict[str, torch.Tensor],
             beta_kl: float = 0.0) -> dict[str, torch.Tensor]:
        reconstruction_error = per_sample_sse(inputs, outputs["reconstruction"]).mean()
        return {
            "loss": reconstruction_error,
            "reconstruction": reconstruction_error,
            "kl": torch.zeros((), device=inputs.device),
            "kl_per_dim": torch.zeros(self.latent_dim, device=inputs.device),
        }


# ---------------------------------------------------------------------------
# beta-VAE
# ---------------------------------------------------------------------------

def per_sample_sse(target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    """Squared error summed over channels and sites, per sample.

    Shape (n, 2, L, L) -> (n,).  Summing over sites (rather than averaging) is
    the convention fixed by the project brief and it is what makes ``beta_kl``
    mean what it means -- see :class:`BetaVAE`.

    Time complexity: O(n*N).  Space complexity: O(n).
    """
    return ((target - prediction) ** 2).flatten(1).sum(dim=1)


class BetaVAE(nn.Module):
    r"""Convolutional beta-VAE with a diagonal Gaussian latent.

    EXACT LOSS NORMALISATION
    ------------------------
    This is the single most important definition in the project, because what
    ``beta_kl`` means depends entirely on it.  For a batch of n samples:

        reconstruction = (1/n) * sum_b [ sum_{c,i,j} (x_bcij - xhat_bcij)^2 ]
        KL             = (1/n) * sum_b [ sum_d KL( q(z_d|x_b) || N(0,1) ) ]
        loss           = reconstruction + beta_kl * KL

    In words: the squared error is **summed over the 2 channels and all L^2
    sites and then averaged over the batch** -- NOT averaged over sites.  The KL
    is **summed over the latent dimensions and averaged over the batch**.  The
    analytic per-dimension KL for a diagonal Gaussian posterior against a unit
    normal prior is

        KL_d = -0.5 * ( 1 + log(sigma_d^2) - mu_d^2 - sigma_d^2 ).

    CONSEQUENCE THAT MUST BE STATED WHEN COMPARING ACROSS LATTICE SIZES
    -------------------------------------------------------------------
    With the error summed over sites, the reconstruction term scales like the
    number of sites (2 * L^2 terms), while the KL term scales like the number of
    latent dimensions (4), which does not depend on L.  The ratio of the two is
    therefore L-dependent, and **the same numerical beta_kl is a weaker
    regulariser on a larger lattice**: going from L=8 to L=32 multiplies the
    reconstruction side by 16 at fixed beta_kl.

    This is not a bug -- it is what the brief specifies, and it keeps the
    reconstruction term in natural "total squared error per configuration"
    units.  But it means a statement like "the latent collapses at beta_kl = 3"
    is a statement about a particular L.  ``effective_beta_kl`` below reports
    the per-site equivalent ``beta_kl / (2 L^2)``, which is the quantity to
    compare across sizes.

    No KL annealing or warm-up is used.  Annealing schedules interact with
    beta_kl in a way that would confound the sweep: a dimension that survives
    under one schedule may collapse under another at the same beta_kl.

    Time complexity: O(n * N * C) per forward pass.  Space: O(n * N * C).
    """

    def __init__(self, size: int, latent_dim: int, channels: list[int],
                 kernel_size: int, activation: str, padding_mode: str):
        super().__init__()
        self.size = size
        self.latent_dim = latent_dim
        self.encoder = ConvEncoder(size, channels, kernel_size, activation, padding_mode)
        # One head emitting both mu and log sigma^2, so the two share all
        # features and differ only in the final linear map.
        self.to_moments = nn.Linear(self.encoder.flat_dim, 2 * latent_dim)
        self.decoder = ConvDecoder(size, latent_dim, channels, kernel_size,
                                   activation, padding_mode)

    def effective_beta_kl(self, beta_kl: float) -> float:
        """``beta_kl`` rescaled to per-site units, for comparison across L."""
        return beta_kl / (2.0 * self.size**2)

    def encode_moments(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mu, logvar)``.

        ``logvar`` is clamped to [-10, 10].  The lower bound matters: a
        dimension that carries real information is driven to very small
        sigma, and exp(logvar) underflowing to 0 would make the KL term
        infinite and the gradient NaN.

        Time complexity: O(n * N * C).  Space complexity: O(n * latent_dim).
        """
        moments = self.to_moments(self.encoder(inputs))
        mu, logvar = moments.chunk(2, dim=1)
        return mu, logvar.clamp(-10.0, 10.0)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        """The latent code used for analysis: the posterior MEAN, not a sample.

        Stage 5 asks how well the latent tracks the physics; using a stochastic
        draw would add the posterior's own noise to every correlation and
        mutual-information estimate, understating the structure that is there.
        """
        return self.encode_moments(inputs)[0]

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z = mu + sigma * eps with the reparameterisation trick.

        Sampling directly from q(z|x) would put a stochastic node between the
        decoder and the encoder and block the gradient; writing the sample as a
        deterministic function of (mu, sigma) and an external noise draw keeps
        the path differentiable.
        """
        if not self.training:
            return mu
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode_moments(inputs)
        latent = self.reparameterise(mu, logvar)
        return {"reconstruction": self.decoder(latent), "latent": mu,
                "mu": mu, "logvar": logvar, "sample": latent}

    def reconstruct(self, inputs: torch.Tensor) -> torch.Tensor:
        """Deterministic reconstruction from the posterior mean."""
        mu, _ = self.encode_moments(inputs)
        return self.decoder(mu)

    def loss(self, inputs: torch.Tensor, outputs: dict[str, torch.Tensor],
             beta_kl: float) -> dict[str, torch.Tensor]:
        """Compute the loss exactly as documented in the class docstring."""
        mu, logvar = outputs["mu"], outputs["logvar"]
        reconstruction_error = per_sample_sse(inputs, outputs["reconstruction"]).mean()

        # Per-dimension KL, averaged over the batch: shape (latent_dim,).
        # Kept separate so posterior collapse can be detected per dimension
        # rather than only in the aggregate.
        kl_per_dim = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())).mean(dim=0)
        kl = kl_per_dim.sum()

        return {
            "loss": reconstruction_error + beta_kl * kl,
            "reconstruction": reconstruction_error,
            "kl": kl,
            "kl_per_dim": kl_per_dim,
        }


# ---------------------------------------------------------------------------
# PCA baseline
# ---------------------------------------------------------------------------

class PCAModel:
    """Linear baseline: sklearn PCA on the flattened two-channel input.

    The point of the comparison is that PCA is the best possible LINEAR
    compression in a mean-squared-error sense.  Anything the autoencoders gain
    over it is attributable to nonlinearity, and anything they lose to it is a
    failure of optimisation rather than of capacity.

    PCA is fitted on the flattened (2*L*L) vectors, which discards the lattice
    geometry entirely -- it has no notion of neighbouring sites, let alone of
    periodic boundaries.  That is deliberate: it is the "no inductive bias"
    end of the comparison.

    Reconstructions are unit-normalised by default, like the neural decoders,
    so that every model emits a valid spin configuration and the Stage 5 vortex
    count is computed the same way for all of them.  The unnormalised MSE is
    also reported, since normalisation is a constraint PCA was not fitted under.

    Time complexity: fitting is O(n * D * k) with randomised SVD for
    D = 2*L^2 features and k components.  Space: O(n * D) for the design matrix.
    """

    def __init__(self, size: int, n_components: int, seed: int = 0,
                 normalise_output: bool = True):
        from sklearn.decomposition import PCA

        self.size = size
        self.latent_dim = n_components
        self.normalise_output = normalise_output
        self.pca = PCA(n_components=n_components, random_state=seed)

    @staticmethod
    def _flatten(inputs: np.ndarray) -> np.ndarray:
        return np.asarray(inputs, dtype=np.float32).reshape(len(inputs), -1)

    def fit(self, inputs: np.ndarray) -> "PCAModel":
        self.pca.fit(self._flatten(inputs))
        return self

    def encode(self, inputs: np.ndarray) -> np.ndarray:
        return self.pca.transform(self._flatten(inputs))

    def reconstruct(self, inputs: np.ndarray) -> np.ndarray:
        flat = self.pca.inverse_transform(self.encode(inputs))
        out = flat.reshape(-1, 2, self.size, self.size)
        if not self.normalise_output:
            return out
        return normalise_spins_numpy(out)

    def reconstruction_sse(self, inputs: np.ndarray) -> dict[str, float]:
        """Per-sample summed squared error, with and without normalisation."""
        inputs = np.asarray(inputs, dtype=np.float32)
        raw = self.pca.inverse_transform(self.encode(inputs)).reshape(inputs.shape)
        normalised = normalise_spins_numpy(raw)
        return {
            "sse_raw": float(((inputs - raw) ** 2).reshape(len(inputs), -1).sum(1).mean()),
            "sse_normalised": float(
                ((inputs - normalised) ** 2).reshape(len(inputs), -1).sum(1).mean()),
            "explained_variance_ratio": self.pca.explained_variance_ratio_.tolist(),
        }


# ---------------------------------------------------------------------------
# Construction from config
# ---------------------------------------------------------------------------

def build_model(kind: str, size: int, config: dict,
                latent_dim: int | None = None) -> Any:
    """Instantiate a model from the ``models`` block of config.yaml.

    Every architectural parameter comes from the config, so the only thing that
    varies across the sweep is ``beta_kl`` (and the seed).
    """
    settings = config["models"]
    # latent_dim may be overridden for the follow-up sweep.  Everything else --
    # channels, kernel, activation, padding -- stays fixed, so latent_dim is
    # the only variable, exactly as beta_kl was in the main sweep.
    latent_dim = int(latent_dim if latent_dim is not None else settings["latent_dim"])
    common = dict(
        size=size,
        latent_dim=latent_dim,
        channels=list(settings["conv_channels"]),
        kernel_size=settings["kernel_size"],
        activation=settings["activation"],
        padding_mode=settings["padding_mode"],
    )
    if kind == "ae":
        return Autoencoder(**common)
    if kind == "vae":
        return BetaVAE(**common)
    if kind == "pca":
        # PCA components always match the latent dimension being compared
        # against, or the baseline would not be like for like.
        return PCAModel(size, latent_dim,
                        normalise_output=settings["normalise_decoder_output"])
    raise ValueError(f"unknown model kind: {kind!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)


def active_dimensions(kl_per_dim: np.ndarray, threshold: float) -> int:
    """Number of latent dimensions whose average KL exceeds ``threshold`` nats.

    A dimension with KL ~ 0 has a posterior identical to the prior, so it
    carries no information about the input -- it has "collapsed".  The
    threshold is ``models.vae.active_kl_threshold`` (0.01 nats, about 1.4% of
    the 0.69 nats a dimension would carry at one bit).

    Time complexity: O(latent_dim).  Space complexity: O(1).
    """
    return int((np.asarray(kl_per_dim) > threshold).sum())


def participation_ratio(kl_per_dim: np.ndarray) -> float:
    """Threshold-free effective number of active latent dimensions.

        PR = (sum_d KL_d)^2 / sum_d KL_d^2

    Borrowed from the inverse participation ratio used for localisation in
    condensed matter: PR counts how many components carry the weight.  If k
    dimensions share the KL equally and the rest are zero, PR = k exactly; if
    one dimension dominates, PR -> 1.

    This exists because the thresholded count is uninformative over the
    configured beta_kl range -- at L=16 every beta_kl from 0.01 to 10 has all
    four dimensions above 0.01 nats, so the count is 4 everywhere and shows
    nothing.  PR resolves the same data into a smooth curve, and it cannot be
    gamed by moving a cutoff.  Both are reported.

    Time complexity: O(latent_dim).  Space complexity: O(1).
    """
    kl = np.asarray(kl_per_dim, dtype=np.float64)
    kl = np.clip(kl, 0.0, None)
    total = kl.sum()
    if total <= 0:
        return 0.0
    return float(total**2 / (kl**2).sum())
