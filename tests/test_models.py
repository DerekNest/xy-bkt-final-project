"""Stage 3 tests: periodicity of the convolutions, the exact loss
normalisation, posterior-collapse accounting, and the PCA baseline."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import config_io, models


@pytest.fixture(scope="module")
def config():
    return config_io.load_config()


def random_spins(n: int, size: int, seed: int = 0) -> torch.Tensor:
    """A batch of valid two-channel spin configurations."""
    generator = torch.Generator().manual_seed(seed)
    theta = torch.rand(n, size, size, generator=generator) * 2 * math.pi - math.pi
    return torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)


# ---------------------------------------------------------------------------
# Periodic boundaries -- the point of circular padding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [8, 16, 24, 32])
def test_encoder_is_translation_equivariant_under_periodic_shift(config, size):
    """The Hamiltonian is periodic, so translating a configuration by a whole
    number of lattice spacings produces a physically identical state.  With
    circular padding the encoder's feature map must translate with it, exactly.

    The encoder downsamples by 4, so an input shift of 4 sites must appear as a
    feature-map shift of exactly 1.  This is the definitive test that the
    network sees the lattice as a torus.
    """
    encoder = models.ConvEncoder(size, config["models"]["conv_channels"],
                                 config["models"]["kernel_size"],
                                 config["models"]["activation"], "circular").eval()
    inputs = random_spins(2, size, seed=1)

    with torch.no_grad():
        features = encoder.net(inputs)
        for axis, feature_axis in ((2, 2), (3, 3)):
            shifted = encoder.net(torch.roll(inputs, shifts=4, dims=axis))
            expected = torch.roll(features, shifts=1, dims=feature_axis)
            assert torch.allclose(shifted, expected, atol=1e-5), (
                f"circular encoder is not equivariant along axis {axis}")


def test_zero_padding_breaks_periodicity(config):
    """Control for the test above: with zero padding the same check must FAIL.
    Without this, the equivariance test could be passing for a trivial reason."""
    size = 16
    encoder = models.ConvEncoder(size, config["models"]["conv_channels"],
                                 config["models"]["kernel_size"],
                                 config["models"]["activation"], "zeros").eval()
    inputs = random_spins(2, size, seed=2)
    with torch.no_grad():
        features = encoder.net(inputs)
        shifted = encoder.net(torch.roll(inputs, shifts=4, dims=3))
        expected = torch.roll(features, shifts=1, dims=3)
    assert not torch.allclose(shifted, expected, atol=1e-5), (
        "zero padding should NOT be translation equivariant -- the circular "
        "test is not actually testing anything")


def test_every_conv_uses_the_configured_padding_mode(config):
    """Guard against a layer being added later without circular padding."""
    for kind in ("ae", "vae"):
        model = models.build_model(kind, 16, config)
        convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
        assert len(convs) >= 6
        for conv in convs:
            assert conv.padding_mode == "circular", (
                f"{kind}: found a Conv2d with padding_mode={conv.padding_mode}")


def test_decoder_uses_upsampling_not_transposed_convolution(config):
    """ConvTranspose2d has no circular padding mode, so using one would silently
    break periodicity on the way back out -- exactly where boundary vortices
    would be damaged."""
    model = models.build_model("vae", 16, config)
    assert not any(isinstance(m, torch.nn.ConvTranspose2d) for m in model.modules())
    assert any(isinstance(m, torch.nn.Upsample) for m in model.modules())


# ---------------------------------------------------------------------------
# Shapes and output validity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [8, 16, 24, 32])
@pytest.mark.parametrize("kind", ["ae", "vae"])
def test_round_trip_shapes(config, size, kind):
    model = models.build_model(kind, size, config).eval()
    inputs = random_spins(3, size, seed=3)
    with torch.no_grad():
        outputs = model(inputs)
        latent = model.encode(inputs)
        reconstruction = model.reconstruct(inputs)
    assert outputs["reconstruction"].shape == (3, 2, size, size)
    assert latent.shape == (3, config["models"]["latent_dim"])
    assert reconstruction.shape == inputs.shape


@pytest.mark.parametrize("kind", ["ae", "vae"])
def test_decoder_output_is_always_a_valid_spin_configuration(config, kind):
    """Normalising in the architecture means the model CANNOT emit an invalid
    state, so every reconstruction has countable vortices -- which is what the
    central Stage 5 measurement needs."""
    model = models.build_model(kind, 16, config).eval()
    with torch.no_grad():
        reconstruction = model.reconstruct(random_spins(8, 16, seed=4))
    norms = torch.sqrt(reconstruction[:, 0] ** 2 + reconstruction[:, 1] ** 2)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_normalise_spins_handles_a_near_zero_vector():
    """A zero output vector has undefined direction; the eps guard must keep
    the result finite rather than producing NaN."""
    raw = torch.zeros(2, 2, 4, 4)
    out = models.normalise_spins(raw)
    assert torch.isfinite(out).all()


def test_encoder_rejects_sizes_not_divisible_by_four(config):
    with pytest.raises(ValueError, match="divisible by 4"):
        models.ConvEncoder(10, config["models"]["conv_channels"], 3, "gelu", "circular")


# ---------------------------------------------------------------------------
# The loss normalisation -- what beta_kl actually means
# ---------------------------------------------------------------------------

def test_reconstruction_is_summed_over_sites_and_averaged_over_batch(config):
    """The exact convention from the brief, checked against a hand computation.

    If this were a mean over sites instead of a sum, every beta_kl in the sweep
    would mean something different by a factor of 2L^2.
    """
    size = 8
    model = models.build_model("vae", size, config)
    inputs = random_spins(5, size, seed=5)
    prediction = random_spins(5, size, seed=6)

    expected = ((inputs - prediction) ** 2).sum(dim=(1, 2, 3)).mean()
    terms = model.loss(inputs,
                       {"reconstruction": prediction,
                        "mu": torch.zeros(5, 4), "logvar": torch.zeros(5, 4)},
                       beta_kl=0.0)
    assert terms["reconstruction"].item() == pytest.approx(expected.item(), rel=1e-6)

    # And it is NOT the per-site mean.
    per_site_mean = ((inputs - prediction) ** 2).mean()
    assert abs(terms["reconstruction"].item() - per_site_mean.item()) > 1.0


def test_kl_matches_the_analytic_diagonal_gaussian_formula(config):
    """KL_d = -0.5 (1 + log sigma^2 - mu^2 - sigma^2), summed over dimensions
    and averaged over the batch."""
    model = models.build_model("vae", 8, config)
    generator = torch.Generator().manual_seed(7)
    mu = torch.randn(6, 4, generator=generator)
    logvar = torch.randn(6, 4, generator=generator) * 0.5

    expected_per_dim = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean(dim=0)
    terms = model.loss(random_spins(6, 8, seed=8),
                       {"reconstruction": random_spins(6, 8, seed=9),
                        "mu": mu, "logvar": logvar}, beta_kl=1.0)

    assert torch.allclose(terms["kl_per_dim"], expected_per_dim, atol=1e-6)
    assert terms["kl"].item() == pytest.approx(expected_per_dim.sum().item(), rel=1e-6)


def test_kl_is_zero_for_the_prior(config):
    """A posterior equal to the N(0, 1) prior must have exactly zero KL."""
    model = models.build_model("vae", 8, config)
    terms = model.loss(random_spins(4, 8, seed=10),
                       {"reconstruction": random_spins(4, 8, seed=11),
                        "mu": torch.zeros(4, 4), "logvar": torch.zeros(4, 4)},
                       beta_kl=1.0)
    assert terms["kl"].item() == pytest.approx(0.0, abs=1e-7)
    assert torch.allclose(terms["kl_per_dim"], torch.zeros(4), atol=1e-7)


def test_kl_is_non_negative_for_random_posteriors(config):
    """KL is a divergence: it cannot be negative, however the posterior moves."""
    model = models.build_model("vae", 8, config)
    generator = torch.Generator().manual_seed(12)
    for _ in range(20):
        mu = torch.randn(8, 4, generator=generator) * 3
        logvar = torch.randn(8, 4, generator=generator) * 2
        terms = model.loss(random_spins(8, 8, seed=13),
                           {"reconstruction": random_spins(8, 8, seed=14),
                            "mu": mu, "logvar": logvar}, beta_kl=1.0)
        assert terms["kl"].item() >= -1e-6


def test_total_loss_is_reconstruction_plus_beta_kl_times_kl(config):
    model = models.build_model("vae", 8, config)
    generator = torch.Generator().manual_seed(15)
    outputs = {"reconstruction": random_spins(5, 8, seed=16),
               "mu": torch.randn(5, 4, generator=generator),
               "logvar": torch.randn(5, 4, generator=generator) * 0.3}
    inputs = random_spins(5, 8, seed=17)

    for beta_kl in (0.0, 0.01, 1.0, 10.0):
        terms = model.loss(inputs, outputs, beta_kl)
        assert terms["loss"].item() == pytest.approx(
            terms["reconstruction"].item() + beta_kl * terms["kl"].item(), rel=1e-6)


def test_effective_beta_kl_rescales_by_the_site_count(config):
    """Because the reconstruction term is summed over sites, the same numerical
    beta_kl is a weaker regulariser on a bigger lattice.  effective_beta_kl is
    the per-site quantity that IS comparable across L."""
    small = models.build_model("vae", 8, config)
    large = models.build_model("vae", 32, config)
    assert small.effective_beta_kl(1.0) == pytest.approx(1.0 / (2 * 64))
    assert large.effective_beta_kl(1.0) == pytest.approx(1.0 / (2 * 1024))
    assert small.effective_beta_kl(1.0) == pytest.approx(16 * large.effective_beta_kl(1.0))


def test_autoencoder_loss_has_no_kl_term(config):
    model = models.build_model("ae", 8, config)
    inputs = random_spins(4, 8, seed=18)
    outputs = model(inputs)
    terms = model.loss(inputs, outputs, beta_kl=10.0)
    assert terms["kl"].item() == 0.0
    assert terms["loss"].item() == pytest.approx(terms["reconstruction"].item())


# ---------------------------------------------------------------------------
# VAE sampling behaviour
# ---------------------------------------------------------------------------

def test_reparameterise_is_stochastic_in_training_and_deterministic_in_eval(config):
    model = models.build_model("vae", 8, config)
    mu = torch.zeros(100, 4)
    logvar = torch.zeros(100, 4)

    model.train()
    first, second = model.reparameterise(mu, logvar), model.reparameterise(mu, logvar)
    assert not torch.allclose(first, second)
    assert abs(first.std().item() - 1.0) < 0.2        # sigma = exp(0) = 1

    model.eval()
    assert torch.allclose(model.reparameterise(mu, logvar), mu)


def test_encode_returns_the_posterior_mean_not_a_sample(config):
    """Stage 5 correlates the latent with physics; a stochastic draw would add
    the posterior's own noise to every correlation."""
    model = models.build_model("vae", 8, config).train()
    inputs = random_spins(10, 8, seed=19)
    first = model.encode(inputs)
    second = model.encode(inputs)
    assert torch.allclose(first, second)
    assert torch.allclose(first, model.encode_moments(inputs)[0])


def test_logvar_is_clamped(config):
    """An unclamped logvar can underflow exp() to zero and make the KL
    infinite, which NaNs the gradient."""
    model = models.build_model("vae", 8, config)
    with torch.no_grad():
        model.to_moments.bias[4:].fill_(-500.0)
        model.to_moments.weight[4:].zero_()
    _, logvar = model.encode_moments(random_spins(3, 8, seed=20))
    assert torch.isfinite(logvar).all()
    assert logvar.min().item() >= -10.0


def test_gradients_flow_to_every_parameter(config):
    """A layer that receives no gradient is dead weight and usually a wiring
    bug; check every trainable tensor gets one."""
    for kind in ("ae", "vae"):
        model = models.build_model(kind, 8, config).train()
        inputs = random_spins(4, 8, seed=21)
        outputs = model(inputs)
        model.loss(inputs, outputs, beta_kl=1.0)["loss"].backward()
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, f"{kind}: no gradient for {name}"
            assert torch.isfinite(parameter.grad).all(), f"{kind}: non-finite grad {name}"


# ---------------------------------------------------------------------------
# Posterior-collapse accounting
# ---------------------------------------------------------------------------

def test_active_dimension_counting(config):
    threshold = config["models"]["vae"]["active_kl_threshold"]
    assert models.active_dimensions([0.0, 0.0, 0.0, 0.0], threshold) == 0
    assert models.active_dimensions([1.0, 0.5, 0.0, 0.0], threshold) == 2
    assert models.active_dimensions([1.0, 1.0, 1.0, 1.0], threshold) == 4
    # Exactly at the threshold counts as collapsed (strict inequality).
    assert models.active_dimensions([threshold, threshold * 1.01], threshold) == 1


def test_active_threshold_is_well_below_one_bit(config):
    """Sanity on the chosen threshold: one bit of information is ln 2 = 0.69
    nats, so 0.01 nats must be a small fraction of that -- permissive enough
    that 'collapsed' means genuinely collapsed."""
    threshold = config["models"]["vae"]["active_kl_threshold"]
    assert 0 < threshold < 0.05 * math.log(2)


# ---------------------------------------------------------------------------
# PCA baseline
# ---------------------------------------------------------------------------

def test_pca_reconstruction_shape_and_normalisation(config):
    size = 8
    model = models.build_model("pca", size, config)
    data = random_spins(200, size, seed=22).numpy()
    model.fit(data)

    codes = model.encode(data)
    assert codes.shape == (200, config["models"]["latent_dim"])
    reconstruction = model.reconstruct(data)
    assert reconstruction.shape == (200, 2, size, size)

    norms = np.sqrt(reconstruction[:, 0] ** 2 + reconstruction[:, 1] ** 2)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_pca_with_full_rank_reconstructs_exactly():
    """Calibration: with as many components as dimensions, PCA is the identity.
    If this fails, the flatten/reshape round trip is wrong."""
    size = 4
    data = random_spins(60, size, seed=23).numpy()
    model = models.PCAModel(size, n_components=2 * size * size, normalise_output=False)
    model.fit(data)
    assert np.allclose(model.reconstruct(data), data, atol=1e-4)


def test_pca_explained_variance_is_ordered_and_bounded(config):
    size = 8
    model = models.build_model("pca", size, config)
    model.fit(random_spins(300, size, seed=24).numpy())
    ratios = model.pca.explained_variance_ratio_
    assert np.all(np.diff(ratios) <= 1e-9), "components must be ordered by variance"
    assert 0 < ratios.sum() <= 1.0


def test_pca_captures_a_planted_linear_structure():
    """On data that lies exactly in a 2-dimensional linear subspace, a 2-component
    PCA must reconstruct it essentially perfectly."""
    size = 8
    rng = np.random.default_rng(25)
    basis = rng.normal(size=(2, 2 * size * size))
    coefficients = rng.normal(size=(400, 2))
    flat = coefficients @ basis
    data = flat.reshape(400, 2, size, size).astype(np.float32)

    model = models.PCAModel(size, n_components=2, normalise_output=False)
    model.fit(data)
    assert model.pca.explained_variance_ratio_.sum() > 0.999
    assert np.allclose(model.reconstruct(data), data, atol=1e-3)


def test_pca_reports_both_normalised_and_raw_error(config):
    size = 8
    model = models.build_model("pca", size, config)
    data = random_spins(200, size, seed=26).numpy()
    model.fit(data)
    errors = model.reconstruction_sse(data)
    assert errors["sse_raw"] > 0
    assert errors["sse_normalised"] > 0
    assert len(errors["explained_variance_ratio"]) == config["models"]["latent_dim"]


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_build_model_dispatch_and_rejection(config):
    assert isinstance(models.build_model("ae", 8, config), models.Autoencoder)
    assert isinstance(models.build_model("vae", 8, config), models.BetaVAE)
    assert isinstance(models.build_model("pca", 8, config), models.PCAModel)
    with pytest.raises(ValueError, match="unknown model kind"):
        models.build_model("transformer", 8, config)


def test_ae_and_vae_share_the_same_trunk(config):
    """The AE is meant to be the beta_kl -> 0 reference, so any difference in
    results must come from the KL term and not from a different architecture.
    The two differ only in the bottleneck head (latent_dim vs 2*latent_dim)."""
    autoencoder = models.build_model("ae", 16, config)
    variational = models.build_model("vae", 16, config)

    assert autoencoder.encoder.flat_dim == variational.encoder.flat_dim
    ae_convs = [c.weight.shape for c in autoencoder.modules()
                if isinstance(c, torch.nn.Conv2d)]
    vae_convs = [c.weight.shape for c in variational.modules()
                 if isinstance(c, torch.nn.Conv2d)]
    assert ae_convs == vae_convs

    difference = models.count_parameters(variational) - models.count_parameters(autoencoder)
    expected = autoencoder.encoder.flat_dim * config["models"]["latent_dim"] + \
        config["models"]["latent_dim"]
    assert difference == expected


def test_latent_dim_matches_pca_components(config):
    """PCA must be given exactly as many components as the networks have latent
    dimensions, or the baseline comparison is not like for like."""
    assert config["models"]["pca"]["n_components"] == config["models"]["latent_dim"]


def test_numpy_normalisation_is_exact_even_for_degenerate_vectors():
    """The case that broke the first implementation: a 4-component PCA fit to
    near-zero-mean data reconstructs near-zero vectors, and an eps-inside-the-
    sqrt guard then returns something far from unit length.  The numpy path
    handles it exactly by substituting an arbitrary valid direction."""
    raw = np.zeros((3, 2, 4, 4), dtype=np.float32)
    raw[0] = 1e-20                      # degenerate: direction undefined
    raw[1, 0] = 3.0                     # ordinary vector along +x
    raw[2, 1] = -5.0                    # ordinary vector along -y

    out = models.normalise_spins_numpy(raw)
    norms = np.sqrt(out[:, 0] ** 2 + out[:, 1] ** 2)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert np.allclose(out[0, 0], 1.0) and np.allclose(out[0, 1], 0.0)
    assert np.allclose(out[1, 0], 1.0)
    assert np.allclose(out[2, 1], -1.0)


def test_torch_normalisation_contract():
    """The torch path keeps eps inside the sqrt to bound the gradient at the
    origin, so it is exactly unit for ordinary-magnitude vectors (all a trained
    decoder ever produces) and merely FINITE for degenerate ones.  That is the
    documented trade-off, and the test asserts exactly that rather than a
    precision the implementation does not promise."""
    ordinary = torch.tensor([[[[3.0]], [[4.0]]], [[[-0.1]], [[0.02]]]])
    norms = torch.sqrt(models.normalise_spins(ordinary)[:, 0] ** 2
                       + models.normalise_spins(ordinary)[:, 1] ** 2)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)

    # A vector at the eps floor is not unit, but must stay finite and bounded.
    degenerate = torch.zeros(1, 2, 1, 1)
    out = models.normalise_spins(degenerate)
    assert torch.isfinite(out).all()
    assert out.abs().max().item() <= 1.0 + 1e-6


def test_torch_normalisation_gradient_is_finite_at_the_origin():
    """The reason eps lives inside the sqrt: a bare sqrt has infinite
    derivative at zero and would NaN the backward pass."""
    raw = torch.zeros(1, 2, 2, 2, requires_grad=True)
    models.normalise_spins(raw).sum().backward()
    assert torch.isfinite(raw.grad).all()


def test_participation_ratio_counts_equally_weighted_dimensions():
    """PR = k exactly when k dimensions share the KL equally and the rest are
    zero -- that is the property that makes it an 'effective count'."""
    assert models.participation_ratio([1.0, 1.0, 1.0, 1.0]) == pytest.approx(4.0)
    assert models.participation_ratio([2.0, 2.0, 0.0, 0.0]) == pytest.approx(2.0)
    assert models.participation_ratio([5.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert models.participation_ratio([0.0, 0.0, 0.0, 0.0]) == 0.0


def test_participation_ratio_is_scale_invariant():
    """Doubling every KL does not change how many dimensions are active."""
    kl = [3.0, 1.0, 0.5, 0.1]
    assert models.participation_ratio(kl) == pytest.approx(
        models.participation_ratio([10 * v for v in kl]))


def test_participation_ratio_is_between_one_and_latent_dim():
    rng = np.random.default_rng(30)
    for _ in range(50):
        kl = rng.random(4) * rng.choice([0.01, 1.0, 100.0])
        assert 1.0 <= models.participation_ratio(kl) <= 4.0 + 1e-9


def test_participation_ratio_discriminates_where_the_threshold_does_not(config):
    """The motivating case, from the real L=16 sweep: at beta_kl=0.01 all four
    dimensions carry ~5 nats, and at beta_kl=10 two carry ~1.3 and two ~0.2.
    The 0.01-nat threshold calls both '4 active'; PR separates them."""
    threshold = config["models"]["vae"]["active_kl_threshold"]
    weak_regularisation = [5.512, 5.381, 5.165, 4.610]
    strong_regularisation = [1.355, 1.237, 0.208, 0.199]

    assert models.active_dimensions(weak_regularisation, threshold) == 4
    assert models.active_dimensions(strong_regularisation, threshold) == 4

    assert models.participation_ratio(weak_regularisation) > 3.9
    assert models.participation_ratio(strong_regularisation) < 3.0


# ---------------------------------------------------------------------------
# latent_dim as a sweep axis (follow-up experiment)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("latent_dim", [4, 8, 16, 32, 64])
def test_build_model_honours_a_latent_dim_override(config, latent_dim):
    for kind in ("ae", "vae"):
        model = models.build_model(kind, 16, config, latent_dim)
        assert model.latent_dim == latent_dim
        inputs = random_spins(2, 16, seed=40)
        with torch.no_grad():
            assert model.encode(inputs).shape == (2, latent_dim)
            assert model.reconstruct(inputs).shape == inputs.shape
    assert models.build_model("pca", 16, config, latent_dim).latent_dim == latent_dim


def test_latent_dim_override_changes_only_the_bottleneck(config):
    """The conv trunk must be identical across the latent_dim sweep, or the
    sweep would confound capacity with architecture."""
    small = models.build_model("vae", 16, config, 4)
    large = models.build_model("vae", 16, config, 64)
    shapes_small = [c.weight.shape for c in small.modules() if isinstance(c, torch.nn.Conv2d)]
    shapes_large = [c.weight.shape for c in large.modules() if isinstance(c, torch.nn.Conv2d)]
    assert shapes_small == shapes_large
    assert models.count_parameters(large) > models.count_parameters(small)


def test_default_latent_dim_is_unchanged_when_not_overridden(config):
    assert models.build_model("vae", 16, config).latent_dim == config["models"]["latent_dim"]
    assert models.build_model("vae", 16, config, None).latent_dim == config["models"]["latent_dim"]
