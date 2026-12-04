"""Audio sensor (4-mic TDOA) and audio beliefs (D-021, D-019)."""

import numpy as np
import pytest
from pydrake.all import RigidTransform, RollPitchYaw

from wimp.perception.audio_belief import AudioBelief3D
from wimp.perception.audio_sensor import (
    MIC_OFFSETS,
    SPEED_OF_SOUND,
    AudioEnvironment,
)

PHONE = np.array([2.85, -0.3, 0.4585])


def _noiseless(p_phone, seed=0):
    return AudioEnvironment(
        p_phone, np.random.default_rng(seed),
        base_tdoa_noise=0.0, dist_noise_scale=0.0, echo_prob=0.0,
    )


def _true_tdoa(X_WM, p):
    mics = np.array([X_WM.multiply(o) for o in MIC_OFFSETS])
    d = np.linalg.norm(mics - p, axis=1)
    return (d[1:] - d[0]) / SPEED_OF_SOUND, d


# ------------------------------------------------------------ geometry
def test_mic_array_geometry():
    assert MIC_OFFSETS.shape == (4, 3)
    np.testing.assert_allclose(MIC_OFFSETS[0], 0.0)
    np.testing.assert_allclose(np.linalg.norm(MIC_OFFSETS[1:], axis=1), 0.15)
    assert SPEED_OF_SOUND == pytest.approx(343.0)


def test_noiseless_tdoa_along_mic_axes_matches_analytic_values():
    d = 3.0
    env = _noiseless(np.array([d, 0.0, 0.0]))
    tdoa = env.listen(RigidTransform())
    assert tdoa.shape == (3,)
    expected = np.array([
        ((d - 0.15) - d) / SPEED_OF_SOUND,             # +x mic is closer
        (np.hypot(d, 0.15) - d) / SPEED_OF_SOUND,      # +y mic off axis
        (np.hypot(d, 0.15) - d) / SPEED_OF_SOUND,      # +z mic off axis
    ])
    np.testing.assert_allclose(tdoa, expected, rtol=0, atol=1e-15)


def test_noiseless_far_field_tdoa_encodes_direction():
    # Far source: t_k - t_0 ~ -(0.15 / c) * (u . e_k) for unit direction u.
    u = np.array([1.0, 2.0, 0.5])
    u /= np.linalg.norm(u)
    env = _noiseless(1000.0 * u)
    tdoa = env.listen(RigidTransform())
    np.testing.assert_allclose(tdoa, -0.15 / SPEED_OF_SOUND * u, rtol=2e-3)


def test_noiseless_tdoa_respects_mic_pose():
    rng = np.random.default_rng(1)
    for _ in range(20):
        X_WM = RigidTransform(
            RollPitchYaw(*rng.uniform(-np.pi, np.pi, 3)), rng.uniform(-4, 4, 3)
        )
        p = rng.uniform(-4, 4, 3)
        tdoa = _noiseless(p).listen(X_WM)
        expected, _ = _true_tdoa(X_WM, p)
        np.testing.assert_allclose(tdoa, expected, atol=1e-15)
        # Physically bounded by the baseline.
        assert np.all(np.abs(tdoa) <= 0.15 / SPEED_OF_SOUND + 1e-15)


# ----------------------------------------------------------- noise stats
def _errors(env, X_WM, p, n):
    expected, d = _true_tdoa(X_WM, p)
    return np.array([env.listen(X_WM) - expected for _ in range(n)]), d


def test_gaussian_noise_matches_configured_sigma_without_echoes():
    X_WM = RigidTransform([0.0, 0.0, 0.8])
    base, scale = 4e-5, 1.5e-5
    env = AudioEnvironment(PHONE, np.random.default_rng(2), base_tdoa_noise=base,
                           dist_noise_scale=scale, echo_prob=0.0)
    err, d = _errors(env, X_WM, PHONE, 4000)
    sigma = base + scale * d.mean()
    assert np.abs(err.mean()) < 0.1 * sigma
    np.testing.assert_allclose(err.std(axis=0), sigma, rtol=0.06)


def test_noise_grows_with_distance():
    near_p, far_p = np.array([0.5, 0.0, 0.8]), np.array([4.5, 0.0, 0.8])
    X_WM = RigidTransform([0.0, 0.0, 0.8])
    stds = []
    for p in (near_p, far_p):
        env = AudioEnvironment(p, np.random.default_rng(3), echo_prob=0.0)
        err, _ = _errors(env, X_WM, p, 3000)
        stds.append(err.std())
    assert stds[1] > 1.5 * stds[0]


def test_default_noise_includes_echo_outliers_at_configured_rate():
    X_WM = RigidTransform([0.0, 0.0, 0.8])
    env = AudioEnvironment(PHONE, np.random.default_rng(4))
    err, d = _errors(env, X_WM, PHONE, 6000)
    sigma = 4e-5 + 1.5e-5 * d.mean()
    # Mixture variance: sigma^2 + p_echo * echo_std^2 (defaults 0.15, 2e-4).
    expected_var = sigma**2 + 0.15 * (2e-4) ** 2
    assert err.var() == pytest.approx(expected_var, rel=0.12)
    # Heavy tails: a pure Gaussian puts ~6e-5 of samples beyond 4 sigma;
    # echoes (2.3x wider here, 15% of readings) put ~1.7% there.
    frac_far = np.mean(np.abs(err) > 4 * sigma)
    assert 0.005 < frac_far < 0.05


def test_listen_is_reproducible_with_seed():
    X_WM = RigidTransform([1.0, 1.0, 0.8])
    a = AudioEnvironment(PHONE, np.random.default_rng(7))
    b = AudioEnvironment(PHONE, np.random.default_rng(7))
    for _ in range(5):
        np.testing.assert_array_equal(a.listen(X_WM), b.listen(X_WM))


def test_true_error_and_position_is_copied():
    p = PHONE.copy()
    env = AudioEnvironment(p, np.random.default_rng(0))
    p[:] = 0.0  # caller mutation must not move the hidden source
    assert env.true_error(PHONE) == pytest.approx(0.0)
    assert env.true_error(PHONE + [0.3, 0.4, 0.0]) == pytest.approx(0.5)
    assert isinstance(env.true_error(np.zeros(3)), float)


# -------------------------------------------------------- AudioBelief3D
def _listen_poses():
    """Mic poses the robot visits while searching (gripper ~0.8 m up)."""
    out = []
    for x, y, yaw in [(-3.5, 0.0, 0.0), (-1.5, 2.0, -0.5), (0.0, -2.5, 1.0),
                      (-2.0, -1.0, 0.3), (0.5, 3.0, -1.2), (-0.5, 0.5, 0.0)]:
        out.append(RigidTransform(RollPitchYaw(0.0, 0.3, yaw), [x, y, 0.8]))
    return out


def test_belief_grid_shape_and_uniform_prior():
    bel = AudioBelief3D()
    assert bel.points.shape[1] == 3
    assert bel.prob.shape == (len(bel.points),)
    assert bel.prob.sum() == pytest.approx(1.0)
    assert np.allclose(bel.prob, bel.prob[0])
    assert bel.points[:, :2].min() == pytest.approx(-5.0)
    assert bel.points[:, :2].max() == pytest.approx(5.0)


def test_belief_concentrates_on_source_with_noiseless_readings():
    env = _noiseless(PHONE)
    bel = AudioBelief3D()
    _, std0 = bel.estimate()
    for X_WM in _listen_poses():
        bel.update(X_WM, env.listen(X_WM))
        assert bel.prob.sum() == pytest.approx(1.0)
        assert np.all(bel.prob >= 0)
    est, std = bel.estimate()
    assert std < 0.5 * std0
    assert np.linalg.norm(est[:2] - PHONE[:2]) < 0.15
    near = np.linalg.norm(bel.points[:, :2] - PHONE[:2], axis=1) < 1.0
    assert bel.prob[near].sum() > 0.95


def test_belief_concentrates_near_source_with_default_noise():
    """Noisy readings (D-021 defaults): localization is coarse (~1 m), but
    over several seeds the posterior should clearly favour the phone."""
    errs, near_mass = [], []
    for seed in range(6):
        env = AudioEnvironment(PHONE, np.random.default_rng(seed))
        bel = AudioBelief3D()
        for X_WM in _listen_poses() * 2:
            bel.update(X_WM, env.listen(X_WM))
        est, _ = bel.estimate()
        errs.append(env.true_error(est))
        near = np.linalg.norm(bel.points[:, :2] - PHONE[:2], axis=1) < 1.0
        near_mass.append(bel.prob[near].sum())
        prior_near = near.mean()
    assert np.median(errs) < 1.3
    assert max(errs) < 2.5  # uniform-prior mean is ~3 m away
    assert np.mean(near_mass) > 10 * prior_near
    assert sum(m > 0.3 for m in near_mass) >= 4


def test_local_box_refinement_localizes_within_decimeters():
    coarse = AudioBelief3D()
    clean = _noiseless(PHONE)
    for X_WM in _listen_poses():
        coarse.update(X_WM, clean.listen(X_WM))
    center, _ = coarse.estimate()
    fine = AudioBelief3D.from_local_box(center)
    assert fine.prob.sum() == pytest.approx(1.0)
    assert np.all(fine.points[:, 2] >= 0.0)
    assert np.all(np.abs(fine.points[:, :2] - center[:2]) <= 0.5 + 1e-9)
    assert np.all(np.abs(PHONE[:2] - center[:2]) <= 0.5)
    close = [RigidTransform(RollPitchYaw(0.0, 0.3, yaw),
                            [PHONE[0] - 0.8 * np.cos(yaw), PHONE[1] - 0.8 * np.sin(yaw), 0.8])
             for yaw in np.linspace(-0.6, 0.6, 6)]
    # Noiseless close listens: the 2.5 cm grid pins the source down.
    exact = AudioBelief3D.from_local_box(center)
    for X_WM in close:
        exact.update(X_WM, clean.listen(X_WM))
    est, _ = exact.estimate()
    assert np.linalg.norm(est - PHONE) < 0.05
    # Noisy close listens (D-021 defaults): decimetre-level over seeds.
    errs = []
    for seed in range(8):
        fine = AudioBelief3D.from_local_box(center)
        env = AudioEnvironment(PHONE, np.random.default_rng(seed))
        for X_WM in close:
            fine.update(X_WM, env.listen(X_WM))
        est, _ = fine.estimate()
        errs.append(np.linalg.norm(est[:2] - PHONE[:2]))
    assert np.median(errs) < 0.25
    assert max(errs) < 0.8


def test_belief_survives_a_single_outlier_measurement():
    env = _noiseless(PHONE)
    bel = AudioBelief3D()
    poses = _listen_poses()
    for X_WM in poses:
        bel.update(X_WM, env.listen(X_WM))
    # A wildly wrong reading must not wipe out the belief.
    bel.update(poses[0], np.array([4e-4, -4e-4, 4e-4]))
    assert np.all(np.isfinite(bel.prob)) and bel.prob.sum() == pytest.approx(1.0)
    est, _ = bel.estimate()
    assert np.linalg.norm(est[:2] - PHONE[:2]) < 1.0


def test_snapshot_returns_copy():
    bel = AudioBelief3D(resolution=0.5)
    prob, est, std = bel.snapshot()
    prob[:] = 0.0
    assert bel.prob.sum() == pytest.approx(1.0)
    assert est.shape == (3,) and std > 0


# -------------------------------------------- belief over NBV cells (D-019)
def test_audio_cell_likelihood_peaks_at_source_cell():
    from wimp.audio_visual_fetch import audio_cell_likelihood

    rng = np.random.default_rng(13)
    cells = np.column_stack([rng.uniform(-4, 4, 500), rng.uniform(-4, 4, 500),
                             rng.choice([0.0, 0.45], 500)])
    src = 123
    X_WM = RigidTransform(RollPitchYaw(0.0, 0.3, 0.4), [-1.0, 0.5, 0.8])
    tdoa = _noiseless(cells[src]).listen(X_WM)
    lik = audio_cell_likelihood(cells, X_WM, tdoa)
    assert lik.shape == (500,)
    assert np.all(lik > 0)  # outlier floor keeps every cell alive
    assert int(np.argmax(lik)) == src
    assert lik.max() == pytest.approx(1.0 - 0.02 + 0.02 / 500)


@pytest.mark.parametrize("noisy", [False, True])
def test_audio_visual_cell_belief_concentrates_near_phone(surface_cells, noisy):
    from wimp.audio_visual_fetch import audio_cell_likelihood
    from wimp.NBV_Selection import apply_audio_likelihood

    near = np.linalg.norm(surface_cells[:, :2] - PHONE[:2], axis=1) < 1.0
    seeds = range(6) if noisy else [0]
    masses, map_errs = [], []
    for seed in seeds:
        env = (AudioEnvironment(PHONE, np.random.default_rng(seed)) if noisy
               else _noiseless(PHONE))
        b = np.full(len(surface_cells), 1.0 / len(surface_cells))
        for X_WM in _listen_poses() * 2:
            b = apply_audio_likelihood(
                b, audio_cell_likelihood(surface_cells, X_WM, env.listen(X_WM))
            )
        assert b.sum() == pytest.approx(1.0)
        masses.append(b[near].sum())
        map_errs.append(np.linalg.norm(surface_cells[np.argmax(b), :2] - PHONE[:2]))
    if noisy:
        assert np.median(map_errs) < 1.3
        assert np.mean(masses) > 10 * near.mean()
    else:
        assert masses[0] > 0.95 and map_errs[0] < 0.15
