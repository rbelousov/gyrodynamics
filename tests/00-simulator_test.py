"""Tests for the simulator of the modified Brownian gyrator."""

import numpy as np
import pytest

from gyrodynamics import Simulator


def test_first_smoke():
    """First-smoke test of the simulator."""
    simulator = Simulator(dt=0.1)
    simulator()


def test_section_three_trajectory():
    """Match two Euler–Maruyama updates in the paper's units."""
    dt = 0.1
    seed = 12
    simulator = Simulator(
        k_y=4.0,
        rho=0.3,
        b=1.5,
        b_y=1.0,
        theta=0.75,
        r=2.0,
        a_x=0.7,
        omega_x=3.0,
        phi_x=0.4,
        dt=dt,
        k_steps=2,
        seed=seed,
    )

    drift_matrix = np.array([[1.0, 0.6], [-0.15, 1.5]])
    diffusion = np.array([1.0, 0.375])
    noise = np.random.RandomState(seed).standard_normal((2, 2))
    expected = np.zeros((3, 2))
    for step, normal in enumerate(noise):
        state = expected[step]
        drive = np.array([0.7 * np.sin(3.0 * step * dt + 0.4), 0.0])
        expected[step + 1] = (
            state
            + dt * (drive - drift_matrix @ state)
            + np.sqrt(2 * diffusion * dt) * normal
        )

    np.testing.assert_allclose(np.column_stack(simulator()), expected)


def test_burn_in_preserves_trajectory_and_drive_phase():
    """Record the same updates as the corresponding full trajectory."""
    drive_and_seed = {"a_x": 0.7, "omega_x": 3.0, "phi_x": 0.4, "dt": 0.1, "seed": 12}
    full = Simulator(**drive_and_seed, k_steps=7)()
    after_burn_in = Simulator(**drive_and_seed, b_steps=3, k_steps=4)()

    np.testing.assert_array_equal(after_burn_in, np.asarray(full)[:, 4:])


def test_energy_flux_means_and_batch_standard_errors():
    """Use recorded endpoint forces and include the last step in the means."""
    dt = 0.1
    b_steps = 3
    k_steps = 10
    params = {
        "k_y": 4.0,
        "rho": 0.3,
        "b": 1.5,
        "b_y": 1.0,
        "theta": 0.75,
        "r": 2.0,
        "a_x": 0.7,
        "omega_x": 3.0,
        "phi_x": 0.4,
        "dt": dt,
        "seed": 12,
    }
    full_x, full_y = Simulator(**params, k_steps=b_steps + k_steps)()
    simulator = Simulator(**params, b_steps=b_steps, k_steps=k_steps)
    x_traj, y_traj, fluxes = simulator(energy_fluxes=True)
    np.testing.assert_array_equal((x_traj, y_traj), simulator())

    x, y = full_x[b_steps:], full_y[b_steps:]
    t = np.arange(b_steps, b_steps + k_steps + 1) * dt
    drive = 0.7 * np.sin(3.0 * t + 0.4)
    feedback = 0.9 * x + y
    forces = np.column_stack(
        (-x - 0.6 * y + drive, -0.6 * x - 4.0 * y + feedback, drive, feedback)
    )
    displacements = np.diff(np.column_stack((x, y, x, y)), axis=0)
    expected_rates = (forces[:-1] + forces[1:]) / 2 * displacements / dt
    names = ("heat_x", "heat_y", "drive_power", "feedback_power")
    assert set(fluxes) == set(names)
    means, errors = np.array([fluxes[name] for name in names]).T
    expected_batch_means = expected_rates[:9].reshape(3, 3, 4).mean(axis=1)
    np.testing.assert_allclose(means, expected_rates.mean(axis=0))
    np.testing.assert_allclose(
        errors, expected_batch_means.std(axis=0, ddof=1) / np.sqrt(3)
    )

    potential = 0.5 * (x**2 + 1.2 * x * y + 4.0 * y**2)
    for step, expected in enumerate(expected_rates):
        _, _, step_fluxes = Simulator(**params, b_steps=b_steps + step, k_steps=1)(
            energy_fluxes=True
        )
        heat_x, heat_y, drive_power, feedback_power = [
            step_fluxes[name][0] for name in names
        ]
        np.testing.assert_allclose(
            (heat_x, heat_y, drive_power, feedback_power), expected
        )
        np.testing.assert_allclose(
            dt * (drive_power + feedback_power - heat_x - heat_y),
            potential[step + 1] - potential[step],
        )


@pytest.mark.parametrize("k_steps", [0, 1])
def test_energy_flux_statistics_for_short_runs(k_steps):
    """Return NaNs for statistics that cannot be estimated."""
    x, y, fluxes = Simulator(k_steps=k_steps, seed=12)(energy_fluxes=True)

    assert x.size == y.size == k_steps + 1
    for mean, error in fluxes.values():
        assert bool(np.isfinite(mean)) == bool(k_steps)
        assert np.isnan(error)


def test_energy_fluxes_require_positive_dt():
    """Reject an undefined rate when the integration step is zero."""
    simulator = Simulator(dt=0, k_steps=1, seed=12)

    with pytest.raises(ValueError, match="dt must be positive and finite"):
        simulator(energy_fluxes=True)
