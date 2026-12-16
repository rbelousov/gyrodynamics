"""Simulator of the modified Brownian gyrator."""

from math import isqrt

import numpy as np


class Simulator:
    """Euler–Maruyama simulator in the custom units."""

    def __init__(
        self,
        *,
        k_y: float = 0.5,
        rho: float = 0.85,
        b: float = 0.0,
        b_y: float = 0.0,
        theta: float = 0.5,
        r: float = 1.0,
        a_x: float = 0.0,
        omega_x: float = 1.0,
        phi_x: float = 0.0,
        dt: float = 0.01,
        b_steps: int = 0,
        k_steps: int = 1000,
        seed: int | None = None,
    ):
        """Set the model and integration parameters.

        Args:
            k_y: Y stiffness in units of the x stiffness.
            rho: Dimensionless coupling of the harmonic potential.
            b: Feedback from x to y relative to the potential's cross stiffness.
            b_y: Feedback from y to itself in units of the x stiffness.
            theta: Y bath temperature divided by the x bath temperature.
            r: Y friction divided by the x friction.
            a_x: X drive amplitude in units of energy divided by length.
            omega_x: X angular drive frequency in inverse time units.
            phi_x: Initial drive phase in radians.
            dt: Integration step in Section III time units.
            b_steps: Number of integration steps to discard as burn-in.
            k_steps: Number of integration steps to record after burn-in.
            seed: Random seed for reproducible trajectories.
        """
        coupling = rho * np.sqrt(k_y)
        self._m_xx = 1.0
        self._m_xy = coupling
        self._m_yx = coupling * (1 - b) / r
        self._m_yy = (k_y - b_y) / r
        self._feedback_yx = coupling * b
        self._feedback_yy = b_y
        self._r = r
        self._noise_x = np.sqrt(2 * dt)
        self._noise_y = np.sqrt(2 * (theta / r) * dt)
        self._a_x = a_x
        self._omega_x = omega_x
        self._phi_x = phi_x
        self._dt = dt
        self._b_steps = b_steps
        self._k_steps = k_steps
        self._seed = seed

    def __call__(
        self, *, energy_fluxes: bool = False
    ) -> (
        tuple[np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float]]]
    ):
        """Simulate from the origin and return the x and y trajectories.

        Each array contains one sample per recorded step in Section III length units,
        plus the initial sample when burn-in is zero.

        Args:
            energy_fluxes: Also return a dictionary of ``(mean, standard_error)`` pairs
                for ``heat_x``, ``heat_y``, ``drive_power``, and ``feedback_power`` in
                Section III energy per time units. Heat is positive into the baths and
                work is positive into the system. The trapezoidal Stratonovich rule is
                applied to every recorded transition after burn-in. Standard errors use
                complete batches of ``floor(sqrt(k_steps))`` consecutive rates. With
                zero steps the means are NaN, and with fewer than two steps the errors
                are NaN.

        Raises:
            ValueError: If energy fluxes are requested with a nonpositive or nonfinite
                integration step.
        """
        rng = np.random.RandomState(self._seed)
        dt = self._dt
        b_steps = self._b_steps
        k_steps = self._k_steps
        if energy_fluxes and (not np.isfinite(dt) or dt <= 0):
            raise ValueError(
                "dt must be positive and finite to calculate energy fluxes"
            )

        x = 0.0
        y = 0.0

        offset = 1 if b_steps == 0 else 0
        x_traj = np.zeros(k_steps + offset)
        y_traj = np.zeros(k_steps + offset)
        rates = np.empty((k_steps, 4)) if energy_fluxes else None

        for step in range(b_steps + k_steps):
            time = step * dt
            drive = self._a_x * np.sin(self._omega_x * time + self._phi_x)
            drift_x = -self._m_xx * x - self._m_xy * y + drive
            drift_y = -self._m_yx * x - self._m_yy * y
            next_x = x + (dt * drift_x + self._noise_x * rng.standard_normal())
            next_y = y + (dt * drift_y + self._noise_y * rng.standard_normal())
            if step >= b_steps:
                index = step - b_steps
                x_traj[index + offset] = next_x
                y_traj[index + offset] = next_y
                if rates is not None:
                    next_time = (step + 1) * dt
                    next_drive = self._a_x * np.sin(
                        self._omega_x * next_time + self._phi_x
                    )
                    next_drift_x = (
                        -self._m_xx * next_x - self._m_xy * next_y + next_drive
                    )
                    next_drift_y = -self._m_yx * next_x - self._m_yy * next_y
                    feedback = self._feedback_yx * x + self._feedback_yy * y
                    next_feedback = (
                        self._feedback_yx * next_x + self._feedback_yy * next_y
                    )
                    velocity_x = (next_x - x) / dt
                    velocity_y = (next_y - y) / dt
                    # The y drift is the total force divided by the friction ratio.
                    rates[index] = (
                        0.5 * (drift_x + next_drift_x) * velocity_x,
                        0.5 * self._r * (drift_y + next_drift_y) * velocity_y,
                        0.5 * (drive + next_drive) * velocity_x,
                        0.5 * (feedback + next_feedback) * velocity_y,
                    )
            x, y = next_x, next_y

        if rates is None:
            return x_traj, y_traj

        means = rates.mean(axis=0) if k_steps else np.full(4, np.nan)
        standard_errors = np.full(4, np.nan)
        if k_steps >= 2:
            batch_size = isqrt(k_steps)
            batch_count = k_steps // batch_size
            batches = rates[: batch_count * batch_size].reshape(
                batch_count, batch_size, 4
            )
            standard_errors = batches.mean(axis=1).std(axis=0, ddof=1) / np.sqrt(
                batch_count
            )

        names = ("heat_x", "heat_y", "drive_power", "feedback_power")
        fluxes = {
            name: (float(mean), float(error))
            for name, mean, error in zip(names, means, standard_errors, strict=True)
        }
        return x_traj, y_traj, fluxes
