"""Rigid-DEM cohesion and rolling resistance used by true powder grains.

This is the contact augmentation from ``Adaptive_True_Powder_AoR`` extracted
into a reusable environment component.  PhysX supplies rigid contact and
Coulomb friction; this model supplies the calibrated short-range cohesion and
contact-gated rolling torque that PhysX rigid materials do not expose.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class RigidPowderContactModel:
    """Apply momentum-balanced cohesion and Coulomb rolling resistance."""

    def __init__(
        self,
        cloud,
        *,
        cohesion_bond_number: float,
        rolling_resistance_coefficient: float,
        dt_s: float,
        force_update_steps: int = 5,
        cohesion_cutoff_diameters: float = 1.35,
        cohesion_maximum_equivalent_contacts: float = 8.0,
        gravity_m_s2: float = 9.81,
    ) -> None:
        self.cloud = cloud
        self.bond_number = float(cohesion_bond_number)
        self.rolling = float(rolling_resistance_coefficient)
        self.radius = float(cloud.nominal_radius)
        self.update_steps = int(force_update_steps)
        self.dt_s = float(dt_s)
        self.gravity_m_s2 = float(gravity_m_s2)
        self.maximum_contacts = float(cohesion_maximum_equivalent_contacts)
        if self.bond_number < 0.0 or self.rolling < 0.0:
            raise ValueError("cohesion and rolling resistance must be non-negative")
        if self.update_steps <= 0 or self.dt_s <= 0.0:
            raise ValueError("force update interval must be positive")
        cutoff_diameters = float(cohesion_cutoff_diameters)
        if cutoff_diameters < 1.0:
            raise ValueError("cohesion_cutoff_diameters must be at least one")
        self.update_interval_s = self.update_steps * self.dt_s
        self.cohesion_range = (cutoff_diameters - 1.0) * 2.0 * self.radius
        self.cutoff = (
            2.0 * float(np.max(cloud.envelope_radii_m)) + self.cohesion_range
        )
        self._force_tensor: Any = None
        self._torque_tensor: Any = None
        self._updates = 0

    @property
    def enabled(self) -> bool:
        return self.bond_number > 0.0 or self.rolling > 0.0

    def invalidate(self) -> None:
        """Discard cached wrenches after reset or density changes."""

        self._force_tensor = None
        self._torque_tensor = None

    def set_parameters(
        self,
        *,
        cohesion_bond_number: float,
        rolling_resistance_coefficient: float,
    ) -> None:
        """Update the dimensionless DEM terms between episodes."""
        bond_number = float(cohesion_bond_number)
        rolling = float(rolling_resistance_coefficient)
        if not np.isfinite((bond_number, rolling)).all():
            raise ValueError("cohesion and rolling resistance must be finite")
        if bond_number < 0.0 or rolling < 0.0:
            raise ValueError("cohesion and rolling resistance must be non-negative")
        self.bond_number = bond_number
        self.rolling = rolling
        self.invalidate()

    def _update(self) -> None:
        from scipy.spatial import cKDTree

        positions = self.cloud.positions()
        velocities = self.cloud.velocities()
        forces = np.zeros((self.cloud.count, 3), dtype=np.float64)
        torques = np.zeros_like(forces)
        mass = float(self.cloud.grain_mass_kg)
        weight = mass * self.gravity_m_s2
        contacting = np.zeros(self.cloud.count, dtype=bool)

        pairs = cKDTree(positions).query_pairs(self.cutoff, output_type="ndarray")
        if pairs.size:
            first = pairs[:, 0]
            second = pairs[:, 1]
            delta = positions[second] - positions[first]
            distance = np.linalg.norm(delta, axis=1)
            valid = distance > 1.0e-12
            first = first[valid]
            second = second[valid]
            delta = delta[valid]
            distance = distance[valid]
            contact_distance = (
                self.cloud.envelope_radii_m[first]
                + self.cloud.envelope_radii_m[second]
            )
            contact_like = distance <= contact_distance + 0.1 * self.radius
            contacting[first[contact_like]] = True
            contacting[second[contact_like]] = True

            if self.bond_number > 0.0:
                cohesive = distance <= contact_distance + self.cohesion_range
                first_c = first[cohesive]
                second_c = second[cohesive]
                delta_c = delta[cohesive]
                distance_c = distance[cohesive]
                contact_c = contact_distance[cohesive]
                taper = np.ones_like(distance_c)
                outside = distance_c > contact_c
                taper[outside] = np.maximum(
                    0.0,
                    (
                        contact_c[outside]
                        + self.cohesion_range
                        - distance_c[outside]
                    )
                    / max(self.cohesion_range, 1.0e-12),
                )
                pair_force = (
                    delta_c
                    / distance_c[:, None]
                    * (self.bond_number * weight * taper)[:, None]
                )
                np.add.at(forces, first_c, pair_force)
                np.add.at(forces, second_c, -pair_force)
                force_norm = np.linalg.norm(forces, axis=1)
                maximum = self.maximum_contacts * self.bond_number * weight
                clip = force_norm > maximum
                forces[clip] *= (maximum / force_norm[clip])[:, None]

        if self.rolling > 0.0:
            angular_velocity = velocities[:, 3:6]
            angular_speed = np.linalg.norm(angular_velocity, axis=1)
            rotating = (angular_speed > 1.0e-5) & contacting
            maximum_torque = self.rolling * weight * self.radius
            nominal_inertia = 0.4 * mass * self.radius**2
            stopping_torque = (
                nominal_inertia * angular_speed / self.update_interval_s
            )
            torque_magnitude = np.minimum(maximum_torque, stopping_torque)
            torques[rotating] = (
                -angular_velocity[rotating]
                / angular_speed[rotating, None]
                * torque_magnitude[rotating, None]
            )

        self._force_tensor, self._torque_tensor = self.cloud.make_wrench_tensors(
            forces, torques
        )
        self._updates += 1

    def before_step(self, absolute_step: int) -> None:
        if not self.enabled:
            return
        if self._force_tensor is None or absolute_step % self.update_steps == 0:
            self._update()
        self.cloud.apply_wrench_tensors(self._force_tensor, self._torque_tensor)

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "cohesion_bond_number": self.bond_number,
            "rolling_resistance_coefficient": self.rolling,
            "force_update_steps": self.update_steps,
            "force_update_interval_s": self.update_interval_s,
            "force_update_count": self._updates,
        }
