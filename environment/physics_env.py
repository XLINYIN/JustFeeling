"""Isaac Lab DirectRLEnv for spoon-based powder weighing.

Import this module only after Isaac Lab's AppLauncher has created the
SimulationApp. The standalone SpoonSimulation module must not be imported here.
"""

from __future__ import annotations

import math
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import carb.settings
import numpy as np
import omni.kit.app
import omni.usd
import torch
import warp as wp
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics import PhysxCfg, PhysxManager

from .contact_pair_friction import SURFACE_FIELDS, bind_contact_pair_friction, inspect_contact_pair_friction, resolve_contact_pair_friction
from .action_protocol import decode_powder_action
from .precision_objective import compute_precision_objective
from .action_protocol import action_history
from .policy_motion import PolicyMotion, plan_policy_motion
from .motion_controller import (
    MotionCommand,
    MotionKind,
    RuckigMotionController,
)
from .powder_particles import create_powder_particles
from .rigid_powder_contact import RigidPowderContactModel
from .rigid_powder_particles import (
    RigidPowderCloud,
    create_rigid_powder,
    make_spoon_block_grain_poses,
    nominal_sphere_mass_kg,
)
from .refill_protocol import make_refill_state, validate_refill_seeds


def _extrinsic_xyz_to_quat(rpy: np.ndarray) -> np.ndarray:
    """Convert extrinsic XYZ Euler angles to an Isaac Lab 3 XYZW quaternion."""
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.asarray(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        dtype=np.float64,
    )


def _quat_multiply_xyzw(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Compose two active-rotation quaternions stored as XYZW."""
    lx, ly, lz, lw = map(float, left)
    rx, ry, rz, rw = map(float, right)
    result = np.asarray(
        (
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        ),
        dtype=np.float64,
    )
    return result / np.linalg.norm(result)


def _rotate_vector_xyzw(
    quaternion: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    """Rotate a 3-vector by an XYZW quaternion."""
    q_xyz = np.asarray(quaternion[:3], dtype=np.float64)
    q_w = float(quaternion[3])
    vector = np.asarray(vector, dtype=np.float64)
    twice_cross = 2.0 * np.cross(q_xyz, vector)
    return vector + q_w * twice_cross + np.cross(q_xyz, twice_cross)


def _gf_matrix_pose_xyzw(matrix: Gf.Matrix4d) -> tuple[np.ndarray, np.ndarray]:
    """Extract position and an XYZW quaternion from a USD transform."""
    translation = matrix.ExtractTranslation()
    quaternion = matrix.ExtractRotationQuat()
    imaginary = quaternion.GetImaginary()
    position = np.asarray(tuple(translation), dtype=np.float64)
    orientation = np.asarray(
        (
            imaginary[0],
            imaginary[1],
            imaginary[2],
            quaternion.GetReal(),
        ),
        dtype=np.float64,
    )
    return position, orientation / np.linalg.norm(orientation)


@configclass
class PowderCfg:
    """Adaptive true-powder rigid-grain parameters in SI units."""

    center: tuple[float, float, float] = (-0.017, 0.0, 1.0052)
    size: tuple[float, float, float] = (0.036, 0.005, 0.0024)
    block_bottom_z: float = 1.0040
    particle_radius: float = 0.0003
    particle_count: int = 1300
    density: float = 2000.0
    # Numerical mass scaling used by the 0.6 mm AoR calibration.
    numerical_mass_scale: float = 5.0
    shape: str = "sphere_trimer_mix"
    trimer_fraction: float = 0.12
    lobe_radius_scale: float = 0.85
    lobe_center_separation_scale: float = 0.80
    initial_jitter_radius_fraction: float = 0.04
    contact_surface_static_friction: float | None = None
    contact_surface_dynamic_friction: float | None = None
    static_friction: float = 0.80
    dynamic_friction: float = 0.56
    restitution: float = 0.0
    linear_damping: float = 0.04
    angular_damping: float = 1.50
    cohesion_bond_number: float = 0.20
    rolling_resistance_coefficient: float = 0.08
    dem_force_update_steps: int = 5
    cohesion_cutoff_diameters: float = 1.35
    cohesion_maximum_equivalent_contacts: float = 8.0
    # Legacy PBD names remain only so the preserved comparison class parses.
    friction: float = 0.8
    particle_friction_scale: float = 1.0
    damping: float = 0.04
    gravity_scale: float = 1.0
    cohesion: float = 0.2
    adhesion: float = 0.0
    particle_adhesion_scale: float = 1.0
    adhesion_offset_scale: float = 0.0
    spacing_scale: float = 3.20
    color: tuple[float, float, float] = (0.92, 0.58, 0.12)


@configclass
class PowderWeighingEnvCfg(DirectRLEnvCfg):
    """Configuration for the powder weighing task."""

    seed: int = 20260829
    decimation = 4
    episode_length_s = 10.0
    # [speed_fraction, incline_fraction]; fixed shake distance and terminal Roll.
    action_space = 2
    max_policy_actions: int = 10
    observation_space = 8
    state_space = 0

    # The reference rigid-grain calibration is defined at 1000 Hz.
    sim: SimulationCfg = SimulationCfg(
        dt=0.001,
        # Render at 50 Hz in headed runs while preserving the calibrated
        # 1000 Hz rigid-grain physics rate.  Rendering at every RL step would
        # request 250 frames/s and unnecessarily reduce wall-clock speed.
        render_interval=20,
        use_fabric=True,
        physics=PhysxCfg(),
        physics_prim_path="/World/physicsScene",
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4,
        env_spacing=0.25,
        replicate_physics=False,
    )

    usd_path: str = str(Path(__file__).resolve().parent / "assets" / "727demo.usd")
    source_spoon_path: str = "/World/SimSpoon"
    spoon_path: str = "/World/envs/env_0/SimSpoon"
    powder_root_path: str = "/World/envs/env_0/Powder"
    physics_scene_path: str = "/World/physicsScene"
    enable_ground_plane: bool = True
    ground_plane_path: str = "/World/GroundPlane"
    ground_plane_z: float = 0.0
    ground_plane_size: tuple[float, float] = (2.0, 2.0)

    initial_spoon_position: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # Keep the spoon tip slightly raised so the initial grain block does not
    # continuously leak from the spoon before the first policy action.
    # The large-spoon USD bowl extends along local +X: negative pitch raises
    # its tip.  Store the physical 3-degree tip-up pose as -3 degrees.
    initial_spoon_rpy_degrees: tuple[float, float, float] = (0.0, -3.0, 0.0)
    debug_camera_eye: tuple[float, float, float] = (0.12, 0.08, 1.08)
    debug_camera_target: tuple[float, float, float] = (-0.017, 0.0, 1.002)

    #勺中心点位置限制
    #虽然放的很宽但其实只有X轴会动，其他的不会
    position_lower: tuple[float, float, float] = (-0.5, -0.3, 0.9)
    position_upper: tuple[float, float, float] = (0.5, 0.3, 1.1)

    #旋转角度限制
    rotation_lower_degrees: tuple[float, float, float] = (-60.0, -60.0, -60.0)
    rotation_upper_degrees: tuple[float, float, float] = (60.0, 60.0, 60.0)

    # A macro action executes a complete Ruckig motion primitive at sim.dt,
    # then holds the final pose for this amount of simulated time.
    macro_settle_time_s: float = 0.5
    policy_end_roll_degrees: float = 5.0
    roll_settle_time_s: float = 0.1
    roll_speed_factor: float = 0.15
    policy_incline_speed_factor: float = 0.15
    # Restore is a fixed stabilization motion, not a learned release action.
    restore_speed_factor: float = 0.15
    initial_drop_settle_time_s: float = 0.5
    initial_preparation_roll_degrees: float = 15.0
    initial_preparation_roll_speed_factor: float = 0.25
    # Optional auto preparation occurs only once all vector slots are done.
    # The trainer leaves slots inactive until its next complete batch reset.
    auto_prepare_resets: bool = False
    macro_max_env_steps: int = 6000
    # Franka Research 3 FCI Cartesian interface limits.  Ruckig applies the
    # action speed factor to velocity, acceleration and jerk together.
    ruckig_max_velocity: tuple[float, ...] = (
        3.0,
        3.0,
        3.0,
        2.5,
        2.5,
        2.5,
    )
    ruckig_max_acceleration: tuple[float, ...] = (
        9.0,
        9.0,
        9.0,
        17.0,
        17.0,
        17.0,
    )
    ruckig_max_jerk: tuple[float, ...] = (
        4500.0,
        4500.0,
        4500.0,
        8500.0,
        8500.0,
        8500.0,
    )

    powder: PowderCfg = PowderCfg()

    # The target is configured in kg, while the asymmetric tolerances are
    # configured in mg for convenient command-line tuning.
    target_mass_kg: float = 300.0e-6
    # When enabled, each reset samples a new target in this range
    # (expressed in the same simulated mass units as target_mass_kg).
    randomize_target_mass: bool = True
    target_mass_range_mg: tuple[float, float] = (200.0, 400.0)
    # Sample remaining-mass targets only after preparation has measured M0.
    # This reference stays fixed throughout the complete weighing task.
    target_ratio_range: tuple[float, float] = (0.20, 0.70)
    use_target_ratio: bool = True
    # Optional independent RNG seed for target sampling.  A negative value
    # keeps the historical behavior of deriving it from ``seed``.  The
    # distributed trainer supplies a batch-specific value so rebuilding an
    # environment cannot replay the same target sequence.
    target_seed: int = -1
    success_tolerance_ratio: float = 0.03
    upper_tolerance_mass_mg: float = 20.0
    lower_tolerance_mass_mg: float = 20.0

    # Optional per-environment values assigned before rigid geometry is
    # authored.  The trainer uses this to keep each environment in one of the
    # workbook's fixed trimer-fraction groups.
    powder_parameter_overrides_by_env: tuple[dict[str, Any], ...] = ()

    reward_mass_error_weight: float = 1.0
    reward_flatness_weight: float = 0.1
    reward_flatness_reference_m: float = 0.001
    reward_success_bonus: float = 1.0
    reward_overshoot_penalty: float = 2.0
    reward_progress_weight: float = 1.0
    reward_step_cost: float = 0.02
    reward_precision_bonus: float = 2.0
    reward_overshoot_error_weight: float = 1.0
    reward_timeout_penalty: float = 2.0
    reward_timeout_error_weight: float = 1.0
    reward_step_drop_limit: float = 0.40
    reward_step_drop_weight: float = 2.0


@dataclass
class PowderMetrics:
    """Powder information made available to the reward implementation."""

    particle_positions_world: tuple[torch.Tensor, ...]
    particle_positions_spoon: tuple[torch.Tensor, ...]
    on_spoon_mask: tuple[torch.Tensor, ...]
    on_spoon_heights: tuple[torch.Tensor, ...]
    particle_mass_kg: float
    mass_on_spoon_kg: torch.Tensor
    total_mass_kg: torch.Tensor
    mean_height_m: torch.Tensor
    std_height_m: torch.Tensor
    min_height_m: torch.Tensor
    max_height_m: torch.Tensor


RewardFunction = Callable[["PowderWeighingDirectEnv", PowderMetrics], torch.Tensor]


class PowderWeighingDirectEnv(DirectRLEnv):
    """Single-environment DirectRLEnv for PBD powder weighing."""

    cfg: PowderWeighingEnvCfg
    _MACRO_IDLE = "idle"
    _MACRO_MOVING = "moving"
    _MACRO_SETTLING = "settling"
    _MACRO_READY = "ready"

    _MATERIAL_ATTRS = {
        "friction": "CreateFrictionAttr",
        "particle_friction_scale": "CreateParticleFrictionScaleAttr",
        "damping": "CreateDampingAttr",
        "gravity_scale": "CreateGravityScaleAttr",
        "cohesion": "CreateCohesionAttr",
        "adhesion": "CreateAdhesionAttr",
        "particle_adhesion_scale": "CreateParticleAdhesionScaleAttr",
        "adhesion_offset_scale": "CreateAdhesionOffsetScaleAttr",
    }
    _GEOMETRY_PARAMETERS = {
        "center",
        "size",
        "particle_radius",
        "spacing_scale",
    }

    def __init__(
        self,
        cfg: PowderWeighingEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        if cfg.scene.num_envs != 1:
            raise ValueError(
                "Current PBD implementation supports num_envs=1. "
                "Each clone needs its own particle system and material."
            )
        self._reward_function: RewardFunction | None = None
        self._material_randomization: dict[str, tuple[float, float]] = {}
        self._rng = np.random.default_rng()
        self._metrics_step = -1
        self._last_metrics: PowderMetrics | None = None
        self._motion_controller: RuckigMotionController | None = None
        self._macro_phase = self._MACRO_IDLE
        self._macro_command: MotionCommand | None = None
        self._macro_settle_physics_steps = 0
        self._macro_settle_counter = 0
        self._macro_completion_latch = False
        self._defer_macro_evaluation = False
        self._cached_policy_observation: torch.Tensor | None = None
        self._previous_mass_on_spoon_kg: torch.Tensor | None = None
        self._last_policy_action: torch.Tensor | None = None
        self._spoon_root_transform_op: UsdGeom.XformOp | None = None
        super().__init__(cfg, render_mode, **kwargs)
        self._last_policy_action = torch.zeros(
            (self.num_envs, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self._success = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self._overshoot = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self._motion_controller = RuckigMotionController(
            initial_pose=np.concatenate(
                (self._spoon_position, self._spoon_rpy)
            ),
            control_dt=float(self.cfg.sim.dt),
            position_lower=self.cfg.position_lower,
            position_upper=self.cfg.position_upper,
            rotation_lower=np.deg2rad(self.cfg.rotation_lower_degrees),
            rotation_upper=np.deg2rad(self.cfg.rotation_upper_degrees),
            max_velocity=self.cfg.ruckig_max_velocity,
            max_acceleration=self.cfg.ruckig_max_acceleration,
            max_jerk=self.cfg.ruckig_max_jerk,
        )
        self._initialize_spoon_physics_view()
        self.sim.set_camera_view(
            eye=list(self.cfg.debug_camera_eye),
            target=list(self.cfg.debug_camera_target),
        )
        print(
            "[Powder] Debug camera aimed at the spoon: "
            f"eye={self.cfg.debug_camera_eye}; "
            f"target={self.cfg.debug_camera_target}",
            flush=True,
        )
    def step(self, action: torch.Tensor):
        """Execute Incline, Shake, pitch restoration, then a fixed terminal Roll.

        Continuous speed/angle action; the terminal Roll uses a fixed amplitude.
        """
        normalized_action = action.detach().to(
            device=self.device,
            dtype=torch.float32,
        )
        expected_shape = (self.num_envs, 2)
        if tuple(normalized_action.shape) != expected_shape:
            raise ValueError(
                f"policy action must have shape {expected_shape}, "
                f"received {tuple(normalized_action.shape)}"
            )
        decoded = decode_powder_action(
            normalized_action[0].cpu().numpy()
        )
        self._last_policy_action.copy_(torch.tensor([action_history(row) for row in normalized_action.detach().cpu().numpy()], device=self.device))

        default_pitch_degrees = float(
            self.cfg.initial_spoon_rpy_degrees[1]
        )
        stages = (
            (
                MotionKind.INCLINE,
                decoded.shake_incline_degrees,
                float(self.cfg.policy_incline_speed_factor),
                0.0,
                False,
            ),
            (
                MotionKind.SHAKE,
                -decoded.shake_distance_m,
                decoded.shake_speed_factor,
                0.0,
                False,
            ),
            (
                MotionKind.INCLINE,
                default_pitch_degrees,
                float(self.cfg.restore_speed_factor),
                None,
                False,
            ),
            (
                MotionKind.ROLL,
                float(self.cfg.policy_end_roll_degrees),
                float(self.cfg.roll_speed_factor),
                float(self.cfg.macro_settle_time_s),
                True,
            ),
        )

        result = None
        stage_records: list[dict[str, Any]] = []
        for kind, amplitude, speed_factor, settle_time, evaluate in stages:
            result = self.step_macro(
                kind=kind,
                amplitude=amplitude,
                speed_factor=speed_factor,
                settle_time_s=settle_time,
                evaluate=evaluate,
            )
            _, _, terminated, truncated, extras = result
            stage_records.append(dict(extras["macro_action"]))
            if bool(torch.any(terminated | truncated).item()):
                break

        if result is None:
            raise RuntimeError("composite policy action executed no stages")
        observations, rewards, terminated, truncated, extras = result
        extras = dict(extras)
        extras["composite_action"] = {
            "normalized": normalized_action[0].cpu().tolist(),
            "shake_distance_m": decoded.shake_distance_m,
            "shake_speed_factor": decoded.shake_speed_factor,
            "shake_incline_degrees": decoded.shake_incline_degrees,
            "roll_amplitude_degrees": float(self.cfg.policy_end_roll_degrees),
            "roll_ignored": False,
            "restore_speed_factor": float(self.cfg.restore_speed_factor),
            "default_pitch_degrees": default_pitch_degrees,
            "internal_env_steps": sum(
                int(stage["internal_env_steps"]) for stage in stage_records
            ),
            "simulated_time_s": sum(
                float(stage["simulated_time_s"]) for stage in stage_records
            ),
            "stages": stage_records,
            "completed": len(stage_records) == len(stages),
        }
        return observations, rewards, terminated, truncated, extras

    def _setup_scene(self) -> None:
        self._configure_particle_usd_readback()
        stage = omni.usd.get_context().get_stage()
        usd_path = str(Path(self.cfg.usd_path).resolve())
        if not Path(usd_path).is_file():
            raise FileNotFoundError(usd_path)
        asset_bytes = Path(usd_path).read_bytes()
        print(
            "[PowderParallel] spoon asset "
            f"path={usd_path} bytes={len(asset_bytes)} "
            f"sha256={hashlib.sha256(asset_bytes).hexdigest()[:16]}",
            flush=True,
        )

        self._configure_particle_physics_scene(stage)
        self._spawn_ground_plane(stage)

        spoon_prim = stage.DefinePrim(self.cfg.spoon_path, "Xform")
        spoon_prim.GetReferences().AddReference(
            usd_path,
            self.cfg.source_spoon_path,
        )

        light_cfg = sim_utils.DomeLightCfg(
            intensity=1500.0,
            color=(0.75, 0.75, 0.75),
        )
        light_cfg.func("/World/Light", light_cfg)

        self._powder_points = create_powder_particles(
            stage=stage,
            physics_scene_path=self.cfg.physics_scene_path,
            root_path=self.cfg.powder_root_path,
            **self.get_powder_parameters(),
        )
        # Give Kit a stage-update tick after authoring the raw PhysX particle
        # schemas. The standalone simulator does this before Play; without
        # it, a later SimulationContext start can miss the particle set.
        omni.kit.app.get_app().update()
        self._initial_particle_positions = tuple(
            Gf.Vec3f(*position)
            for position in self._powder_points.GetPointsAttr().Get()
        )
        self._initial_particle_velocities = tuple(
            Gf.Vec3f(0.0) for _ in self._initial_particle_positions
        )

        self._spoon_position = np.asarray(
            self.cfg.initial_spoon_position,
            dtype=np.float64,
        )
        self._spoon_rpy = np.deg2rad(
            np.asarray(self.cfg.initial_spoon_rpy_degrees, dtype=np.float64)
        )
        self._spoon_view = None
        self._spoon_indices = None
        self._author_initial_spoon_pose(stage, spoon_prim)
        self._configure_spoon_rigid_body(stage, spoon_prim)

    @staticmethod
    def _configure_particle_usd_readback() -> None:
        """Keep simulated PBD positions synchronized back to UsdGeom.Points.

        Isaac Lab's CUDA PhysX backend enables suppressReadback while creating
        SimulationContext. This environment reads per-particle positions from
        USD, so readback must be restored before the first simulation reset,
        when PhysX parses the particle set.
        """
        settings = carb.settings.get_settings()
        settings.set_bool("/physics/suppressReadback", False)
        settings.set_bool("/physics/updateToUsd", True)
        settings.set_bool("/physics/updateParticlesToUsd", True)
        settings.set_bool("/physics/updateVelocitiesToUsd", True)
        print(
            "[Powder] Direct-GPU readback suppression disabled; "
            "particle Physics-to-USD synchronization enabled.",
            flush=True,
        )

    def _spawn_ground_plane(self, stage) -> None:
        """Spawn an optional static collection plane for spilled powder."""
        if not self.cfg.enable_ground_plane:
            return
        if stage.GetPrimAtPath(self.cfg.ground_plane_path).IsValid():
            print(
                "[Powder] Reusing existing ground plane: "
                f"{self.cfg.ground_plane_path}",
                flush=True,
            )
            return
        ground_cfg = sim_utils.GroundPlaneCfg(
            size=self.cfg.ground_plane_size,
        )
        ground_cfg.func(
            self.cfg.ground_plane_path,
            ground_cfg,
            translation=(0.0, 0.0, float(self.cfg.ground_plane_z)),
        )
        print(
            "[Powder] Static ground plane spawned: "
            f"path={self.cfg.ground_plane_path}; "
            f"z={self.cfg.ground_plane_z}; "
            f"size={self.cfg.ground_plane_size}",
            flush=True,
        )

    def _configure_particle_physics_scene(self, stage) -> None:
        """Explicitly enable the GPU PhysX features required by PBD."""
        meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        if meters_per_unit <= 0.0:
            raise ValueError(f"Invalid stage metersPerUnit: {meters_per_unit}")
        scene = UsdPhysics.Scene.Get(stage, self.cfg.physics_scene_path)
        if not scene:
            scene = UsdPhysics.Scene.Define(
                stage,
                self.cfg.physics_scene_path,
            )
        scene_prim = scene.GetPrim()
        physx_scene = PhysxSchema.PhysxSceneAPI.Get(
            stage,
            self.cfg.physics_scene_path,
        )
        if not physx_scene:
            physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)

        physx_scene.CreateEnableGPUDynamicsAttr().Set(True)
        physx_scene.CreateBroadphaseTypeAttr().Set("GPU")
        physx_scene.CreateSolverTypeAttr().Set("TGS")
        physx_scene.CreateMinPositionIterationCountAttr().Set(12)
        physx_scene.CreateMinVelocityIterationCountAttr().Set(3)
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81 / meters_per_unit)
        print(
            "[TruePowder] Physics scene configured for GPU rigid grains: "
            f"{self.cfg.physics_scene_path}; "
            f"metersPerUnit={meters_per_unit}; "
            f"gravityMagnitude={9.81 / meters_per_unit}",
            flush=True,
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # The public step() decodes and starts the macro action before the
        # internal DirectRLEnv physics steps begin.
        return

    def _apply_action(self) -> None:
        if self._macro_phase == self._MACRO_MOVING:
            if self._motion_controller is None:
                raise RuntimeError("Ruckig motion controller is unavailable")
            pose, motion_finished = self._motion_controller.update()
            self._spoon_position = pose[:3].copy()
            self._spoon_rpy = pose[3:].copy()
            self._write_spoon_pose()
            if motion_finished:
                self._begin_macro_settling()
            return

        if self._macro_phase == self._MACRO_SETTLING:
            # Reauthor the unchanged kinematic target while PhysX continues to
            # advance the particles under gravity and contact.
            self._write_spoon_pose()
            self._macro_settle_counter += 1
            if (
                self._macro_settle_counter
                >= self._macro_settle_physics_steps
            ):
                self._macro_phase = self._MACRO_READY
                self._macro_completion_latch = True
            return

        if self._macro_phase == self._MACRO_READY:
            self._write_spoon_pose()
            return

        # Idle is only reached between macro actions. Keep the kinematic body
        # synchronized if a caller advances the base environment directly.
        self._write_spoon_pose()

    @property
    def macro_action_phase(self) -> str:
        """Return idle, moving, settling, or ready."""
        return self._macro_phase

    @property
    def macro_action_complete(self) -> bool:
        """Whether the active macro action is ready for final evaluation."""
        return self._macro_phase == self._MACRO_READY

    def finish_macro_action(self) -> None:
        """Acknowledge a manually advanced macro action after evaluation."""
        if self._macro_phase != self._MACRO_READY:
            raise RuntimeError(
                "a macro action can only be finished from the ready phase"
            )
        self._macro_phase = self._MACRO_IDLE
        self._macro_command = None
        self._macro_completion_latch = False

    def start_macro_action(
        self,
        kind: str | MotionKind,
        amplitude: float = 0.0,
        speed_factor: float = 0.05,
        *,
        settle_time_s: float | None = None,
    ) -> None:
        """Start a non-blocking Shake, Incline, Roll, or Settle action.

        ``amplitude`` is expressed in metres for Shake. Incline interprets it
        as an absolute target pitch in degrees, while Roll uses it as a
        relative oscillation angle in degrees. Physics is advanced later by
        normal environment steps; this method only initializes the Ruckig
        target queue.
        """
        if self._macro_phase != self._MACRO_IDLE:
            raise RuntimeError(
                f"cannot start a macro action while phase={self._macro_phase}"
            )
        if self._motion_controller is None:
            raise RuntimeError("Ruckig motion controller is unavailable")

        motion_kind = (
            kind
            if isinstance(kind, MotionKind)
            else MotionKind(str(kind).lower())
        )
        settle_time = (
            float(self.cfg.macro_settle_time_s)
            if settle_time_s is None
            else float(settle_time_s)
        )
        if not math.isfinite(settle_time) or settle_time < 0.0:
            raise ValueError("settle_time_s must be non-negative and finite")

        self._macro_command = MotionCommand(
            kind=motion_kind,
            amplitude=float(amplitude),
            speed_factor=float(speed_factor),
        )
        self._macro_settle_physics_steps = int(
            math.ceil(settle_time / float(self.cfg.sim.dt))
        )
        self._macro_settle_counter = 0
        self._macro_completion_latch = False
        self._motion_controller.reset(
            np.concatenate((self._spoon_position, self._spoon_rpy))
        )
        motion_finished = self._motion_controller.start(
            self._macro_command
        )
        if motion_finished:
            self._begin_macro_settling()
        else:
            self._macro_phase = self._MACRO_MOVING
        print(
            "[Powder] Macro action started: "
            f"kind={motion_kind.value}, amplitude={amplitude}, "
            f"speed_factor={speed_factor}, settle_time_s={settle_time}",
            flush=True,
        )

    def step_macro(
        self,
        kind: str | MotionKind,
        amplitude: float = 0.0,
        speed_factor: float = 0.05,
        *,
        settle_time_s: float | None = None,
        max_env_steps: int | None = None,
        evaluate: bool = True,
    ):
        """Execute one primitive, optionally deferring task evaluation.

        ``evaluate=False`` is used by intermediate stages of the composite
        policy action. Those stages advance physics but keep the cached policy
        observation and produce zero task reward; episode timeout remains
        active.
        """
        previous_defer = self._defer_macro_evaluation
        self._defer_macro_evaluation = not evaluate
        try:
            return self._execute_macro_action(
                kind=kind,
                amplitude=amplitude,
                speed_factor=speed_factor,
                settle_time_s=settle_time_s,
                max_env_steps=max_env_steps,
            )
        finally:
            self._defer_macro_evaluation = previous_defer

    def _execute_macro_action(
        self,
        kind: str | MotionKind,
        amplitude: float = 0.0,
        speed_factor: float = 0.05,
        *,
        settle_time_s: float | None = None,
        max_env_steps: int | None = None,
    ):
        """Execute one complete motion primitive and return its transition.

        Internally the base DirectRLEnv continues to advance at its normal
        control rate. Intermediate observations are cached and intermediate
        rewards are zero, so full particle readback occurs only after the
        Ruckig motion and settling period have completed.
        """
        self.start_macro_action(
            kind,
            amplitude,
            speed_factor,
            settle_time_s=settle_time_s,#这里用none的停机时间 在start macro action中会被再用cli参数中的停机时间
        )
        step_limit = (
            int(self.cfg.macro_max_env_steps)
            if max_env_steps is None
            else int(max_env_steps)
        )
        if step_limit <= 0:
            self._cancel_macro_action()
            raise ValueError("max_env_steps must be positive")

        zero_action = torch.zeros(
            (self.num_envs, 2),
            dtype=torch.float32,
            device=self.device,
        )
        last_result = None
        completed = False
        internal_steps = 0
        for internal_steps in range(1, step_limit + 1):
            last_result = super().step(zero_action)
            _, _, terminated, truncated, _ = last_result #因为是0动作推进去占位的 所以obs reward和extra info都是占位符
            #只有最后一次的 obs和reward代表动作执行完成后的结果
            completed = self._macro_completion_latch
            episode_ended = bool(
                torch.any(terminated | truncated).item()
            )
            if completed or episode_ended:
                break
        else:
            self._cancel_macro_action()
            raise RuntimeError(
                "macro action did not finish within "
                f"{step_limit} environment steps"
            )

        if last_result is None:
            self._cancel_macro_action()
            raise RuntimeError("macro action produced no environment step")

        observations, rewards, terminated, truncated, extras = last_result
        extras = dict(extras)
        extras["macro_action"] = {
            "kind": (
                self._macro_command.kind.value
                if self._macro_command is not None
                else str(kind)
            ),
            "amplitude": float(amplitude),
            "speed_factor": float(speed_factor),
            "internal_env_steps": internal_steps,
            "simulated_time_s": (
                internal_steps
                * float(self.cfg.sim.dt)
                * int(self.cfg.decimation)
            ),
            "completed": completed,
        }
        if completed:
            if self._macro_phase == self._MACRO_READY:
                self.finish_macro_action()
            else:
                # A terminal transition can reset the environment before
                # DirectRLEnv.step returns, leaving the phase already idle.
                self._macro_completion_latch = False
        return observations, rewards, terminated, truncated, extras

    def _begin_macro_settling(self) -> None:
        self._macro_settle_counter = 0
        if self._macro_settle_physics_steps <= 0:
            self._macro_phase = self._MACRO_READY
            self._macro_completion_latch = True
        else:
            self._macro_phase = self._MACRO_SETTLING

    def _cancel_macro_action(
        self,
        *,
        preserve_completion: bool = False,
    ) -> None:
        self._macro_phase = self._MACRO_IDLE
        self._macro_command = None
        self._macro_settle_counter = 0
        if not preserve_completion:
            self._macro_completion_latch = False
        if self._motion_controller is not None:
            self._motion_controller.reset(
                np.concatenate((self._spoon_position, self._spoon_rpy))
            )

    def _author_initial_spoon_pose(self, stage, spoon_prim) -> None:
        """Author the initial root pose before PhysX parses the stage."""
        xformable = UsdGeom.Xformable(spoon_prim)
        source_local_matrix = xformable.GetLocalTransformation()
        if isinstance(source_local_matrix, tuple):
            source_local_matrix = source_local_matrix[0]
        source_scale = np.asarray(
            tuple(Gf.Transform(source_local_matrix).GetScale()),
            dtype=np.float64,
        )
        if (
            source_scale.shape != (3,)
            or not np.all(np.isfinite(source_scale))
            or np.any(np.abs(source_scale) < 1.0e-12)
        ):
            raise RuntimeError(
                f"Invalid referenced spoon root scale: {source_scale}"
            )
        self._spoon_root_scale = source_scale

        orientation = _extrinsic_xyz_to_quat(self._spoon_rpy)
        transform = Gf.Transform()
        transform.SetScale(Gf.Vec3d(*map(float, source_scale)))
        transform.SetRotation(
            Gf.Rotation(
                Gf.Quatd(
                    float(orientation[3]),
                    Gf.Vec3d(*map(float, orientation[:3])),
                )
            )
        )
        transform.SetTranslation(
            Gf.Vec3d(*map(float, self._spoon_position))
        )

        op_name = "xformOp:transform:powderController"
        op_attribute = spoon_prim.GetAttribute(op_name)
        if op_attribute:
            transform_op = UsdGeom.XformOp(op_attribute)
        else:
            transform_op = xformable.AddTransformOp(
                UsdGeom.XformOp.PrecisionDouble,
                "powderController",
            )
        self._spoon_root_transform_op = transform_op
        transform_op.Set(transform.GetMatrix())
        # Replace the referenced root's position and orientation while
        # retaining the asset-authored scale used by its collision geometry.
        xformable.SetXformOpOrder([transform_op], False)
        print(
            "[Powder] Spoon root pose authored with preserved scale: "
            f"{source_scale.tolist()}",
            flush=True,
        )

    def _report_spoon_colliders(self, stage, spoon_prim) -> None:
        """Print the collision schemas actually composed into the RL stage."""
        collision_prims = [
            prim
            for prim in Usd.PrimRange(spoon_prim)
            if prim.HasAPI(UsdPhysics.CollisionAPI)
        ]
        if not collision_prims:
            raise RuntimeError(
                "No UsdPhysics.CollisionAPI prim was composed under "
                f"{self.cfg.spoon_path!r}."
            )

        enabled_count = 0
        descriptions = []
        for prim in collision_prims:
            collision_api = UsdPhysics.CollisionAPI(prim)
            enabled = collision_api.GetCollisionEnabledAttr().Get()
            enabled = True if enabled is None else bool(enabled)
            enabled_count += int(enabled)
            mesh_collision_api = UsdPhysics.MeshCollisionAPI.Get(
                stage,
                prim.GetPath(),
            )
            approximation = (
                mesh_collision_api.GetApproximationAttr().Get()
                if mesh_collision_api
                else None
            )
            descriptions.append(
                f"{prim.GetPath()} "
                f"(type={prim.GetTypeName()}, enabled={enabled}, "
                f"approximation={approximation or 'n/a'})"
            )
        if enabled_count == 0:
            raise RuntimeError(
                "All collision prims under the spoon are disabled."
            )
        print(
            "[Powder] Spoon collision schemas: "
            f"{enabled_count}/{len(collision_prims)} enabled.",
            flush=True,
        )
        for description in descriptions:
            print(f"[Powder]   collider={description}", flush=True)

    def _configure_spoon_rigid_body(self, stage, spoon_prim) -> None:
        """Find the spoon body, make it kinematic, and cache its root offset."""
        self._report_spoon_colliders(stage, spoon_prim)
        rigid_body_prims = [
            prim
            for prim in Usd.PrimRange(spoon_prim)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if not rigid_body_prims:
            rigid_body_api = UsdPhysics.RigidBodyAPI.Apply(spoon_prim)
            rigid_body_prim = spoon_prim
        elif len(rigid_body_prims) == 1:
            rigid_body_prim = rigid_body_prims[0]
            rigid_body_api = UsdPhysics.RigidBodyAPI(rigid_body_prim)
        else:
            paths = [str(prim.GetPath()) for prim in rigid_body_prims]
            raise RuntimeError(
                "The spoon reference must contain exactly one rigid body; "
                f"found {len(paths)}: {paths}"
            )
        rigid_body_api.CreateRigidBodyEnabledAttr().Set(True)
        rigid_body_api.CreateKinematicEnabledAttr().Set(True)
        self._spoon_rigid_body_path = str(rigid_body_prim.GetPath())

        root_matrix = UsdGeom.Xformable(
            spoon_prim
        ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        body_matrix = UsdGeom.Xformable(
            rigid_body_prim
        ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        root_position, root_orientation = _gf_matrix_pose_xyzw(root_matrix)
        body_position, body_orientation = _gf_matrix_pose_xyzw(body_matrix)
        root_orientation_inverse = root_orientation.copy()
        root_orientation_inverse[:3] *= -1.0
        self._spoon_body_position_b = _rotate_vector_xyzw(
            root_orientation_inverse,
            body_position - root_position,
        )
        self._spoon_body_orientation_b = _quat_multiply_xyzw(
            root_orientation_inverse,
            body_orientation,
        )

    def _initialize_spoon_physics_view(self) -> None:
        """Create a view from Isaac Lab's already initialized PhysX backend."""
        simulation_view = PhysxManager.get_physics_sim_view()
        if simulation_view is None:
            raise RuntimeError(
                "Isaac Lab did not initialize its PhysX simulation view."
            )
        self._spoon_view = simulation_view.create_rigid_body_view(
            self._spoon_rigid_body_path
        )
        if self._spoon_view.count != 1 or not self._spoon_view.check():
            raise RuntimeError(
                "Failed to create a valid one-body PhysX view for the spoon "
                f"at {self._spoon_rigid_body_path!r}."
            )
        # Disabling suppressReadback makes this rigid-body tensor view use
        # host memory even though the PBD solver itself still runs on CUDA.
        # PhysX reports host memory as device ordinal -1.
        self._spoon_tensor_device = "cpu"
        self._spoon_indices = wp.array(
            np.asarray([0], dtype=np.int32),
            dtype=wp.int32,
            device=self._spoon_tensor_device,
        )
        self._write_spoon_pose(teleport=True)
        print(
            "[Powder] Kinematic spoon PhysX view ready: "
            f"{self._spoon_rigid_body_path}; "
            f"tensor_device={self._spoon_tensor_device}; "
            f"usd_visual_sync="
            f"{self._spoon_rigid_body_path == self.cfg.spoon_path}",
            flush=True,
        )

    def _spoon_body_pose(self) -> wp.array:
        root_orientation = _extrinsic_xyz_to_quat(self._spoon_rpy)
        body_position = self._spoon_position + _rotate_vector_xyzw(
            root_orientation,
            self._spoon_body_position_b,
        )
        body_orientation = _quat_multiply_xyzw(
            root_orientation,
            self._spoon_body_orientation_b,
        )
        pose = np.concatenate((body_position, body_orientation))
        return wp.array(
            pose.astype(np.float32, copy=False).reshape(1, 7),
            dtype=wp.transformf,
            device=self._spoon_tensor_device,
        )

    def _write_spoon_pose(self, *, teleport: bool = False) -> None:
        # During DirectRLEnv construction the first reset can occur before the
        # tensor view is created. The initial USD pose has already been authored.
        if self._spoon_view is None:
            return
        pose = self._spoon_body_pose().view(wp.float32)
        if teleport:
            self._spoon_view.set_transforms(pose, self._spoon_indices)
        else:
            self._spoon_view.set_kinematic_targets(
                pose,
                self._spoon_indices,
            )
        self._sync_spoon_visual_pose()

    def _sync_spoon_visual_pose(self) -> None:
        """Keep the custom root Xform op synchronized for USD rendering.

        PhysX tensor kinematic targets move the simulated body, but transform
        readback does not reliably update the custom matrix op authored by this
        environment. When the rigid body is the spoon root itself, writing the
        same desired pose to that op keeps rendering and collision motion
        aligned without changing the controller state.
        """
        if (
            self._spoon_root_transform_op is None
            or self._spoon_rigid_body_path != self.cfg.spoon_path
        ):
            return

        orientation = _extrinsic_xyz_to_quat(self._spoon_rpy)
        transform = Gf.Transform()
        transform.SetScale(
            Gf.Vec3d(*map(float, self._spoon_root_scale))
        )
        transform.SetRotation(
            Gf.Rotation(
                Gf.Quatd(
                    float(orientation[3]),
                    Gf.Vec3d(*map(float, orientation[:3])),
                )
            )
        )
        transform.SetTranslation(
            Gf.Vec3d(*map(float, self._spoon_position))
        )
        self._spoon_root_transform_op.Set(transform.GetMatrix())

    def _get_observations(self) -> dict[str, torch.Tensor]:
        if (
            (
                self._macro_phase != self._MACRO_READY
                or self._defer_macro_evaluation
            )
            and self._cached_policy_observation is not None
        ):
            return {"policy": self._cached_policy_observation}

        metrics = self.get_powder_metrics()
        current_mass = metrics.mass_on_spoon_kg.reshape(self.num_envs)
        target_mass_value = max(float(self.cfg.target_mass_kg), 1.0e-12)
        target_mass = torch.full(
            (self.num_envs,),
            target_mass_value,
            dtype=torch.float32,
            device=self.device,
        )
        if self._previous_mass_on_spoon_kg is None:
            normalized_mass_change = torch.zeros_like(current_mass)
        else:
            normalized_mass_change = (
                current_mass - self._previous_mass_on_spoon_kg
            ) / target_mass_value

        if self._last_policy_action is None:
            last_action = torch.zeros(
                (self.num_envs, 3),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            last_action = self._last_policy_action

        policy_observation = torch.cat(
            (
                current_mass.unsqueeze(-1),
                target_mass.unsqueeze(-1),
                normalized_mass_change.unsqueeze(-1),
                last_action,
            ),
            dim=-1,
        )
        self._previous_mass_on_spoon_kg = current_mass.clone()
        self._cached_policy_observation = policy_observation
        return {"policy": policy_observation}

    def _get_rewards(self) -> torch.Tensor:
        if (
            self._macro_phase != self._MACRO_READY
            or self._defer_macro_evaluation
        ):
            return torch.zeros(
                self.num_envs,
                dtype=torch.float32,
                device=self.device,
            )

        metrics = self.get_powder_metrics()
        if self._reward_function is None:
            reward = self._compute_custom_reward(metrics)
        else:
            reward = self._reward_function(self, metrics)
        reward = torch.as_tensor(
            reward,
            dtype=torch.float32,
            device=self.device,
        ).reshape(-1)
        if reward.numel() != 1:
            raise ValueError("Reward function must return one scalar")
        return reward

    def _compute_custom_reward(self, metrics: PowderMetrics) -> torch.Tensor:
        """Reward accurate weighing while mildly favoring a level powder bed."""
        target_mass = max(float(self.cfg.target_mass_kg), 1.0e-12)
        flatness_reference = max(
            float(self.cfg.reward_flatness_reference_m),
            1.0e-12,
        )

        mass_error = torch.abs(
            metrics.mass_on_spoon_kg - target_mass
        ) / target_mass
        flatness_penalty = metrics.std_height_m / flatness_reference

        reward = (
            -float(self.cfg.reward_mass_error_weight) * mass_error
            -float(self.cfg.reward_flatness_weight) * flatness_penalty
            +float(self.cfg.reward_success_bonus) * self._success.float()
            -float(self.cfg.reward_overshoot_penalty)
            * self._overshoot.float()
        )
        return reward.reshape(self.num_envs)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        task_ended = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        if self._macro_phase != self._MACRO_READY:
            return task_ended, torch.zeros_like(task_ended)

        time_out = (
            self.episode_length_buf
            >= self.max_episode_length - 1
        )
        if self._defer_macro_evaluation:
            return task_ended, time_out

        metrics = self.get_powder_metrics()
        mass = metrics.mass_on_spoon_kg.reshape(1)
        mass_mg = mass * 1.0e6
        target_mg = float(self.cfg.target_mass_kg) * 1.0e6
        upper = target_mg + float(self.cfg.upper_tolerance_mass_mg)
        lower = target_mg - float(self.cfg.lower_tolerance_mass_mg)

        success = (mass_mg >= lower) & (mass_mg <= upper)
        overshoot = mass_mg < lower

        terminated = success | overshoot
        self._success = success
        self._overshoot = overshoot
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        super()._reset_idx(env_ids)
        self._randomize_powder_material()
        self._spoon_position = np.asarray(
            self.cfg.initial_spoon_position,
            dtype=np.float64,
        )
        self._spoon_rpy = np.deg2rad(
            np.asarray(self.cfg.initial_spoon_rpy_degrees, dtype=np.float64)
        )
        self._cancel_macro_action(preserve_completion=True)
        self._write_spoon_pose(teleport=True)
        self._restore_particle_block()
        self._last_metrics = None
        self._metrics_step = -1
        self._cached_policy_observation = None
        self._previous_mass_on_spoon_kg = None
        if self._last_policy_action is not None:
            self._last_policy_action.zero_()
        self._success.zero_()
        self._overshoot.zero_()

    def _restore_particle_block(self) -> None:
        """Restore every PBD particle to the authored block at zero velocity.

        ``sim.use_fabric=False`` and particle USD readback are required by this
        environment. Under that data flow PhysX listens to changes on the
        ``UsdGeom.Points`` position and velocity attributes, so writing both
        arrays resets the live particle set without reconstructing the stage.
        """
        prim = self._powder_points.GetPrim()
        if not prim.IsValid():
            raise RuntimeError("Powder particle prim is invalid during reset")

        points_attr = self._powder_points.GetPointsAttr()
        velocities_attr = self._powder_points.GetVelocitiesAttr()
        if not points_attr.Set(list(self._initial_particle_positions)):
            raise RuntimeError("Failed to restore powder particle positions")
        if not velocities_attr.Set(list(self._initial_particle_velocities)):
            raise RuntimeError("Failed to clear powder particle velocities")

        restored_positions = points_attr.Get()
        restored_velocities = velocities_attr.Get()
        expected_count = len(self._initial_particle_positions)
        if (
            restored_positions is None
            or restored_velocities is None
            or len(restored_positions) != expected_count
            or len(restored_velocities) != expected_count
        ):
            raise RuntimeError(
                "Powder particle reset produced an incomplete particle block"
            )

    def set_reward_function(
        self,
        reward_function: RewardFunction | None,
    ) -> None:
        """Install a reward callback; None uses _compute_custom_reward."""
        self._reward_function = reward_function

    def get_powder_parameters(self) -> dict[str, Any]:
        """Return all powder parameters as a plain dictionary."""
        powder = self.cfg.powder
        return {
            "center": powder.center,
            "size": powder.size,
            "particle_radius": powder.particle_radius,
            "density": powder.density,
            "friction": powder.friction,
            "particle_friction_scale": powder.particle_friction_scale,
            "damping": powder.damping,
            "gravity_scale": powder.gravity_scale,
            "cohesion": powder.cohesion,
            "adhesion": powder.adhesion,
            "particle_adhesion_scale": powder.particle_adhesion_scale,
            "adhesion_offset_scale": powder.adhesion_offset_scale,
            "spacing_scale": powder.spacing_scale,
            "color": powder.color,
        }

    def set_powder_material_parameters(self, **parameters: float) -> None:
        """Update PBD material values without reconstructing the particles."""
        allowed = set(self._MATERIAL_ATTRS) | {"density"}
        unknown = set(parameters) - allowed
        if unknown:
            geometry = unknown & self._GEOMETRY_PARAMETERS
            if geometry:
                raise RuntimeError(
                    f"{sorted(geometry)} require environment reconstruction"
                )
            raise KeyError(f"Unknown powder parameters: {sorted(unknown)}")

        stage = omni.usd.get_context().get_stage()
        material_path = f"{self.cfg.powder_root_path}/ParticleMaterial"
        material = PhysxSchema.PhysxPBDMaterialAPI.Get(stage, material_path)
        if not material:
            raise RuntimeError(f"PBD material not found: {material_path}")

        for name, raw_value in parameters.items():
            value = float(raw_value)
            minimum = (
                -math.inf
                if name == "gravity_scale"
                else np.finfo(float).tiny
                if name == "density"
                else 0.0
            )
            if not math.isfinite(value) or value < minimum:
                raise ValueError(f"{name} has an invalid value: {value}")
            if name == "density":
                material.CreateDensityAttr().Set(value)
                UsdPhysics.MassAPI.Apply(
                    self._powder_points.GetPrim()
                ).CreateDensityAttr().Set(value)
            else:
                getattr(material, self._MATERIAL_ATTRS[name])().Set(value)
            setattr(self.cfg.powder, name, value)

    def set_powder_randomization(
        self,
        ranges: dict[str, tuple[float, float]],
    ) -> None:
        """Set uniform material-parameter ranges sampled at every reset."""
        for name, bounds in ranges.items():
            if name not in self._MATERIAL_ATTRS and name != "density":
                raise KeyError(f"{name} is not a runtime material parameter")
            low, high = map(float, bounds)
            if (
                (name != "gravity_scale" and low < 0.0)
                or high < low
                or not np.isfinite([low, high]).all()
            ):
                raise ValueError(f"Invalid range for {name}: {bounds}")
        self._material_randomization = dict(ranges)

    def _randomize_powder_material(self) -> None:
        if self._material_randomization:
            self.set_powder_material_parameters(
                **{
                    name: self._rng.uniform(low, high)
                    for name, (low, high) in self._material_randomization.items()
                }
            )

    def get_powder_metrics(
        self,
        force_refresh: bool = False,
    ) -> PowderMetrics:
        """Return mass on spoon and all on-spoon particle heights."""
        current_step = int(self.common_step_counter)
        if (
            not force_refresh
            and self._last_metrics is not None
            and self._metrics_step == current_step
        ):
            return self._last_metrics

        points_value = self._powder_points.GetPointsAttr().Get()
        if points_value is None:
            raise RuntimeError(
                "Particle positions unavailable; keep sim.use_fabric=False"
            )
        positions_world = torch.as_tensor(
            np.asarray(points_value, dtype=np.float32).copy(),
            dtype=torch.float32,
            device=self.device,
        )
        positions_spoon = self._world_to_spoon(positions_world)
        on_spoon = positions_world[:, 2] >= 0.94#相较于原始位置坠落6厘米铁定离开勺子了
        heights = positions_spoon[on_spoon, 2]

        # PowderParticles sets solid_rest_offset equal to particle_radius.
        # PhysX derives solid-particle mass from the corresponding rest-volume
        # cube: density * (2 * solid_rest_offset)^3.
        solid_rest_offset = self.cfg.powder.particle_radius
        particle_mass = (
            self.cfg.powder.density
            * 8.0
            * solid_rest_offset**3
        )
        mass_on_spoon = on_spoon.sum().to(torch.float32) * particle_mass
        total_mass = positions_world.shape[0] * particle_mass
        if heights.numel() == 0:
            zero = torch.zeros((), dtype=torch.float32, device=self.device)
            mean_height = std_height = min_height = max_height = zero
        else:
            mean_height = heights.mean()
            std_height = heights.std(unbiased=False)
            min_height = heights.min()
            max_height = heights.max()

        metrics = PowderMetrics(
            particle_positions_world=positions_world,
            particle_positions_spoon=positions_spoon,
            on_spoon_mask=on_spoon,
            on_spoon_heights=heights,
            particle_mass_kg=particle_mass,
            mass_on_spoon_kg=mass_on_spoon,
            total_mass_kg=total_mass,
            mean_height_m=mean_height,
            std_height_m=std_height,
            min_height_m=min_height,
            max_height_m=max_height,
        )
        self._last_metrics = metrics
        self._metrics_step = current_step
        return metrics

    def _world_to_spoon(self, positions_world: torch.Tensor) -> torch.Tensor:
        orientation = _extrinsic_xyz_to_quat(self._spoon_rpy)
        x, y, z, w = map(float, orientation)
        rotation = torch.tensor(
            (
                (
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ),
                (
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ),
                (
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ),
            ),
            dtype=torch.float32,
            device=self.device,
        )
        origin = torch.as_tensor(
            self._spoon_position,
            dtype=torch.float32,
            device=self.device,
        )
        return (positions_world - origin) @ rotation


# Keep the original implementation available for comparison inside this
# intentionally separate project copy.  The public name below is rebound to
# the vectorized implementation after its definition.
SinglePowderWeighingDirectEnv = PowderWeighingDirectEnv


class ParallelPowderWeighingDirectEnv(DirectRLEnv):
    """Vector environment with independent weighing trajectories on one PhysX clock."""

    cfg: PowderWeighingEnvCfg
    _MACRO_IDLE = "idle"
    _MACRO_MOVING = "moving"
    _MACRO_SETTLING = "settling"
    _MACRO_READY = "ready"
    _MATERIAL_ATTRS: dict[str, str] = {}
    _GEOMETRY_PARAMETERS = {
        "particle_radius",
        "particle_count",
        "shape",
        "trimer_fraction",
        "lobe_radius_scale",
        "lobe_center_separation_scale",
        "spacing_scale",
        "initial_jitter_radius_fraction",
    }

    def __init__(
        self,
        cfg: PowderWeighingEnvCfg,
        render_mode: str | None = None,
        **kwargs,
    ):
        requested_envs = int(cfg.scene.num_envs)
        if requested_envs <= 0:
            raise ValueError("scene.num_envs must be positive")
        target_low_mg, target_high_mg = map(
            float, cfg.target_mass_range_mg
        )
        if (
            not np.isfinite(target_low_mg)
            or not np.isfinite(target_high_mg)
            or target_low_mg <= 0.0
            or target_high_mg < target_low_mg
        ):
            raise ValueError(
                "target_mass_range_mg must be finite and satisfy "
                "0 < low <= high"
            )

        self._reward_function: RewardFunction | None = None
        self._material_randomization: dict[str, tuple[float, float]] = {}
        self._rng = np.random.default_rng(cfg.seed)
        target_seed = int(cfg.seed) if int(cfg.target_seed) < 0 else int(cfg.target_seed)
        self._target_rng = np.random.default_rng(target_seed)
        self._metrics_step = -1
        self._last_metrics: PowderMetrics | None = None
        self._defer_macro_evaluation = False
        self._initial_preparation_active = False
        self._pending_initial_preparation = np.ones(
            requested_envs, dtype=np.bool_
        )
        self._cached_policy_observation: torch.Tensor | None = None
        self._previous_mass_on_spoon_kg: torch.Tensor | None = None
        self._previous_mass_valid: torch.Tensor | None = None
        self._last_policy_action: torch.Tensor | None = None
        self._target_masses_kg = np.full(
            requested_envs, float(cfg.target_mass_kg), dtype=np.float64
        )
        self._angle_of_repose_degrees = np.zeros(
            requested_envs, dtype=np.float64
        )

        self._env_origins = self._make_env_origins(
            requested_envs,
            float(cfg.scene.env_spacing),
        )
        base_position = np.asarray(
            cfg.initial_spoon_position, dtype=np.float64
        )
        base_rpy = np.deg2rad(
            np.asarray(cfg.initial_spoon_rpy_degrees, dtype=np.float64)
        )
        self._spoon_positions = self._env_origins + base_position
        self._spoon_rpys = np.repeat(
            base_rpy.reshape(1, 3), requested_envs, axis=0
        )

        self._rigid_powder_clouds: list[RigidPowderCloud] = []
        self._initial_grain_poses: list[np.ndarray] = []
        self._initial_grain_velocities: list[np.ndarray] = []
        # Explicit collector seeds are consumed once by the corresponding reset.
        # Ordinary task resets retain the authored baseline unless opted in.
        self._next_refill_seeds: dict[int, int] = {}
        self._last_refill_seed_by_env: list[int | None] = [
            None
        ] * requested_envs
        self._rigid_contact_models: list[RigidPowderContactModel] = []
        self._contact_step_by_env = [0] * requested_envs
        self._policy_plans: list[PolicyMotion] | None = None
        self._policy_tick = 0
        self._policy_end_states: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._spoon_paths: list[str] = []
        self._powder_root_paths: list[str] = []
        self._material_paths: list[str] = []
        self._spoon_material_paths: list[str] = []
        self._spoon_rigid_body_paths: list[str] = []
        self._spoon_root_transform_ops: list[UsdGeom.XformOp | None] = []
        self._spoon_root_scales: list[np.ndarray] = []
        self._spoon_body_positions_b: list[np.ndarray] = []
        self._spoon_body_orientations_b: list[np.ndarray] = []
        self._spoon_views: list[Any | None] = [None] * requested_envs
        self._spoon_tensor_device: str | None = None
        self._spoon_indices: Any = None
        self._motion_controllers: list[RuckigMotionController | None] = [
            None
        ] * requested_envs
        self._macro_phases = [self._MACRO_IDLE] * requested_envs
        self._macro_commands: list[MotionCommand | None] = [None] * requested_envs
        self._macro_settle_physics_steps = np.zeros(
            requested_envs, dtype=np.int64
        )
        self._macro_settle_counters = np.zeros(
            requested_envs, dtype=np.int64
        )
        self._macro_completion_latches = np.zeros(
            requested_envs, dtype=np.bool_
        )
        self._runtime_powder_parameters = [
            self._base_powder_parameters(cfg)
            for _ in range(requested_envs)
        ]
        overrides = tuple(cfg.powder_parameter_overrides_by_env)
        if overrides:
            if len(overrides) != requested_envs:
                raise ValueError(
                    "powder_parameter_overrides_by_env must match num_envs"
                )
            for parameters, environment_overrides in zip(
                self._runtime_powder_parameters, overrides, strict=True
            ):
                parameters.update(dict(environment_overrides))

        super().__init__(cfg, render_mode, **kwargs)

        for env_id, cloud in enumerate(self._rigid_powder_clouds):
            cloud.initialize_physics_view()
            self._initial_grain_poses.append(cloud.poses())
            self._initial_grain_velocities.append(
                np.zeros((cloud.count, 6), dtype=np.float64)
            )
            self._rigid_contact_models.append(
                RigidPowderContactModel(
                    cloud,
                    cohesion_bond_number=self._runtime_powder_parameters[
                        env_id
                    ]["cohesion_bond_number"],
                    rolling_resistance_coefficient=(
                        self._runtime_powder_parameters[env_id][
                            "rolling_resistance_coefficient"
                        ]
                    ),
                    dt_s=float(cfg.sim.dt),
                    force_update_steps=cfg.powder.dem_force_update_steps,
                    cohesion_cutoff_diameters=(
                        cfg.powder.cohesion_cutoff_diameters
                    ),
                    cohesion_maximum_equivalent_contacts=(
                        cfg.powder.cohesion_maximum_equivalent_contacts
                    ),
                )
            )

        self._last_policy_action = torch.zeros(
            (self.num_envs, 3), dtype=torch.float32, device=self.device
        )
        self._previous_mass_on_spoon_kg = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._previous_mass_valid = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # Snapshot after reset preparation; fixed throughout each weighing task.
        self._reward_initial_mass_kg = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._success = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._overshoot = torch.zeros_like(self._success)
        # DirectRLEnv resets completed environments before returning from
        # ``super().step``.  Preserve the just-evaluated outcome separately so
        # trainers/evaluators never have to infer success from a post-reset
        # observation or from the shaped reward.
        self._last_evaluated_mass_kg = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._last_evaluated_target_mass_kg = torch.zeros_like(
            self._last_evaluated_mass_kg
        )
        self._last_evaluated_success = torch.zeros_like(self._success)
        self._last_evaluated_overshoot = torch.zeros_like(self._success)
        self._last_evaluated_timeout = torch.zeros_like(self._success)
        self._action_mass_before_kg = torch.zeros_like(self._reward_initial_mass_kg)
        self._last_action_mass_change_kg = torch.zeros_like(self._reward_initial_mass_kg)
        self._last_evaluated_initial_mass_kg = torch.zeros_like(self._reward_initial_mass_kg)
        self._last_evaluated_before_mass_kg = torch.zeros_like(self._reward_initial_mass_kg)
        self._last_evaluated_observation = torch.zeros(
            (self.num_envs, 8), dtype=torch.float32, device=self.device
        )
        self._episode_action_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._last_evaluated_action_count = torch.zeros_like(self._episode_action_count)
        self._precision_result: dict[str, torch.Tensor] | None = None

        for env_id in range(self.num_envs):
            origin = self._env_origins[env_id]
            self._motion_controllers[env_id] = RuckigMotionController(
                initial_pose=np.concatenate(
                    (self._spoon_positions[env_id], self._spoon_rpys[env_id])
                ),
                control_dt=float(self.cfg.sim.dt),
                position_lower=np.asarray(self.cfg.position_lower) + origin,
                position_upper=np.asarray(self.cfg.position_upper) + origin,
                rotation_lower=np.deg2rad(self.cfg.rotation_lower_degrees),
                rotation_upper=np.deg2rad(self.cfg.rotation_upper_degrees),
                max_velocity=self.cfg.ruckig_max_velocity,
                max_acceleration=self.cfg.ruckig_max_acceleration,
                max_jerk=self.cfg.ruckig_max_jerk,
            )

        self._initialize_spoon_physics_views()
        camera_offset = self._env_origins[0]
        self.sim.set_camera_view(
            eye=(np.asarray(self.cfg.debug_camera_eye) + camera_offset).tolist(),
            target=(
                np.asarray(self.cfg.debug_camera_target) + camera_offset
            ).tolist(),
        )
        print(
            "[PowderParallel] Ready: "
            f"num_envs={self.num_envs}, rigid_grains_per_env="
            f"{self._rigid_powder_clouds[0].count}, shape="
            f"{self.cfg.powder.shape}",
            flush=True,
        )

    @staticmethod
    def _make_env_origins(num_envs: int, spacing: float) -> np.ndarray:
        if not math.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("scene.env_spacing must be positive and finite")
        columns = int(math.ceil(math.sqrt(num_envs)))
        rows = int(math.ceil(num_envs / columns))
        origins = np.zeros((num_envs, 3), dtype=np.float64)
        for env_id in range(num_envs):
            row, column = divmod(env_id, columns)
            origins[env_id, 0] = (column - (columns - 1) / 2.0) * spacing
            origins[env_id, 1] = (row - (rows - 1) / 2.0) * spacing
        return origins

    @staticmethod
    def _base_powder_parameters(cfg: PowderWeighingEnvCfg) -> dict[str, Any]:
        powder = cfg.powder
        parameters = {
            "center": tuple(powder.center),
            "size": tuple(powder.size),
            "block_bottom_z": float(powder.block_bottom_z),
            "particle_radius": float(powder.particle_radius),
            "particle_count": int(powder.particle_count),
            "density": float(powder.density),
            "numerical_mass_scale": float(powder.numerical_mass_scale),
            "shape": str(powder.shape),
            "trimer_fraction": float(powder.trimer_fraction),
            "lobe_radius_scale": float(powder.lobe_radius_scale),
            "lobe_center_separation_scale": float(
                powder.lobe_center_separation_scale
            ),
            "initial_jitter_radius_fraction": float(
                powder.initial_jitter_radius_fraction
            ),
            "static_friction": float(powder.static_friction),
            "dynamic_friction": float(powder.dynamic_friction),
            "restitution": float(powder.restitution),
            "linear_damping": float(powder.linear_damping),
            "angular_damping": float(powder.angular_damping),
            "cohesion_bond_number": float(powder.cohesion_bond_number),
            "rolling_resistance_coefficient": float(
                powder.rolling_resistance_coefficient
            ),
            "spacing_scale": float(powder.spacing_scale),
            "color": tuple(powder.color),
        }
        for name in SURFACE_FIELDS:
            value = getattr(powder, name, None)
            if value is not None:
                parameters[name] = float(value)
        return parameters

    @staticmethod
    def _maximum_envelope_radius_scale(parameters: dict[str, Any]) -> float:
        shape = str(parameters["shape"])
        has_trimers = shape == "triangle_trimer" or (
            shape == "sphere_trimer_mix"
            and float(parameters["trimer_fraction"]) > 0.0
        )
        if has_trimers:
            lobe_scale = 1.0 / math.pow(3.0, 1.0 / 3.0)
            return (2.0 / math.sqrt(3.0) + 1.0) * lobe_scale
        if shape == "dumbbell":
            return float(parameters["lobe_radius_scale"]) + 0.5 * float(
                parameters["lobe_center_separation_scale"]
            )
        return 1.0

    def _env_ids(self, env_ids: Sequence[int] | torch.Tensor | None) -> list[int]:
        if env_ids is None:
            return list(range(self.num_envs))
        if isinstance(env_ids, torch.Tensor):
            values = env_ids.detach().cpu().reshape(-1).tolist()
        else:
            values = list(env_ids)
        result = [int(value) for value in values]
        if any(value < 0 or value >= self.num_envs for value in result):
            raise IndexError(f"environment ids out of range: {result}")
        return result

    def _spoon_path(self, env_id: int) -> str:
        return f"/World/envs/env_{env_id}/SimSpoon"

    def _powder_path(self, env_id: int) -> str:
        return f"/World/envs/env_{env_id}/Powder"

    def _setup_scene(self) -> None:
        # Host tensor views allow PhysX kinematic targets on this backend.
        # Keep GPU dynamics enabled; set before the first scene reset.
        carb.settings.get_settings().set_bool("/physics/suppressReadback", False)
        stage = omni.usd.get_context().get_stage()
        usd_path = str(Path(self.cfg.usd_path).resolve())
        if not Path(usd_path).is_file():
            raise FileNotFoundError(usd_path)

        self._configure_particle_physics_scene(stage)
        self._spawn_ground_plane(stage)
        light_cfg = sim_utils.DomeLightCfg(
            intensity=1500.0, color=(0.75, 0.75, 0.75)
        )
        light_cfg.func("/World/Light", light_cfg)

        # InteractiveScene creates and positions the environment roots before
        # calling this method.  Its grid ordering is the source of truth; a
        # separately reconstructed grid can place child assets at the inverse
        # offset and collapse every environment back onto the world origin.
        scene_origins = (
            self.scene.env_origins.detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=True)
        )
        if scene_origins.shape != self._env_origins.shape:
            raise RuntimeError(
                "InteractiveScene origin shape mismatch: "
                f"expected {self._env_origins.shape}, got "
                f"{scene_origins.shape}"
            )
        self._env_origins = scene_origins
        self._spoon_positions = self._env_origins + np.asarray(
            self.cfg.initial_spoon_position, dtype=np.float64
        )

        for env_id in range(int(self.cfg.scene.num_envs)):
            env_root = f"/World/envs/env_{env_id}"
            UsdGeom.Xform.Define(stage, env_root)
            spoon_path = self._spoon_path(env_id)
            powder_path = self._powder_path(env_id)
            self._spoon_paths.append(spoon_path)
            self._powder_root_paths.append(powder_path)
            self._material_paths.append(f"{powder_path}/PhysicsMaterial")
            self._spoon_material_paths.append(f"{env_root}/SpoonContactMaterial")

            spoon_prim = stage.DefinePrim(spoon_path, "Xform")
            spoon_prim.GetReferences().AddReference(
                usd_path, self.cfg.source_spoon_path
            )
            self._author_initial_spoon_pose(stage, spoon_prim, env_id)
            self._configure_spoon_rigid_body(stage, spoon_prim, env_id)

            parameters = dict(self._runtime_powder_parameters[env_id])
            positions, orientations, grid_shape = make_spoon_block_grain_poses(
                count=int(parameters["particle_count"]),
                center_xy=tuple(parameters["center"][:2]),
                bottom_z=float(parameters["block_bottom_z"]),
                planform_size=tuple(parameters["size"][:2]),
                nominal_radius=float(parameters["particle_radius"]),
                envelope_radius_scale=self._maximum_envelope_radius_scale(
                    parameters
                ),
                spacing_scale=float(parameters["spacing_scale"]),
                seed=int(self.cfg.seed) + 10_007 * env_id,
                jitter_radius_fraction=float(
                    parameters["initial_jitter_radius_fraction"]
                ),
            )
            local_min = positions.min(axis=0)
            local_max = positions.max(axis=0)
            print(
                "[PowderParallel] initial charge "
                f"env={env_id} grid={grid_shape} "
                f"local_bounds=({local_min[0]:.6f},{local_min[1]:.6f},{local_min[2]:.6f}).."
                f"({local_max[0]:.6f},{local_max[1]:.6f},{local_max[2]:.6f})",
                flush=True,
            )
            cloud = create_rigid_powder(
                stage=stage,
                positions=positions,
                orientations_xyzw=orientations,
                nominal_radius=float(parameters["particle_radius"]),
                density=float(parameters["density"]),
                numerical_mass_scale=float(parameters["numerical_mass_scale"]),
                static_friction=float(parameters["static_friction"]),
                dynamic_friction=float(parameters["dynamic_friction"]),
                restitution=float(parameters["restitution"]),
                linear_damping=float(parameters["linear_damping"]),
                angular_damping=float(parameters["angular_damping"]),
                shape=str(parameters["shape"]),
                trimer_fraction=float(parameters["trimer_fraction"]),
                shape_seed=int(
                    parameters.get(
                        "shape_seed", int(self.cfg.seed) + 1_000_003 + env_id
                    )
                ),
                lobe_radius_scale=float(parameters["lobe_radius_scale"]),
                lobe_center_separation_scale=float(
                    parameters["lobe_center_separation_scale"]
                ),
                color=tuple(parameters["color"]),
                root_path=powder_path,
                grid_shape=grid_shape,
            )
            self._rigid_powder_clouds.append(cloud)
            # Encode both contacts before the first simulation reset. Each spoon
            # receives its own material; referenced USD assets remain unchanged.
            resolved = bind_contact_pair_friction(
                stage, self._material_paths[env_id], spoon_path,
                self._spoon_material_paths[env_id], parameters,
            )
            if resolved["model"] != "legacy-max":
                print(
                    f"[CONTACT_FRICTION] env={env_id} model={resolved['model']} "
                    f"powder_pair={resolved['particle_particle']} "
                    f"spoon_pair={resolved['particle_spoon']} "
                    f"colliders={len(resolved['spoon_collider_paths'])}", flush=True,
                )

        # Make all independently-authored rigid bodies visible to PhysX
        # before SimulationContext starts playback.
        omni.kit.app.get_app().update()

    _configure_particle_physics_scene = (
        SinglePowderWeighingDirectEnv._configure_particle_physics_scene
    )
    _spawn_ground_plane = SinglePowderWeighingDirectEnv._spawn_ground_plane

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        return

    def _apply_action(self) -> None:
        if self._policy_plans is not None:
            self._apply_policy_tick()
            return
        for env_id in range(len(self._rigid_contact_models)):
            self._advance_contact(env_id)
        for env_id in range(self.num_envs):
            phase = self._macro_phases[env_id]
            controller = self._motion_controllers[env_id]
            if phase == self._MACRO_MOVING:
                if controller is None:
                    raise RuntimeError("Ruckig motion controller unavailable")
                pose, motion_finished = controller.update()
                self._spoon_positions[env_id] = pose[:3]
                self._spoon_rpys[env_id] = pose[3:]
                self._write_spoon_pose(env_id)
                if motion_finished:
                    self._begin_macro_settling(env_id)
            elif phase == self._MACRO_SETTLING:
                self._write_spoon_pose(env_id)
                self._macro_settle_counters[env_id] += 1
                if (
                    self._macro_settle_counters[env_id]
                    >= self._macro_settle_physics_steps[env_id]
                ):
                    self._macro_phases[env_id] = self._MACRO_READY
                    self._macro_completion_latches[env_id] = True
            else:
                self._write_spoon_pose(env_id)

    @property
    def macro_action_phase(self) -> str:
        unique = set(self._macro_phases)
        return next(iter(unique)) if len(unique) == 1 else "mixed"

    def _advance_contact(self, env_id: int) -> None:
        self._rigid_contact_models[env_id].before_step(self._contact_step_by_env[env_id])
        self._contact_step_by_env[env_id] += 1

    def _apply_policy_tick(self) -> None:
        tick = self._policy_tick
        for env_id, plan in enumerate(self._policy_plans):
            if tick < len(plan.poses):
                self._advance_contact(env_id)
                pose = plan.poses[tick]
                self._spoon_positions[env_id] = pose[:3]
                self._spoon_rpys[env_id] = pose[3:]
                if tick + 1 == len(plan.poses):
                    self._macro_phases[env_id] = self._MACRO_READY
                    self._macro_completion_latches[env_id] = True
            elif tick == len(plan.poses):
                # This hook precedes simulation. The preceding tick has now
                # physically completed the final settle; preserve that state.
                cloud = self._rigid_powder_clouds[env_id]
                self._policy_end_states[env_id] = (cloud.poses(), cloud.velocities())
            self._write_spoon_pose(env_id)
        self._policy_tick += 1

    def _restore_policy_end_states(self) -> None:
        # Only rows with surplus PhysX ticks need rewinding. Their cached DEM
        # wrenches and local force-update clocks were held at the same boundary.
        for env_id, (poses, velocities) in self._policy_end_states.items():
            self._rigid_powder_clouds[env_id].set_poses_and_velocities(poses, velocities)
        self._policy_end_states.clear()
        self._last_metrics = None
        self._metrics_step = -1

    @property
    def macro_action_phases(self) -> tuple[str, ...]:
        return tuple(self._macro_phases)

    @property
    def macro_action_complete(self) -> bool:
        return bool(np.all(self._macro_completion_latches))

    @staticmethod
    def _broadcast_values(values: Any, count: int, name: str) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 0:
            array = np.full(count, float(array), dtype=np.float64)
        array = array.reshape(-1)
        if array.size != count or not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be scalar or have {count} values")
        return array

    def start_macro_action(
        self,
        kind: str | MotionKind | Sequence[str | MotionKind],
        amplitude: float | Sequence[float] = 0.0,
        speed_factor: float | Sequence[float] = 0.05,
        *,
        settle_time_s: float | None = None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        ids = self._env_ids(env_ids)
        if any(
            self._macro_phases[env_id] != self._MACRO_IDLE
            for env_id in ids
        ):
            raise RuntimeError(
                f"cannot start macro action while phases={self._macro_phases}"
            )
        if isinstance(kind, (MotionKind, str)):
            motion_kinds = tuple(
                kind if isinstance(kind, MotionKind) else MotionKind(str(kind).lower())
                for _ in ids
            )
        else:
            raw_kinds = list(kind)
            if len(raw_kinds) != len(ids):
                raise ValueError(
                    "kind must be a scalar or contain one value per environment"
                )
            motion_kinds = tuple(
                value if isinstance(value, MotionKind)
                else MotionKind(str(value).lower())
                for value in raw_kinds
            )
        amplitudes = self._broadcast_values(
            amplitude, len(ids), "amplitude"
        )
        speed_factors = self._broadcast_values(
            speed_factor, len(ids), "speed_factor"
        )
        settle_time = (
            float(self.cfg.macro_settle_time_s)
            if settle_time_s is None
            else float(settle_time_s)
        )
        if not math.isfinite(settle_time) or settle_time < 0.0:
            raise ValueError("settle_time_s must be non-negative and finite")
        settle_steps = int(math.ceil(settle_time / float(self.cfg.sim.dt)))

        for local_index, env_id in enumerate(ids):
            controller = self._motion_controllers[env_id]
            if controller is None:
                raise RuntimeError("Ruckig motion controller unavailable")
            command = MotionCommand(
                kind=motion_kinds[local_index],
                amplitude=float(amplitudes[local_index]),
                speed_factor=float(speed_factors[local_index]),
            )
            self._macro_commands[env_id] = command
            self._macro_settle_physics_steps[env_id] = settle_steps
            self._macro_settle_counters[env_id] = 0
            self._macro_completion_latches[env_id] = False
            controller.reset(
                np.concatenate(
                    (self._spoon_positions[env_id], self._spoon_rpys[env_id])
                )
            )
            motion_finished = controller.start(command)
            if motion_finished:
                self._begin_macro_settling(env_id)
            else:
                self._macro_phases[env_id] = self._MACRO_MOVING
        print(
            "[PowderParallel] Macro started: "
            f"env_ids={ids}, "
            f"kind={sorted({item.value for item in motion_kinds})}, amplitude_range="
            f"({amplitudes.min():.6g}, {amplitudes.max():.6g}), "
            f"speed_range=({speed_factors.min():.6g}, "
            f"{speed_factors.max():.6g}), settle_time_s={settle_time}",
            flush=True,
        )

    def step_macro(
        self,
        kind: str | MotionKind | Sequence[str | MotionKind],
        amplitude: float | Sequence[float] = 0.0,
        speed_factor: float | Sequence[float] = 0.05,
        *,
        settle_time_s: float | None = None,
        max_env_steps: int | None = None,
        evaluate: bool = True,
    ):
        previous_defer = self._defer_macro_evaluation
        self._defer_macro_evaluation = not evaluate
        try:
            return self._execute_macro_action(
                kind,
                amplitude,
                speed_factor,
                settle_time_s=settle_time_s,
                max_env_steps=max_env_steps,
            )
        finally:
            self._defer_macro_evaluation = previous_defer

    def _execute_macro_action(
        self,
        kind: str | MotionKind | Sequence[str | MotionKind],
        amplitude: float | Sequence[float] = 0.0,
        speed_factor: float | Sequence[float] = 0.05,
        *,
        settle_time_s: float | None = None,
        max_env_steps: int | None = None,
    ):
        amplitudes = self._broadcast_values(
            amplitude, self.num_envs, "amplitude"
        )
        speed_factors = self._broadcast_values(
            speed_factor, self.num_envs, "speed_factor"
        )
        self.start_macro_action(
            kind,
            amplitudes,
            speed_factors,
            settle_time_s=settle_time_s,
        )
        step_limit = (
            int(self.cfg.macro_max_env_steps)
            if max_env_steps is None
            else int(max_env_steps)
        )
        if step_limit <= 0:
            self._cancel_macro_action()
            raise ValueError("max_env_steps must be positive")

        zero_action = torch.zeros(
            (self.num_envs, 2), dtype=torch.float32, device=self.device
        )
        last_result = None
        completed = False
        internal_steps = 0
        for internal_steps in range(1, step_limit + 1):
            last_result = super().step(zero_action)
            completed = bool(np.all(self._macro_completion_latches))
            if completed:
                break
        else:
            self._cancel_macro_action()
            raise RuntimeError(
                f"macro action did not finish within {step_limit} env steps"
            )
        if last_result is None:
            self._cancel_macro_action()
            raise RuntimeError("macro action produced no environment step")

        observations, rewards, terminated, truncated, extras = last_result
        extras = dict(extras)
        if isinstance(kind, (MotionKind, str)):
            kind_record: str | list[str] = (
                kind.value if isinstance(kind, MotionKind) else str(kind)
            )
        else:
            kind_record = [
                item.value if isinstance(item, MotionKind) else str(item)
                for item in kind
            ]
        extras["macro_action"] = {
            "kind": kind_record,
            "amplitudes": amplitudes.tolist(),
            "speed_factors": speed_factors.tolist(),
            "internal_env_steps": internal_steps,
            "simulated_time_s": (
                internal_steps * float(self.cfg.sim.dt) * int(self.cfg.decimation)
            ),
            "completed": completed,
        }
        if completed:
            self.finish_macro_action()
        return observations, rewards, terminated, truncated, extras

    def step(self, action: torch.Tensor):
        """Execute batched Incline, Shake, pitch restoration, then fixed Roll.

        The action is [speed_fraction, angle_fraction]. Reward and termination are
        evaluated only after the fixed terminal Roll and its settling time.
        """
        normalized_action = action.detach().to(
            device=self.device, dtype=torch.float32
        )
        expected_shape = (self.num_envs, 2)
        if tuple(normalized_action.shape) != expected_shape:
            raise ValueError(
                f"policy action must have shape {expected_shape}, "
                f"received {tuple(normalized_action.shape)}"
            )
        if not bool(
            torch.all((normalized_action >= 0.0) & (normalized_action <= 1.0))
        ):
            raise ValueError("policy action values must be in [0, 1]")
        decoded = [
            decode_powder_action(row)
            for row in normalized_action.detach().cpu().numpy()
        ]
        if any(phase != self._MACRO_IDLE for phase in self._macro_phases):
            raise RuntimeError("weighing action requires idle spoons")
        active = ~torch.as_tensor(self._pending_initial_preparation, device=self.device, dtype=torch.bool)
        if bool((active & (self._episode_action_count >= self.cfg.max_policy_actions)).any()):
            raise RuntimeError("action-budget task already ended; reset before another action")
        self._episode_action_count[active] += 1
        self._action_mass_before_kg.copy_(
            self.get_powder_metrics(force_refresh=True).mass_on_spoon_kg
        )
        self._precision_result = None
        self._last_policy_action.copy_(torch.tensor([action_history(row) for row in normalized_action.detach().cpu().numpy()], device=self.device))
        default_pitch = float(self.cfg.initial_spoon_rpy_degrees[1])
        dt = float(self.cfg.sim.dt)
        decimation = int(self.cfg.decimation)
        settle_ticks = math.ceil(self.cfg.macro_settle_time_s / dt)
        max_stage_ticks = int(self.cfg.macro_max_env_steps) * decimation
        plans = []
        for env_id, item in enumerate(decoded):
            stages = (
                ("incline", MotionCommand(MotionKind.INCLINE, item.shake_incline_degrees,
                                         self.cfg.policy_incline_speed_factor), 0),
                ("shake", MotionCommand(MotionKind.SHAKE, -item.shake_distance_m,
                                        item.shake_speed_factor), 0),
                ("restore", MotionCommand(MotionKind.INCLINE, default_pitch,
                                          self.cfg.restore_speed_factor), settle_ticks),
                ("roll", MotionCommand(MotionKind.ROLL, self.cfg.policy_end_roll_degrees,
                                       self.cfg.roll_speed_factor), settle_ticks),
            )
            pose = np.concatenate((self._spoon_positions[env_id], self._spoon_rpys[env_id]))
            plans.append(plan_policy_motion(self._motion_controllers[env_id], pose,
                                            stages, max_stage_ticks))
        self._policy_plans = plans
        self._policy_tick = 0
        self._macro_phases[:] = [self._MACRO_MOVING] * self.num_envs
        self._macro_completion_latches.fill(False)
        internal_steps = math.ceil(max(len(plan.poses) for plan in plans) / decimation)
        try:
            # DirectRLEnv calls _apply_action once per physics tick, also
            # between policy/control frames. Evaluate only the final frame.
            for _ in range(internal_steps):
                result = super().step(normalized_action)
            if not self.macro_action_complete or self._precision_result is None:
                raise RuntimeError("weighing plan ended without a completed transition")
            self.finish_macro_action()
        except BaseException:
            self._cancel_macro_action()
            raise
        finally:
            self._policy_plans = None
            self._policy_end_states.clear()
        observations, rewards, terminated, truncated, extras = result
        extras = dict(extras)
        # Keep primitive summaries for existing readers. Different spoons can
        # now execute different primitives on the same physical tick.
        stage_records = []
        for stages_at_index in zip(*(plan.stages for plan in plans), strict=True):
            first = stages_at_index[0]
            ticks = max(stage["end_tick"] - stage["start_tick"] for stage in stages_at_index)
            stage_records.append({
                "name": first["name"], "kind": first["kind"],
                "amplitudes": [stage["amplitude"] for stage in stages_at_index],
                "speed_factors": [stage["speed_factor"] for stage in stages_at_index],
                "internal_env_steps": math.ceil(ticks / decimation),
                "simulated_time_s": ticks * dt, "completed": True,
            })
        extras["macro_action"] = stage_records[-1]
        extras["composite_action"] = {
            "normalized": normalized_action.detach().cpu().tolist(),
            "per_env": [
                {
                    "shake_distance_m": item.shake_distance_m,
                    "shake_speed_factor": item.shake_speed_factor,
                    "shake_incline_degrees": item.shake_incline_degrees,
                    "roll_amplitude_degrees": float(self.cfg.policy_end_roll_degrees),
                    "roll_ignored": False,
                    "stages": plan.stages,
                }
                for item, plan in zip(decoded, plans, strict=True)
            ],
            "restore_speed_factor": float(self.cfg.restore_speed_factor),
            "default_pitch_degrees": default_pitch,
            "physics_dt_s": dt,
            "internal_env_steps": internal_steps,
            "simulated_time_s": self._policy_tick * dt,
            "stages": stage_records,
            "completed": True,
        }
        reference = self._last_evaluated_initial_mass_kg.clamp_min(1.0e-12)
        outcome_tensors = {
            "mass_on_spoon_kg": self._last_evaluated_mass_kg,
            "target_mass_kg": self._last_evaluated_target_mass_kg,
            "initial_mass_kg": self._last_evaluated_initial_mass_kg,
            "mass_before_kg": self._last_evaluated_before_mass_kg,
            "mass_change_kg": self._last_evaluated_mass_kg - self._last_evaluated_before_mass_kg,
            "mass_drop_kg": self._last_evaluated_before_mass_kg - self._last_evaluated_mass_kg,
            "mass_increase_anomaly": self._last_evaluated_mass_kg > self._last_evaluated_before_mass_kg + 1.e-9,
            "action_count": self._last_evaluated_action_count,
            "action_limit_reached": self._last_evaluated_timeout,
            "error_initial_ratio": self._precision_result["error_after"],
            "target_ratio_initial": self._last_evaluated_target_mass_kg / reference,
            "success": self._last_evaluated_success,
            "overshoot": self._last_evaluated_overshoot,
            "timeout": self._last_evaluated_timeout,
            "reward_progress": self._precision_result["reward_progress"],
            "reward_terminal": self._precision_result["reward_terminal"],
            "reward_step_drop_penalty": self._precision_result["reward_step_drop_penalty"],
            "step_drop_ratio": self._precision_result["step_drop_ratio"],
            "step_drop_excess_ratio": self._precision_result["step_drop_excess_ratio"],
            "reward_total": self._precision_result["reward_total"],
        }
        extras["task_outcome"] = {
            key: value.detach().cpu().tolist() for key, value in outcome_tensors.items()
        }
        # The worker replaces done replay rows with this pre-reset raw state.
        extras["terminal_observation"] = self._last_evaluated_observation.clone()
        if (
            bool(self.cfg.auto_prepare_resets)
            and bool(np.all(self._pending_initial_preparation))
        ):
            # Preparation advances DirectRLEnv again. Preserve the completed
            # policy transition before those internal steps reuse buffers.
            rewards = rewards.clone()
            terminated = terminated.clone()
            truncated = truncated.clone()
            prepared_observation, preparation = (
                self.prepare_pending_resets()
            )
            observations = {"policy": prepared_observation}
            extras["initial_preparation"] = preparation
        return observations, rewards, terminated, truncated, extras

    def _begin_macro_settling(self, env_id: int) -> None:
        self._macro_settle_counters[env_id] = 0
        if self._macro_settle_physics_steps[env_id] <= 0:
            self._macro_phases[env_id] = self._MACRO_READY
            self._macro_completion_latches[env_id] = True
        else:
            self._macro_phases[env_id] = self._MACRO_SETTLING

    def finish_macro_action(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        ids = self._env_ids(env_ids)
        if not bool(np.all(self._macro_completion_latches[ids])):
            raise RuntimeError(
                f"environments {ids} must complete before finish"
            )
        for env_id in ids:
            self._macro_phases[env_id] = self._MACRO_IDLE
            self._macro_commands[env_id] = None
            self._macro_completion_latches[env_id] = False

    def _cancel_macro_action(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        preserve_completion: bool = False,
    ) -> None:
        for env_id in self._env_ids(env_ids):
            self._macro_phases[env_id] = self._MACRO_IDLE
            self._macro_commands[env_id] = None
            self._macro_settle_counters[env_id] = 0
            if not preserve_completion:
                self._macro_completion_latches[env_id] = False
            controller = self._motion_controllers[env_id]
            if controller is not None:
                controller.reset(
                    np.concatenate(
                        (
                            self._spoon_positions[env_id],
                            self._spoon_rpys[env_id],
                        )
                    )
                )

    def _execute_initial_preparation_stage(
        self,
        env_ids: Sequence[int],
        kind: MotionKind,
        amplitude: float,
        speed_factor: float,
        settle_time_s: float,
    ) -> int:
        """Advance one reset-only stage without reward or termination."""
        ids = list(env_ids)
        self.start_macro_action(
            kind,
            amplitude,
            speed_factor,
            settle_time_s=settle_time_s,
            env_ids=ids,
        )
        zero_action = torch.zeros(
            (self.num_envs, 2), dtype=torch.float32, device=self.device
        )
        step_limit = int(self.cfg.macro_max_env_steps)
        for internal_steps in range(1, step_limit + 1):
            super().step(zero_action)
            if bool(np.all(self._macro_completion_latches[ids])):
                self.finish_macro_action(ids)
                return internal_steps
        self._cancel_macro_action(ids)
        raise RuntimeError(
            "initial preparation stage did not finish within "
            f"{step_limit} environment steps"
        )

    def prepare_pending_resets(
        self,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        """Settle, roll and restore environments that have just reset.

        This routine advances physics but deliberately suppresses task reward,
        termination and replay-visible policy actions.  The trainer may delay
        the call until it has assigned the next episode's AoR material.
        """
        ids = np.flatnonzero(self._pending_initial_preparation).tolist()
        if not ids:
            return self._get_observations()["policy"], None

        previous_defer = self._defer_macro_evaluation
        self._defer_macro_evaluation = True
        self._initial_preparation_active = True
        stage_records: list[dict[str, Any]] = []
        try:
            stages = (
                (
                    MotionKind.SETTLE,
                    0.0,
                    float(self.cfg.initial_preparation_roll_speed_factor),
                    float(self.cfg.initial_drop_settle_time_s),
                ),
                (
                    MotionKind.ROLL,
                    float(self.cfg.initial_preparation_roll_degrees),
                    float(self.cfg.initial_preparation_roll_speed_factor),
                    0.0,
                ),
                (
                    MotionKind.INCLINE,
                    float(self.cfg.initial_spoon_rpy_degrees[1]),
                    float(self.cfg.initial_preparation_roll_speed_factor),
                    0.0,
                ),
            )
            for kind, amplitude, speed, settle_time in stages:
                internal_steps = self._execute_initial_preparation_stage(
                    ids, kind, amplitude, speed, settle_time
                )
                stage_records.append(
                    {
                        "kind": kind.value,
                        "amplitude": amplitude,
                        "speed_factor": speed,
                        "settle_time_s": settle_time,
                        "internal_env_steps": internal_steps,
                        "simulated_time_s": (
                            internal_steps
                            * float(self.cfg.sim.dt)
                            * int(self.cfg.decimation)
                        ),
                    }
                )
        finally:
            self._initial_preparation_active = False
            self._defer_macro_evaluation = previous_defer

        self._pending_initial_preparation[ids] = False
        self.episode_length_buf[ids] = 0
        self._last_metrics = None
        self._metrics_step = -1
        self._cached_policy_observation = None
        self._previous_mass_on_spoon_kg[ids] = 0.0
        self._previous_mass_valid[ids] = False
        self._last_policy_action[ids] = 0.0
        self._capture_reward_initial_mass(ids)
        self._sample_prepared_targets(ids)
        self._last_action_mass_change_kg[ids] = 0.0
        self._action_mass_before_kg[ids] = self._reward_initial_mass_kg[ids]
        observation = self._get_observations()["policy"]
        record = {
            "env_ids": ids,
            "completed": True,
            "stages": stage_records,
            "simulated_time_s": sum(
                stage["simulated_time_s"] for stage in stage_records
            ),
        }
        print(
            "[PowderParallel] Initial preparation complete: "
            f"env_ids={ids}, settle_s={self.cfg.initial_drop_settle_time_s}, "
            f"roll_deg={self.cfg.initial_preparation_roll_degrees}, "
            f"roll_speed={self.cfg.initial_preparation_roll_speed_factor}",
            flush=True,
        )
        return observation, record

    def reset(self, *args, **kwargs):
        observations, extras = super().reset(*args, **kwargs)
        prepared_observation, preparation = self.prepare_pending_resets()
        extras = dict(extras)
        extras["initial_preparation"] = preparation
        return {"policy": prepared_observation}, extras

    def _author_initial_spoon_pose(
        self, stage, spoon_prim, env_id: int
    ) -> None:
        xformable = UsdGeom.Xformable(spoon_prim)
        source_matrix = xformable.GetLocalTransformation()
        if isinstance(source_matrix, tuple):
            source_matrix = source_matrix[0]
        source_scale = np.asarray(
            tuple(Gf.Transform(source_matrix).GetScale()), dtype=np.float64
        )
        if (
            source_scale.shape != (3,)
            or not np.all(np.isfinite(source_scale))
            or np.any(np.abs(source_scale) < 1.0e-12)
        ):
            raise RuntimeError(f"invalid spoon scale: {source_scale}")
        orientation = _extrinsic_xyz_to_quat(self._spoon_rpys[env_id])
        transform = Gf.Transform()
        transform.SetScale(Gf.Vec3d(*map(float, source_scale)))
        transform.SetRotation(
            Gf.Rotation(
                Gf.Quatd(
                    float(orientation[3]),
                    Gf.Vec3d(*map(float, orientation[:3])),
                )
            )
        )
        local_position = (
            self._spoon_positions[env_id] - self._env_origins[env_id]
        )
        transform.SetTranslation(Gf.Vec3d(*map(float, local_position)))
        op_name = "xformOp:transform:powderController"
        op_attribute = spoon_prim.GetAttribute(op_name)
        transform_op = (
            UsdGeom.XformOp(op_attribute)
            if op_attribute
            else xformable.AddTransformOp(
                UsdGeom.XformOp.PrecisionDouble, "powderController"
            )
        )
        transform_op.Set(transform.GetMatrix())
        xformable.SetXformOpOrder([transform_op], False)
        self._spoon_root_scales.append(source_scale)
        self._spoon_root_transform_ops.append(transform_op)

    def _configure_spoon_rigid_body(
        self, stage, spoon_prim, env_id: int
    ) -> None:
        collision_prims = [
            prim
            for prim in Usd.PrimRange(spoon_prim)
            if prim.HasAPI(UsdPhysics.CollisionAPI)
        ]
        if not collision_prims:
            raise RuntimeError(
                f"no collision prim composed under {self._spoon_paths[env_id]}"
            )
        mesh_collision_descriptions: list[str] = []
        for collision_prim in collision_prims:
            if not collision_prim.IsA(UsdGeom.Mesh):
                continue
            # Contact offset is one tenth of the nominal particle radius.
            physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(collision_prim)
            physx_collision.CreateRestOffsetAttr().Set(0.0)
            physx_collision.CreateContactOffsetAttr().Set(0.1 * self.cfg.powder.particle_radius)
            mesh_collision = UsdPhysics.MeshCollisionAPI.Get(
                stage, collision_prim.GetPath()
            )
            approximation = (
                mesh_collision.GetApproximationAttr().Get()
                if mesh_collision
                else None
            )
            mesh_collision_descriptions.append(
                f"{collision_prim.GetPath()}={approximation}"
            )
            if approximation != "sdf":
                raise RuntimeError(
                    "spoon mesh collision must use SDF; "
                    f"env={env_id}, prim={collision_prim.GetPath()}, "
                    f"approximation={approximation!r}"
                )
        if not mesh_collision_descriptions:
            raise RuntimeError(
                f"env {env_id} spoon has no mesh collision for SDF"
            )
        print(
            f"[PowderParallel] Spoon env {env_id} SDF collision: "
            + ", ".join(mesh_collision_descriptions),
            flush=True,
        )
        rigid_body_prims = [
            prim
            for prim in Usd.PrimRange(spoon_prim)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if not rigid_body_prims:
            rigid_body_api = UsdPhysics.RigidBodyAPI.Apply(spoon_prim)
            rigid_body_prim = spoon_prim
        elif len(rigid_body_prims) == 1:
            rigid_body_prim = rigid_body_prims[0]
            rigid_body_api = UsdPhysics.RigidBodyAPI(rigid_body_prim)
        else:
            raise RuntimeError(
                f"env {env_id} spoon has {len(rigid_body_prims)} rigid bodies"
            )
        rigid_body_api.CreateRigidBodyEnabledAttr().Set(True)
        rigid_body_api.CreateKinematicEnabledAttr().Set(True)
        rigid_path = str(rigid_body_prim.GetPath())
        self._spoon_rigid_body_paths.append(rigid_path)

        root_matrix = UsdGeom.Xformable(
            spoon_prim
        ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        body_matrix = UsdGeom.Xformable(
            rigid_body_prim
        ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        root_position, root_orientation = _gf_matrix_pose_xyzw(root_matrix)
        body_position, body_orientation = _gf_matrix_pose_xyzw(body_matrix)
        inverse = root_orientation.copy()
        inverse[:3] *= -1.0
        self._spoon_body_positions_b.append(
            _rotate_vector_xyzw(inverse, body_position - root_position)
        )
        self._spoon_body_orientations_b.append(
            _quat_multiply_xyzw(inverse, body_orientation)
        )

    def _initialize_spoon_physics_views(self) -> None:
        simulation_view = PhysxManager.get_physics_sim_view()
        if simulation_view is None:
            raise RuntimeError("Isaac Lab PhysX simulation view unavailable")
        for env_id, path in enumerate(self._spoon_rigid_body_paths):
            view = simulation_view.create_rigid_body_view(path)
            if view.count != 1 or not view.check():
                raise RuntimeError(
                    f"failed to create spoon PhysX view for env {env_id}: {path}"
                )
            tensor_device = str(view.get_transforms().device)
            if tensor_device != "cpu":
                raise RuntimeError(
                    "Friction-fix driver requires host tensor views for "
                    "kinematic targets; suppressReadback must be False "
                    "before the first PhysX reset."
                )
            if self._spoon_tensor_device is None:
                self._spoon_tensor_device = tensor_device
                self._spoon_indices = wp.array(
                    np.asarray([0], dtype=np.int32),
                    dtype=wp.int32,
                    device=tensor_device,
                )
            elif tensor_device != self._spoon_tensor_device:
                raise RuntimeError(
                    "spoon PhysX views use inconsistent tensor devices: "
                    f"expected {self._spoon_tensor_device}, got "
                    f"{tensor_device} for env {env_id}"
                )
            self._spoon_views[env_id] = view
            self._write_spoon_pose(env_id, teleport=True)
        print(
            f"[PowderParallel] Created {self.num_envs} spoon body views "
            f"on {self._spoon_tensor_device}",
            flush=True,
        )

    def _spoon_body_pose(self, env_id: int) -> wp.array:
        if self._spoon_tensor_device is None:
            raise RuntimeError("spoon PhysX tensor device is not initialized")
        root_orientation = _extrinsic_xyz_to_quat(self._spoon_rpys[env_id])
        body_position = self._spoon_positions[env_id] + _rotate_vector_xyzw(
            root_orientation, self._spoon_body_positions_b[env_id]
        )
        body_orientation = _quat_multiply_xyzw(
            root_orientation, self._spoon_body_orientations_b[env_id]
        )
        pose = np.concatenate((body_position, body_orientation))
        return wp.array(
            pose.astype(np.float32, copy=False).reshape(1, 7),
            dtype=wp.transformf,
            device=self._spoon_tensor_device,
        )

    def _write_spoon_pose(self, env_id: int, *, teleport: bool = False) -> None:
        view = self._spoon_views[env_id]
        if view is None:
            return
        pose = self._spoon_body_pose(env_id).view(wp.float32)
        if teleport:
            view.set_transforms(pose, self._spoon_indices)
            self._sync_spoon_visual_pose(env_id)
            # Clear any pending motion target across reset/state restoration.
            view.set_kinematic_targets(pose, self._spoon_indices)
        else:
            # Let PhysX move the collision surface during the step so contact
            # constraints see its motion. Do not overwrite the physical USD
            # transform here: that would teleport the body before its target.
            view.set_kinematic_targets(pose, self._spoon_indices)

    def _sync_spoon_visual_pose(self, env_id: int) -> None:
        transform_op = self._spoon_root_transform_ops[env_id]
        if (
            transform_op is None
            or self._spoon_rigid_body_paths[env_id]
            != self._spoon_paths[env_id]
        ):
            return
        orientation = _extrinsic_xyz_to_quat(self._spoon_rpys[env_id])
        transform = Gf.Transform()
        transform.SetScale(
            Gf.Vec3d(*map(float, self._spoon_root_scales[env_id]))
        )
        transform.SetRotation(
            Gf.Rotation(
                Gf.Quatd(
                    float(orientation[3]),
                    Gf.Vec3d(*map(float, orientation[:3])),
                )
            )
        )
        local_position = (
            self._spoon_positions[env_id] - self._env_origins[env_id]
        )
        transform.SetTranslation(Gf.Vec3d(*map(float, local_position)))
        transform_op.Set(transform.GetMatrix())

    def _build_policy_observation(
        self, current_mass_kg: torch.Tensor, *, mask_pending: bool = True
    ) -> torch.Tensor:
        """Build raw policy state without modifying the action history."""
        reference = self._reward_initial_mass_kg.clamp_min(1.0e-12)
        target = torch.as_tensor(
            self._target_masses_kg, dtype=torch.float32, device=self.device
        )
        aor = torch.as_tensor(
            self._angle_of_repose_degrees / 60.0,
            dtype=torch.float32, device=self.device,
        )
        policy = torch.cat((
            (current_mass_kg / reference)[:, None],
            (target / reference)[:, None],
            (-self._last_action_mass_change_kg / reference)[:, None],
            aor[:, None], self._last_policy_action,
            ((self._episode_action_count + 1).clamp(max=self.cfg.max_policy_actions)
             / float(self.cfg.max_policy_actions))[:, None],
        ), dim=-1)
        if mask_pending:
            # Finished training slots remain inactive until the whole batch
            # closes. Their unprepared refill is not another policy task.
            pending = torch.as_tensor(
                self._pending_initial_preparation, device=self.device, dtype=torch.bool
            )
            policy[pending, 0] = 1.0
            policy[pending, 1] = 0.5
            policy[pending, 2] = 0.0
            policy[pending, 4:7] = 0.0
            policy[pending, 7] = 1.0 / float(self.cfg.max_policy_actions)
        return policy

    def _get_observations(self) -> dict[str, torch.Tensor]:
        if (
            (not self.macro_action_complete or self._defer_macro_evaluation
             or self._initial_preparation_active)
            and self._cached_policy_observation is not None
        ):
            return {"policy": self._cached_policy_observation}
        policy = self._build_policy_observation(
            self.get_powder_metrics().mass_on_spoon_kg.reshape(self.num_envs)
        )
        self._cached_policy_observation = policy
        return {"policy": policy}

    def _get_rewards(self) -> torch.Tensor:
        if (
            not self.macro_action_complete
            or self._defer_macro_evaluation
            or self._initial_preparation_active
        ):
            return torch.zeros(
                self.num_envs, dtype=torch.float32, device=self.device
            )
        metrics = self.get_powder_metrics()
        reward = (
            self._compute_custom_reward(metrics)
            if self._reward_function is None
            else self._reward_function(self, metrics)
        )
        reward = torch.as_tensor(
            reward, dtype=torch.float32, device=self.device
        ).reshape(-1)
        if reward.numel() != self.num_envs:
            raise ValueError(
                f"reward function must return {self.num_envs} values"
            )
        return reward

    def _precision_objective(self, metrics: PowderMetrics) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        return compute_precision_objective(
            self._action_mass_before_kg, metrics.mass_on_spoon_kg,
            torch.as_tensor(self._target_masses_kg, dtype=torch.float32, device=self.device),
            self._reward_initial_mass_kg.clamp_min(1.0e-12),
            self._episode_action_count >= self.cfg.max_policy_actions,
            tolerance=float(cfg.success_tolerance_ratio),
            progress_weight=float(cfg.reward_progress_weight),
            step_cost=float(cfg.reward_step_cost),
            success_bonus=float(cfg.reward_success_bonus),
            precision_bonus=float(cfg.reward_precision_bonus),
            overshoot_penalty=float(cfg.reward_overshoot_penalty),
            overshoot_error_weight=float(cfg.reward_overshoot_error_weight),
            timeout_penalty=float(cfg.reward_timeout_penalty),
            timeout_error_weight=float(cfg.reward_timeout_error_weight),
            step_drop_limit=float(cfg.reward_step_drop_limit),
            step_drop_weight=float(cfg.reward_step_drop_weight),
        )

    def _compute_custom_reward(self, metrics: PowderMetrics) -> torch.Tensor:
        # Isaac calls _get_dones before _get_rewards and then auto-resets.
        # Reuse exactly that boundary evaluation, never a post-reset mass.
        if self._precision_result is None:
            raise RuntimeError("reward requested before complete-action outcome")
        return self._precision_result["reward_total"].clone()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        zeros = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if (not self.macro_action_complete or self._defer_macro_evaluation
                or self._initial_preparation_active):
            return zeros, zeros.clone()
        if self._policy_plans is not None:
            self._restore_policy_end_states()
        metrics = self.get_powder_metrics()
        result = self._precision_objective(metrics)
        active = ~torch.as_tensor(
            self._pending_initial_preparation, device=self.device, dtype=torch.bool
        )
        for key in ("success", "overshoot", "timeout"):
            result[key] = result[key] & active
        for key in ("reward_progress", "reward_terminal", "reward_step_drop_penalty", "reward_total",
                    "step_drop_ratio", "step_drop_excess_ratio"):
            result[key] = torch.where(active, result[key], torch.zeros_like(result[key]))
        self._precision_result = result
        success, overshoot, timeout = (result[k] for k in ("success", "overshoot", "timeout"))
        self._success.copy_(success)
        self._overshoot.copy_(overshoot)
        self._last_action_mass_change_kg[active] = (
            metrics.mass_on_spoon_kg[active] - self._action_mass_before_kg[active]
        )
        self._last_evaluated_mass_kg.copy_(metrics.mass_on_spoon_kg)
        self._last_evaluated_before_mass_kg.copy_(self._action_mass_before_kg)
        self._last_evaluated_initial_mass_kg.copy_(self._reward_initial_mass_kg)
        self._last_evaluated_target_mass_kg.copy_(torch.as_tensor(
            self._target_masses_kg, dtype=torch.float32, device=self.device
        ))
        self._last_evaluated_success.copy_(success)
        self._last_evaluated_overshoot.copy_(overshoot)
        self._last_evaluated_timeout.copy_(timeout)
        self._last_evaluated_action_count.copy_(self._episode_action_count)
        self._last_evaluated_observation.copy_(self._build_policy_observation(
            metrics.mass_on_spoon_kg, mask_pending=False
        ))
        # The ten-action budget is an intrinsic terminal condition (no bootstrap).
        return success | overshoot | timeout, torch.zeros_like(timeout)

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        super()._reset_idx(env_ids)
        ids = self._env_ids(env_ids)
        # Actual targets are sampled after physical reset preparation.
        self._target_masses_kg[ids] = float(self.cfg.target_mass_kg)
        self._pending_initial_preparation[ids] = True
        # A seeded refill changes only initial grain placement. Preserve the
        # current material parameters for explicitly seeded environments.
        material_ids = [
            env_id for env_id in ids if env_id not in self._next_refill_seeds
        ]
        if material_ids:
            self._randomize_powder_material(material_ids)
        base_position = np.asarray(
            self.cfg.initial_spoon_position, dtype=np.float64
        )
        base_rpy = np.deg2rad(
            np.asarray(self.cfg.initial_spoon_rpy_degrees, dtype=np.float64)
        )
        for env_id in ids:
            self._spoon_positions[env_id] = (
                base_position + self._env_origins[env_id]
            )
            self._spoon_rpys[env_id] = base_rpy
        self._cancel_macro_action(ids, preserve_completion=True)
        for env_id in ids:
            self._write_spoon_pose(env_id, teleport=True)
        self._restore_rigid_grain_blocks(ids)
        self._last_metrics = None
        self._metrics_step = -1
        self._cached_policy_observation = None
        if self._previous_mass_on_spoon_kg is not None:
            self._previous_mass_on_spoon_kg[ids] = 0.0
        if self._previous_mass_valid is not None:
            self._previous_mass_valid[ids] = False
        if self._last_policy_action is not None:
            self._last_policy_action[ids] = 0.0
        if hasattr(self, "_last_action_mass_change_kg"):
            self._last_action_mass_change_kg[ids] = 0.0
        if hasattr(self, "_episode_action_count"):
            self._episode_action_count[ids] = 0
        if hasattr(self, "_success"):
            self._success[ids] = False
            self._overshoot[ids] = False

    def _total_charge_mass_kg(self, env_id: int) -> float:
        """Return the configured mass of one fresh powder charge."""
        params = self._runtime_powder_parameters[env_id]
        return float(
            int(params["particle_count"])
            * nominal_sphere_mass_kg(
                float(params["particle_radius"]),
                float(params["density"]),
            )
            * float(params["numerical_mass_scale"])
        )

    def set_next_refill_seeds(
        self,
        seeds: Sequence[int],
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Queue actual independent initial placements for the next reset.

        Supply one seed per selected environment, including any padded batch
        rows. The next reset regenerates grain jitter and orientations from
        each seed, clears velocities, and runs the normal initial preparation.
        Grain shapes/materials remain fixed. Reusing a seed reproduces the
        same initial placement; this does not promise bitwise PhysX trajectories.
        Seeds are consumed only after their grain state is successfully applied.
        """
        ids = self._env_ids(env_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("refill environment ids must be unique")
        values = validate_refill_seeds(seeds, len(ids))
        for env_id, seed in zip(ids, values, strict=True):
            self._next_refill_seeds[env_id] = seed

    def reset_independent_refill(
        self,
        seeds: Sequence[int],
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *args,
        **kwargs,
    ):
        """Queue seeds and perform a normal reset with independent placement."""
        self.set_next_refill_seeds(seeds, env_ids=env_ids)
        return self.reset(*args, **kwargs)

    @property
    def last_refill_seed_by_env(self) -> tuple[int | None, ...]:
        """Return the most recently consumed explicit seed for every env."""
        return tuple(self._last_refill_seed_by_env)

    def get_last_refill_seeds(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> dict[int, int]:
        """Return consumed explicit refill seeds, keyed by environment id."""
        ids = self._env_ids(env_ids)
        return {
            env_id: int(seed)
            for env_id in ids
            if (seed := self._last_refill_seed_by_env[env_id]) is not None
        }

    def _restore_rigid_grain_blocks(self, env_ids: Sequence[int]) -> None:
        for env_id in env_ids:
            if (
                env_id >= len(self._rigid_powder_clouds)
                or env_id >= len(self._initial_grain_poses)
            ):
                if env_id in self._next_refill_seeds:
                    raise RuntimeError("cannot apply a refill before grain initialization")
                continue
            refill_seed = self._next_refill_seeds.get(env_id)
            if refill_seed is None:
                poses = self._initial_grain_poses[env_id]
                velocities = self._initial_grain_velocities[env_id]
            else:
                parameters = self._runtime_powder_parameters[env_id]
                poses, velocities = make_refill_state(
                    parameters,
                    self._env_origins[env_id],
                    refill_seed,
                    self._maximum_envelope_radius_scale(parameters),
                    make_spoon_block_grain_poses,
                )
            self._rigid_powder_clouds[env_id].set_poses_and_velocities(
                poses, velocities,
            )
            if env_id < len(self._rigid_contact_models):
                self._rigid_contact_models[env_id].invalidate()
            if refill_seed is not None:
                self._last_refill_seed_by_env[env_id] = int(refill_seed)
            self._next_refill_seeds.pop(env_id, None)

    def set_reward_function(
        self, reward_function: RewardFunction | None
    ) -> None:
        self._reward_function = reward_function

    def set_target_masses_kg(
        self,
        values: float | Sequence[float] | torch.Tensor,
        *,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Assign positive per-environment target masses in kilograms."""
        ids = self._env_ids(env_ids)
        if isinstance(values, torch.Tensor):
            target_values = (
                values.detach().cpu().numpy().astype(np.float64).reshape(-1)
            )
        else:
            target_values = np.asarray(values, dtype=np.float64).reshape(-1)
        if target_values.size == 1:
            target_values = np.full(len(ids), target_values.item())
        if target_values.size != len(ids):
            raise ValueError(
                "target mass count must be one or match env_ids: "
                f"received {target_values.size} for {len(ids)} environments"
            )
        if not np.isfinite(target_values).all() or np.any(target_values <= 0.0):
            raise ValueError("target masses must be positive and finite")
        self._target_masses_kg[ids] = target_values
        if self._cached_policy_observation is not None:
            self._cached_policy_observation[ids, 1] = torch.as_tensor(
                target_values,
                dtype=torch.float32,
                device=self.device,
            ) / self._reward_initial_mass_kg[ids].clamp_min(1.0e-12)

    def get_target_masses_kg(self) -> np.ndarray:
        """Return a copy of the current per-environment targets."""
        return self._target_masses_kg.copy()

    def set_angle_of_repose_degrees(
        self,
        values: Sequence[float] | torch.Tensor | np.ndarray | float,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Assign the measured AoR conditioning value for each environment."""
        ids = self._env_ids(env_ids)
        if isinstance(values, torch.Tensor):
            angle_values = values.detach().cpu().numpy().astype(np.float64).reshape(-1)
        else:
            angle_values = np.asarray(values, dtype=np.float64).reshape(-1)
        if angle_values.size == 1:
            angle_values = np.full(len(ids), angle_values.item())
        if angle_values.size != len(ids):
            raise ValueError("AoR count must be one or match env_ids")
        if not np.isfinite(angle_values).all() or np.any(angle_values <= 0.0):
            raise ValueError("AoR values must be positive and finite")
        self._angle_of_repose_degrees[ids] = angle_values
        if self._cached_policy_observation is not None:
            self._cached_policy_observation[ids, 3] = torch.as_tensor(
                angle_values / 60.0,
                dtype=torch.float32,
                device=self.device,
            )

    def get_angle_of_repose_degrees(self) -> np.ndarray:
        return self._angle_of_repose_degrees.copy()

    def refresh_reset_observations(
        self, env_ids: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        """Start selected task rows from their measured physical reset state."""
        ids = self._env_ids(env_ids)
        metrics = self.get_powder_metrics(force_refresh=True)
        self._capture_reward_initial_mass(ids, metrics)
        self._episode_action_count[ids] = 0
        self._sample_prepared_targets(ids)
        self._last_action_mass_change_kg[ids] = 0.0
        self._action_mass_before_kg[ids] = self._reward_initial_mass_kg[ids]
        self._last_policy_action[ids] = 0.0
        self._pending_initial_preparation[ids] = False
        observation = self._build_policy_observation(metrics.mass_on_spoon_kg)
        self._cached_policy_observation = observation
        return observation

    def _capture_reward_initial_mass(
        self, ids: Sequence[int], metrics: PowderMetrics | None = None
    ) -> None:
        """Freeze the measured starting load, not the authored charge mass."""
        if metrics is None:
            metrics = self.get_powder_metrics(force_refresh=True)
        measured = metrics.mass_on_spoon_kg[ids].detach()
        if not bool(torch.isfinite(measured).all()) or bool((measured <= 0).any()):
            raise RuntimeError("reset preparation produced an empty or invalid spoon load")
        self._reward_initial_mass_kg[ids] = measured

    def _sample_prepared_targets(self, ids: Sequence[int]) -> None:
        """Choose a fresh continuous remaining-mass target from measured M0."""
        if bool(self.cfg.use_target_ratio):
            low, high = map(float, self.cfg.target_ratio_range)
            if not 0.0 < low < high < 1.0:
                raise ValueError("target_ratio_range must satisfy 0 < low < high < 1")
            reference = self._reward_initial_mass_kg[ids].detach().cpu().numpy()
            self._target_masses_kg[ids] = self._target_rng.uniform(low, high, len(ids)) * reference
        elif bool(self.cfg.randomize_target_mass):
            low, high = map(float, self.cfg.target_mass_range_mg)
            self._target_masses_kg[ids] = self._target_rng.uniform(low, high, len(ids)) * 1.0e-6
        else:
            self._target_masses_kg[ids] = float(self.cfg.target_mass_kg)

    def get_powder_parameters(self, env_id: int | None = None) -> dict[str, Any]:
        if env_id is None:
            return dict(self._runtime_powder_parameters[0])
        if env_id < 0 or env_id >= self.num_envs:
            raise IndexError(env_id)
        return dict(self._runtime_powder_parameters[env_id])

    def get_contact_friction_parameters(self, env_id: int = 0) -> dict[str, Any]:
        """Audit the selected environment's live USD materials and bindings."""
        if env_id < 0 or env_id >= self.num_envs:
            raise IndexError(env_id)
        return inspect_contact_pair_friction(
            omni.usd.get_context().get_stage(), self._material_paths[env_id],
            self._spoon_paths[env_id], self._spoon_material_paths[env_id],
            self._runtime_powder_parameters[env_id],
        )


    def set_powder_material_parameters(
        self,
        *,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        **parameters: float,
    ) -> None:
        allowed = {
            "density",
            "static_friction",
            "dynamic_friction",
            "restitution",
            "linear_damping",
            "angular_damping",
            "cohesion_bond_number",
            "rolling_resistance_coefficient",
        } | SURFACE_FIELDS
        unknown = set(parameters) - allowed
        if unknown:
            geometry = unknown & self._GEOMETRY_PARAMETERS
            if geometry:
                raise RuntimeError(
                    f"{sorted(geometry)} require environment reconstruction"
                )
            raise KeyError(f"unknown powder parameters: {sorted(unknown)}")
        ids = self._env_ids(env_ids)
        values = {name: float(raw_value) for name, raw_value in parameters.items()}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("powder material parameters must be finite")
        for env_id in ids:
            merged = dict(self._runtime_powder_parameters[env_id])
            merged.update(values)
            if float(merged["density"]) <= 0.0:
                raise ValueError("density must be positive")
            nonnegative = (
                "static_friction",
                "dynamic_friction",
                "restitution",
                "linear_damping",
                "angular_damping",
                "cohesion_bond_number",
                "rolling_resistance_coefficient",
            )
            if any(float(merged[name]) < 0.0 for name in nonnegative):
                raise ValueError("powder material parameters must be non-negative")
            if float(merged["dynamic_friction"]) > float(merged["static_friction"]):
                raise ValueError("dynamic_friction cannot exceed static_friction")
            if float(merged["restitution"]) > 1.0:
                raise ValueError("restitution cannot exceed one")
            # Reject an inconsistent pair before modifying any scene material.
            resolve_contact_pair_friction(merged)

            cloud = self._rigid_powder_clouds[env_id]
            if "density" in values:
                value = values["density"]
                self._rigid_powder_clouds[env_id].set_density(value)
            stage = omni.usd.get_context().get_stage()
            if ({"static_friction", "dynamic_friction", "restitution"} | SURFACE_FIELDS) & values.keys():
                material_prim = stage.GetPrimAtPath(self._material_paths[env_id])
                if not material_prim.IsValid():
                    raise RuntimeError(
                        f"powder material not found: {self._material_paths[env_id]}"
                    )
                bind_contact_pair_friction(
                    stage, self._material_paths[env_id], self._spoon_paths[env_id],
                    self._spoon_material_paths[env_id], merged,
                )
            if {"linear_damping", "angular_damping"} & values.keys():
                for grain_index in range(cloud.count):
                    grain_path = f"{cloud.root_path}/Grain_{grain_index:05d}"
                    grain_prim = stage.GetPrimAtPath(grain_path)
                    if not grain_prim.IsValid():
                        raise RuntimeError(f"powder grain not found: {grain_path}")
                    body = PhysxSchema.PhysxRigidBodyAPI(grain_prim)
                    body.CreateLinearDampingAttr().Set(
                        float(merged["linear_damping"])
                    )
                    body.CreateAngularDampingAttr().Set(
                        float(merged["angular_damping"])
                    )
            if env_id < len(self._rigid_contact_models):
                self._rigid_contact_models[env_id].set_parameters(
                    cohesion_bond_number=float(merged["cohesion_bond_number"]),
                    rolling_resistance_coefficient=float(
                        merged["rolling_resistance_coefficient"]
                    ),
                )
            self._runtime_powder_parameters[env_id].update(values)
        self._last_metrics = None
        self._metrics_step = -1

    def set_powder_randomization(
        self, ranges: dict[str, tuple[float, float]]
    ) -> None:
        runtime_names = {
            "density",
            "static_friction",
            "dynamic_friction",
            "restitution",
            "linear_damping",
            "angular_damping",
            "cohesion_bond_number",
            "rolling_resistance_coefficient",
        }
        for name, bounds in ranges.items():
            if name not in runtime_names:
                raise KeyError(f"{name} is not a runtime material parameter")
            low, high = map(float, bounds)
            if (
                (name != "gravity_scale" and low < 0.0)
                or high < low
                or not np.isfinite([low, high]).all()
            ):
                raise ValueError(f"invalid range for {name}: {bounds}")
        self._material_randomization = dict(ranges)

    def _randomize_powder_material(self, env_ids: Sequence[int]) -> None:
        if not self._material_randomization or not self._material_paths:
            return
        for env_id in env_ids:
            self.set_powder_material_parameters(
                env_ids=[env_id],
                **{
                    name: self._rng.uniform(low, high)
                    for name, (low, high) in self._material_randomization.items()
                },
            )

    def get_powder_metrics(self, force_refresh: bool = False) -> PowderMetrics:
        current_step = int(self.common_step_counter)
        if (
            not force_refresh
            and self._last_metrics is not None
            and self._metrics_step == current_step
        ):
            return self._last_metrics

        positions_world_all: list[torch.Tensor] = []
        positions_spoon_all: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        heights_all: list[torch.Tensor] = []
        masses: list[torch.Tensor] = []
        totals: list[float] = []
        means: list[torch.Tensor] = []
        stds: list[torch.Tensor] = []
        minima: list[torch.Tensor] = []
        maxima: list[torch.Tensor] = []
        particle_mass_values: list[float] = []
        for env_id, cloud in enumerate(self._rigid_powder_clouds):
            positions_world = torch.as_tensor(
                cloud.positions().astype(np.float32, copy=False),
                dtype=torch.float32,
                device=self.device,
            )
            positions_spoon = self._world_to_spoon(
                positions_world, env_id
            )
            threshold_z = 0.94 + float(self._env_origins[env_id, 2])
            on_spoon = positions_world[:, 2] >= threshold_z
            heights = positions_spoon[on_spoon, 2]
            particle_mass = float(cloud.grain_mass_kg)
            mass = on_spoon.sum().to(torch.float32) * particle_mass
            zero = torch.zeros((), dtype=torch.float32, device=self.device)
            positions_world_all.append(positions_world)
            positions_spoon_all.append(positions_spoon)
            masks.append(on_spoon)
            heights_all.append(heights)
            particle_mass_values.append(particle_mass)
            masses.append(mass)
            totals.append(cloud.count * particle_mass)
            means.append(heights.mean() if heights.numel() else zero)
            stds.append(
                heights.std(unbiased=False) if heights.numel() else zero
            )
            minima.append(heights.min() if heights.numel() else zero)
            maxima.append(heights.max() if heights.numel() else zero)

        metrics = PowderMetrics(
            particle_positions_world=tuple(positions_world_all),
            particle_positions_spoon=tuple(positions_spoon_all),
            on_spoon_mask=tuple(masks),
            on_spoon_heights=tuple(heights_all),
            particle_mass_kg=float(particle_mass_values[0]),
            mass_on_spoon_kg=torch.stack(masses),
            total_mass_kg=torch.as_tensor(
                totals, dtype=torch.float32, device=self.device
            ),
            mean_height_m=torch.stack(means),
            std_height_m=torch.stack(stds),
            min_height_m=torch.stack(minima),
            max_height_m=torch.stack(maxima),
        )
        self._last_metrics = metrics
        self._metrics_step = current_step
        return metrics

    def get_powder_probe_features(
        self,
        *,
        force_refresh: bool = True,
        stationary_speed_diameters_per_s: float = 0.6,
    ) -> np.ndarray:
        """Return observable mass/motion features for powder identification.

        Columns are ``mass_fraction``, ``mass_delta_placeholder``,
        ``stationary_fraction``, effective-speed p50/p90/p99 and angular
        surface-speed p50/p90/p99.  The collector fills the mass-delta column
        after temporal sampling.  Velocity features are privileged simulator
        measurements standing in for real camera/optical-flow estimates.
        """
        threshold_scale = float(stationary_speed_diameters_per_s)
        if not math.isfinite(threshold_scale) or threshold_scale <= 0.0:
            raise ValueError(
                "stationary_speed_diameters_per_s must be positive and finite"
            )
        metrics = self.get_powder_metrics(force_refresh=force_refresh)
        output = np.zeros((self.num_envs, 9), dtype=np.float32)
        quantiles = (0.5, 0.9, 0.99)
        for env_id, cloud in enumerate(self._rigid_powder_clouds):
            mask = (
                metrics.on_spoon_mask[env_id]
                .detach()
                .cpu()
                .numpy()
                .astype(np.bool_, copy=False)
            )
            output[env_id, 0] = float(
                metrics.mass_on_spoon_kg[env_id]
                / metrics.total_mass_kg[env_id].clamp_min(1.0e-12)
            )
            velocities = cloud.velocities()
            linear_speed = np.linalg.norm(velocities[:, :3], axis=1)
            angular_surface_speed = (
                np.linalg.norm(velocities[:, 3:], axis=1)
                * np.asarray(cloud.envelope_radii_m, dtype=np.float64)
            )
            effective_speed = np.hypot(linear_speed, angular_surface_speed)
            if np.any(mask):
                effective_on_spoon = effective_speed[mask]
                angular_on_spoon = angular_surface_speed[mask]
                diameter = 2.0 * float(cloud.nominal_radius)
                output[env_id, 2] = float(
                    np.mean(effective_on_spoon < threshold_scale * diameter)
                )
                output[env_id, 3:6] = np.quantile(
                    effective_on_spoon, quantiles
                ).astype(np.float32)
                output[env_id, 6:9] = np.quantile(
                    angular_on_spoon, quantiles
                ).astype(np.float32)
        return output

    def get_powder_probe_pose_change_features(
        self,
        previous_poses: Sequence[np.ndarray],
        elapsed_s: float,
        *,
        stationary_speed_diameters_per_s: float = 0.6,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Measure probe motion from pose change instead of noisy raw velocity."""
        elapsed = float(elapsed_s)
        threshold_scale = float(stationary_speed_diameters_per_s)
        if elapsed <= 0.0 or not math.isfinite(elapsed):
            raise ValueError("elapsed_s must be positive and finite")
        if threshold_scale <= 0.0 or not math.isfinite(threshold_scale):
            raise ValueError(
                "stationary_speed_diameters_per_s must be positive and finite"
            )
        if len(previous_poses) != self.num_envs:
            raise ValueError("previous_poses must contain one array per environment")
        metrics = self.get_powder_metrics(force_refresh=True)
        output = np.zeros((self.num_envs, 9), dtype=np.float32)
        current_poses: list[np.ndarray] = []
        for env_id, cloud in enumerate(self._rigid_powder_clouds):
            current = cloud.poses()
            previous = np.asarray(previous_poses[env_id], dtype=np.float64)
            if previous.shape != current.shape:
                raise ValueError("previous powder poses have an incompatible shape")
            current_poses.append(current)
            mask = (
                metrics.on_spoon_mask[env_id]
                .detach()
                .cpu()
                .numpy()
                .astype(np.bool_, copy=False)
            )
            output[env_id, 0] = float(
                metrics.mass_on_spoon_kg[env_id]
                / metrics.total_mass_kg[env_id].clamp_min(1.0e-12)
            )
            linear_speed = np.linalg.norm(current[:, :3] - previous[:, :3], axis=1) / elapsed
            quaternion_dot = np.abs(np.sum(current[:, 3:7] * previous[:, 3:7], axis=1))
            angular_change = 2.0 * np.arccos(np.clip(quaternion_dot, 0.0, 1.0))
            angular_surface_speed = (
                angular_change
                / elapsed
                * np.asarray(cloud.envelope_radii_m, dtype=np.float64)
            )
            effective_speed = np.hypot(linear_speed, angular_surface_speed)
            if np.any(mask):
                effective_on_spoon = effective_speed[mask]
                angular_on_spoon = angular_surface_speed[mask]
                threshold = threshold_scale * 2.0 * float(cloud.nominal_radius)
                output[env_id, 2] = float(np.mean(effective_on_spoon < threshold))
                output[env_id, 3:6] = np.quantile(
                    effective_on_spoon, (0.5, 0.9, 0.99)
                ).astype(np.float32)
                output[env_id, 6:9] = np.quantile(
                    angular_on_spoon, (0.5, 0.9, 0.99)
                ).astype(np.float32)
        return output, current_poses

    def capture_probe_state(self) -> dict[str, Any]:
        """Capture a simulator branch point for action-conditioned probe queries.

        This state is deliberately an in-memory simulator utility, not an
        observation.  It lets the data collector apply several query actions
        to exactly the same post-identification powder configuration.
        """
        if any(phase != self._MACRO_IDLE for phase in self._macro_phases):
            raise RuntimeError("probe state can only be captured while macros are idle")
        return {
            "powder_poses": tuple(
                cloud.poses() for cloud in self._rigid_powder_clouds
            ),
            "powder_velocities": tuple(
                cloud.velocities() for cloud in self._rigid_powder_clouds
            ),
            "spoon_positions": self._spoon_positions.copy(),
            "spoon_rpys": self._spoon_rpys.copy(),
        }

    def capture_post_probe_state_template(self, env_id: int) -> dict[str, Any]:
        """Capture one simulator-only post-probe state in env-local coordinates.

        These arrays are an initialization artifact for SAC simulation. They
        must never be serialized into estimator records or observations.
        """
        if env_id < 0 or env_id >= self.num_envs:
            raise IndexError(env_id)
        poses = np.asarray(
            self._rigid_powder_clouds[env_id].poses(), dtype=np.float64
        ).copy()
        velocities = np.asarray(
            self._rigid_powder_clouds[env_id].velocities(), dtype=np.float64
        ).copy()
        if poses.ndim != 2 or poses.shape[1] != 7:
            raise RuntimeError("rigid powder poses must have shape (N, 7)")
        if velocities.shape != (poses.shape[0], 6):
            raise RuntimeError("rigid powder velocities must have shape (N, 6)")
        poses[:, :3] -= self._env_origins[env_id]
        return {
            "particle_poses_local": poses,
            "particle_velocities": velocities,
            "spoon_position_local": (
                self._spoon_positions[env_id] - self._env_origins[env_id]
            ).copy(),
            "spoon_rpy_rad": self._spoon_rpys[env_id].copy(),
        }

    def restore_post_probe_state_template(
        self,
        env_id: int,
        template: dict[str, Any],
    ) -> torch.Tensor:
        """Start one weighing episode from a previously probed physical state."""
        if env_id < 0 or env_id >= self.num_envs:
            raise IndexError(env_id)
        cloud = self._rigid_powder_clouds[env_id]
        poses = np.asarray(
            template["particle_poses_local"], dtype=np.float64
        ).copy()
        velocities = np.asarray(
            template["particle_velocities"], dtype=np.float64
        ).copy()
        spoon_position = np.asarray(
            template["spoon_position_local"], dtype=np.float64
        )
        spoon_rpy = np.asarray(template["spoon_rpy_rad"], dtype=np.float64)
        if poses.shape != (cloud.count, 7):
            raise ValueError(
                "post-probe particle poses do not match the environment geometry"
            )
        if velocities.shape != (cloud.count, 6):
            raise ValueError(
                "post-probe particle velocities do not match the environment geometry"
            )
        if spoon_position.shape != (3,) or spoon_rpy.shape != (3,):
            raise ValueError("post-probe spoon pose must contain position and RPY triples")
        if not all(
            np.isfinite(value).all()
            for value in (poses, velocities, spoon_position, spoon_rpy)
        ):
            raise ValueError("post-probe state template must be finite")
        poses[:, :3] += self._env_origins[env_id]
        self._cancel_macro_action([env_id])
        self._spoon_positions[env_id] = spoon_position + self._env_origins[env_id]
        self._spoon_rpys[env_id] = spoon_rpy
        cloud.set_poses_and_velocities(poses, velocities)
        self._write_spoon_pose(env_id, teleport=True)
        if env_id < len(self._rigid_contact_models):
            self._rigid_contact_models[env_id].invalidate()
        self._pending_initial_preparation[env_id] = False
        self.episode_length_buf[env_id] = 0
        self._cached_policy_observation = None
        self._last_metrics = None
        self._metrics_step = -1
        self._previous_mass_on_spoon_kg[env_id] = 0.0
        self._previous_mass_valid[env_id] = False
        self._last_policy_action[env_id] = 0.0
        self._success[env_id] = False
        self._overshoot[env_id] = False
        return self.refresh_reset_observations([env_id])

    def get_spoon_probe_sensor_snapshot(self) -> list[dict[str, Any]]:
        """Read only the load-cell and robot-proprioceptive probe channels."""
        metrics = self.get_powder_metrics(force_refresh=True)
        masses = metrics.mass_on_spoon_kg.detach().cpu().numpy()
        return [
            {
                "load_cell_mass_kg": float(masses[env_id]),
                "spoon_position_m": self._spoon_positions[env_id].copy(),
                "spoon_rpy_rad": self._spoon_rpys[env_id].copy(),
            }
            for env_id in range(self.num_envs)
        ]

    def restore_probe_state(self, state: dict[str, Any]) -> None:
        """Restore a branch point without exposing hidden powder parameters."""
        poses = tuple(state["powder_poses"])
        velocities = tuple(state["powder_velocities"])
        spoon_positions = np.asarray(state["spoon_positions"], dtype=np.float64)
        spoon_rpys = np.asarray(state["spoon_rpys"], dtype=np.float64)
        if len(poses) != self.num_envs or len(velocities) != self.num_envs:
            raise ValueError("probe state has an incompatible environment count")
        if spoon_positions.shape != self._spoon_positions.shape:
            raise ValueError("probe state has incompatible spoon positions")
        if spoon_rpys.shape != self._spoon_rpys.shape:
            raise ValueError("probe state has incompatible spoon orientations")

        ids = list(range(self.num_envs))
        self._cancel_macro_action(ids)
        self._spoon_positions[:] = spoon_positions
        self._spoon_rpys[:] = spoon_rpys
        for env_id, cloud in enumerate(self._rigid_powder_clouds):
            cloud.set_poses_and_velocities(poses[env_id], velocities[env_id])
            self._write_spoon_pose(env_id, teleport=True)
            if env_id < len(self._rigid_contact_models):
                self._rigid_contact_models[env_id].invalidate()
        self._last_metrics = None
        self._metrics_step = -1
        self._cached_policy_observation = None
        if self._previous_mass_on_spoon_kg is not None:
            self._previous_mass_on_spoon_kg.zero_()
        if self._previous_mass_valid is not None:
            self._previous_mass_valid.fill_(False)

    def begin_weighing_after_probe(
        self, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Start the task clock from the post-probe physical state."""
        ids = self._env_ids(env_ids)
        if any(self._macro_phases[env_id] != self._MACRO_IDLE for env_id in ids):
            raise RuntimeError("all probe macros must finish before weighing starts")
        self.episode_length_buf[ids] = 0
        self._cached_policy_observation = None
        self._previous_mass_on_spoon_kg[ids] = 0.0
        self._previous_mass_valid[ids] = False
        self._last_policy_action[ids] = 0.0
        if hasattr(self, "_success"):
            self._success[ids] = False
            self._overshoot[ids] = False
        return self.refresh_reset_observations(ids)

    def step_macro_recording(
        self,
        kind: str | MotionKind,
        amplitude: float | Sequence[float] = 0.0,
        speed_factor: float | Sequence[float] = 0.05,
        *,
        settle_time_s: float | None = None,
        sample_interval_s: float = 0.02,
        max_env_steps: int | None = None,
    ) -> tuple[Any, list[dict[str, Any]]]:
        """Execute one probe primitive and sample mass/motion during motion.

        Probe execution suppresses reward, termination and policy-observation
        updates.  Each record contains an ``(num_envs, 9)`` feature array and
        the corresponding spoon poses; it is intentionally separate from the
        SAC replay stream.
        """
        interval = float(sample_interval_s)
        control_dt = float(self.cfg.sim.dt) * int(self.cfg.decimation)
        if not math.isfinite(interval) or interval < control_dt:
            raise ValueError(
                f"sample_interval_s must be at least one control step ({control_dt})"
            )
        sample_stride = max(1, int(round(interval / control_dt)))
        step_limit = (
            int(self.cfg.macro_max_env_steps)
            if max_env_steps is None
            else int(max_env_steps)
        )
        if step_limit <= 0:
            raise ValueError("max_env_steps must be positive")

        previous_defer = self._defer_macro_evaluation
        self._defer_macro_evaluation = True
        records: list[dict[str, Any]] = []
        last_result = None
        previous_poses = [cloud.poses() for cloud in self._rigid_powder_clouds]
        previous_sample_step = 0
        try:
            self.start_macro_action(
                kind,
                amplitude,
                speed_factor,
                settle_time_s=settle_time_s,
            )
            zero_action = torch.zeros(
                (self.num_envs, 2), dtype=torch.float32, device=self.device
            )
            for internal_step in range(1, step_limit + 1):
                last_result = super().step(zero_action)
                completed = bool(np.all(self._macro_completion_latches))
                if internal_step % sample_stride == 0 or completed:
                    features, previous_poses = self.get_powder_probe_pose_change_features(
                        previous_poses,
                        (internal_step - previous_sample_step) * control_dt,
                    )
                    load_cell_mass_kg = (
                        self.get_powder_metrics()
                        .mass_on_spoon_kg.detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32, copy=True)
                    )
                    records.append(
                        {
                            "stage_time_s": internal_step * control_dt,
                            "features": features.copy(),
                            "load_cell_mass_kg": load_cell_mass_kg,
                            "spoon_position_m": self._spoon_positions.copy(),
                            "spoon_rpy_rad": self._spoon_rpys.copy(),
                        }
                    )
                    previous_sample_step = internal_step
                if completed:
                    self.finish_macro_action()
                    break
            else:
                self._cancel_macro_action()
                raise RuntimeError(
                    f"probe macro action did not finish within {step_limit} steps"
                )
        finally:
            self._defer_macro_evaluation = previous_defer
        if last_result is None:
            raise RuntimeError("probe macro action produced no environment step")
        return last_result, records

    def _world_to_spoon(
        self, positions_world: torch.Tensor, env_id: int
    ) -> torch.Tensor:
        orientation = _extrinsic_xyz_to_quat(self._spoon_rpys[env_id])
        x, y, z, w = map(float, orientation)
        rotation = torch.tensor(
            (
                (
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ),
                (
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ),
                (
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ),
            ),
            dtype=torch.float32,
            device=self.device,
        )
        origin = torch.as_tensor(
            self._spoon_positions[env_id],
            dtype=torch.float32,
            device=self.device,
        )
        return (positions_world - origin) @ rotation


# Preserve the original import contract used by the runner and trainer.
PowderWeighingDirectEnv = ParallelPowderWeighingDirectEnv
