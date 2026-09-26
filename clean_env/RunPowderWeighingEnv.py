"""Smoke-test the powder task using Isaac Lab's AppLauncher."""

"""
PowderMetrics粒子类型下属接口
metrics = env.get_powder_metrics() 用于数据更新
对于metrics变量
位置：
metrics.particle_positions_world (n,3)描述每个粒子坐标
metrics.particle_positions_spoon (n,3)粒子相对于勺子点(0,0,1)坐标
metrics.on_spoon_mask (n) 是否在勺子上 T/F
metrics.on_spoon_heights(n) 勺上粒子在勺子局部坐标系中的Z坐标

质量：
metrics.particle_mass_kg单个粒子质量
metrics.mass_on_spoon_kg勺子上粉末质量
mass_mg = metrics.mass_on_spoon_kg.item() * 1e6
metrics.total_mass_kg粒子总质量

勺上粒子高度信息
metrics.mean_height_m.item()
metrics.std_height_m.item()
metrics.min_height_m.item()
metrics.max_height_m.item()

"""



import argparse
import faulthandler
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


faulthandler.enable()

parser = argparse.ArgumentParser(
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)
parser.add_argument(
    "--episode-length-s",
    type=float,
    default=100.0,
    help="maximum simulated duration of one episode",
)#每个轨迹的总时长
parser.add_argument(
    "--agent-steps",
    type=int,
    default=100,
    help="number of complete Roll-then-Shake agent actions to execute",
)
parser.add_argument(
    "--num-envs",
    type=int,
    default=4,
    help="number of independent rigid-grain environments advanced in parallel",
)
parser.add_argument(
    "--spoon-usd",
    type=Path,
    default=None,
    help="optional spoon USD overriding the environment default",
)
parser.add_argument(
    "--source-spoon-path",
    type=str,
    default="/World/SimSpoon",
    help="source prim referenced from --spoon-usd",
)
parser.add_argument(
    "--smoke-action",
    type=float,
    nargs=4,
    metavar=("SHAKE_AMPLITUDE", "SHAKE_SPEED", "SHAKE_INCLINE", "ROLL_AMPLITUDE"),
    default=(0.75, 1.0, 0.55, 0.5),
    help="normalized four-dimensional action repeated by the smoke test",
)
parser.add_argument(
    "--settle-time",
    type=float,
    default=0.5,
    help="simulated hold time after the complete Roll-then-Shake action (s)",
)#复合动作执行完成后的静止时间

parser.add_argument(
    "--target-mass-kg",
    type=float,
    default=1e-6*300.0,
    help="target-mass-kg",
)
parser.add_argument(
    "--upper-tolerance-mass-mg",
    type=float,
    default=20.0,
    help="upper-tolerance-mass-mg",
)
parser.add_argument(
    "--lower-tolerance-mass-mg",
    type=float,
    default=20.0,
    help="lower-tolerance-mass-mg",
)

reward_group = parser.add_argument_group("reward parameters")
reward_group.add_argument(
    "--reward-mass-error-weight",
    type=float,
    default=1.0,
    help="weight of the normalized absolute mass error",
)
reward_group.add_argument(
    "--reward-flatness-weight",
    type=float,
    default=0.1,
    help="weight of the normalized powder-height deviation",
)
reward_group.add_argument(
    "--reward-flatness-reference-m",
    type=float,
    default=0.001,
    help="height deviation used to normalize the flatness penalty (m)",
)
reward_group.add_argument(
    "--reward-success-bonus",
    type=float,
    default=1.0,
    help="terminal reward added when the target tolerance is reached",
)
reward_group.add_argument(
    "--reward-overshoot-penalty",
    type=float,
    default=1.0,
    help="terminal penalty magnitude when too little powder remains",
)

powder_group = parser.add_argument_group("powder parameters")
powder_group.add_argument(
    "--powder-center-xy",
    type=float,
    nargs=2,
    metavar=("X", "Y"),
    default=(-0.017, 0.0),
    help="initial rigid-grain block center in spoon-local X/Y (m)",
)
powder_group.add_argument(
    "--powder-planform-size",
    type=float,
    nargs=2,
    metavar=("X", "Y"),
    default=(0.036, 0.005),
    help="initial rigid-grain block X/Y extent (m)",
)
powder_group.add_argument(
    "--block-bottom-z", type=float, default=1.0040,
    help="lowest collision envelope of the initial charge (m)",
)
powder_group.add_argument(
    "--particle-count", type=int, default=1000,
    help="number of independent representative rigid grains per environment",
)
powder_group.add_argument(
    "--particle-radius",
    type=float,
    default=0.0005,
    help="nominal representative-grain radius (m)",
)
powder_group.add_argument(
    "--spacing-scale",
    type=float,
    default=3.2,
    help="initial center spacing divided by nominal radius",
)
powder_group.add_argument(
    "--density",
    type=float,
    default=2000.0,
    help="nominal sphere-equivalent grain density (kg/m^3)",
)
powder_group.add_argument(
    "--shape", choices=("sphere", "triangle_trimer", "sphere_trimer_mix"),
    default="sphere_trimer_mix",
)
powder_group.add_argument(
    "--trimer-fraction", type=float, default=0.12,
    help="fraction of rigid grains represented by volume-matched trimers",
)
powder_group.add_argument(
    "--static-friction", type=float, default=0.80,
)
powder_group.add_argument(
    "--dynamic-friction", type=float, default=0.56,
)
powder_group.add_argument(
    "--linear-damping", type=float, default=0.04,
)
powder_group.add_argument(
    "--angular-damping", type=float, default=1.50,
)
powder_group.add_argument(
    "--cohesion-bond-number", type=float, default=0.20,
)
powder_group.add_argument(
    "--rolling-resistance-coefficient", type=float, default=0.08,
)
powder_group.add_argument(
    "--powder-color",
    type=float,
    nargs=3,
    metavar=("R", "G", "B"),
    default=(0.92, 0.58, 0.12),
    help="display color; each channel must be in [0, 1]",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.physx
import omni.usd
import torch
from pxr import UsdPhysics

from PowderWeighingDirectEnv import (
    PowderWeighingDirectEnv,
    PowderWeighingEnvCfg,
)


def _make_env_cfg() -> PowderWeighingEnvCfg:
    """Create an environment config with command-line powder overrides."""
    cfg = PowderWeighingEnvCfg()
    if args_cli.episode_length_s <= 0.0:
        parser.error("--episode-length-s must be positive")
    if args_cli.agent_steps <= 0:
        parser.error("--agent-steps must be positive")
    if args_cli.num_envs <= 0:
        parser.error("--num-envs must be positive")
    if any(not 0.0 <= value <= 1.0 for value in args_cli.smoke_action):
        parser.error("--smoke-action values must be in [0, 1]")
    if args_cli.settle_time < 0.0:
        parser.error("--settle-time must be non-negative")
    if args_cli.reward_flatness_reference_m <= 0.0:
        parser.error("--reward-flatness-reference-m must be positive")
    non_negative_reward_parameters = {
        "--reward-mass-error-weight": args_cli.reward_mass_error_weight,
        "--reward-flatness-weight": args_cli.reward_flatness_weight,
        "--reward-success-bonus": args_cli.reward_success_bonus,
        "--reward-overshoot-penalty": args_cli.reward_overshoot_penalty,
    }
    for name, value in non_negative_reward_parameters.items():
        if value < 0.0:
            parser.error(f"{name} must be non-negative")
    #保留轨迹总长和静止时间
    cfg.episode_length_s = args_cli.episode_length_s
    cfg.scene.num_envs = args_cli.num_envs
    if args_cli.spoon_usd is not None:
        spoon_usd = args_cli.spoon_usd.expanduser().resolve()
        if not spoon_usd.is_file():
            parser.error(f"--spoon-usd does not exist: {spoon_usd}")
        cfg.usd_path = str(spoon_usd)
        cfg.source_spoon_path = args_cli.source_spoon_path
    cfg.macro_settle_time_s = args_cli.settle_time
    cfg.upper_tolerance_mass_mg=args_cli.upper_tolerance_mass_mg
    cfg.lower_tolerance_mass_mg=args_cli.lower_tolerance_mass_mg
    cfg.target_mass_kg=args_cli.target_mass_kg
    cfg.reward_mass_error_weight = args_cli.reward_mass_error_weight
    cfg.reward_flatness_weight = args_cli.reward_flatness_weight
    cfg.reward_flatness_reference_m = args_cli.reward_flatness_reference_m
    cfg.reward_success_bonus = args_cli.reward_success_bonus
    cfg.reward_overshoot_penalty = args_cli.reward_overshoot_penalty
    cfg.powder.center = (
        float(args_cli.powder_center_xy[0]),
        float(args_cli.powder_center_xy[1]),
        float(cfg.powder.center[2]),
    )
    cfg.powder.size = (
        float(args_cli.powder_planform_size[0]),
        float(args_cli.powder_planform_size[1]),
        float(cfg.powder.size[2]),
    )
    cfg.powder.block_bottom_z = float(args_cli.block_bottom_z)
    cfg.powder.color = tuple(args_cli.powder_color)
    scalar_overrides = {
        "particle_count": args_cli.particle_count,
        "particle_radius": args_cli.particle_radius,
        "spacing_scale": args_cli.spacing_scale,
        "density": args_cli.density,
        "shape": args_cli.shape,
        "trimer_fraction": args_cli.trimer_fraction,
        "static_friction": args_cli.static_friction,
        "dynamic_friction": args_cli.dynamic_friction,
        "linear_damping": args_cli.linear_damping,
        "angular_damping": args_cli.angular_damping,
        "cohesion_bond_number": args_cli.cohesion_bond_number,
        "rolling_resistance_coefficient": (
            args_cli.rolling_resistance_coefficient
        ),
    }
    for name, value in scalar_overrides.items():
        setattr(cfg.powder, name, value)

    if any(not 0.0 <= channel <= 1.0 for channel in cfg.powder.color):
        parser.error("--powder-color channels must be in [0, 1]")
    return cfg


def main() -> None:
    cfg = _make_env_cfg()
    print(
        "[RUN] Effective powder parameters: "
        f"center={cfg.powder.center}, size={cfg.powder.size}, "
        f"block_bottom_z={cfg.powder.block_bottom_z}, "
        f"particle_count={cfg.powder.particle_count}, "
        f"particle_radius={cfg.powder.particle_radius}, "
        f"spacing_scale={cfg.powder.spacing_scale}, "
        f"density={cfg.powder.density}, shape={cfg.powder.shape}, "
        f"trimer_fraction={cfg.powder.trimer_fraction}, "
        f"static_friction={cfg.powder.static_friction}, "
        f"dynamic_friction={cfg.powder.dynamic_friction}, "
        f"linear_damping={cfg.powder.linear_damping}, "
        f"angular_damping={cfg.powder.angular_damping}, "
        f"cohesion_bond_number={cfg.powder.cohesion_bond_number}, "
        f"rolling_resistance_coefficient="
        f"{cfg.powder.rolling_resistance_coefficient}, "
        f"color={cfg.powder.color}",
        flush=True,
    )
    print("[RUN] Constructing PowderWeighingDirectEnv...", flush=True)
    env = PowderWeighingDirectEnv(cfg)
    stage = omni.usd.get_context().get_stage()
    physics_scenes = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if prim.IsA(UsdPhysics.Scene)
    ]
    readback_suppressed = (
        omni.physx.get_physx_interface().is_readback_suppressed()
    )
    print(
        f"[RUN] PhysicsScene prims: {physics_scenes}; "
        f"configured gravity={env.cfg.sim.gravity}; "
        f"readback_suppressed={readback_suppressed}",
        flush=True,
    )
    print("[RUN] Environment constructed; resetting...", flush=True)
    observations, _ = env.reset()
    print(
        "[RUN] Observation shape:",
        observations["policy"].shape,
        flush=True,
    )
    print(
        "[RUN] Initial spoon mass (mg):",
        observations["policy"][:, 0] * 1.0e6,
        flush=True,
    )
    for _ in range(args_cli.agent_steps):
        action=torch.tensor(
            [args_cli.smoke_action] * env.num_envs,
            dtype=torch.float32,
            device=env.device,
        )
        """
        Continuous SAC action:
        [shake_amplitude, shake_speed, shake_incline, roll_amplitude]

        Each normalized component is in [0, 1]. The environment executes
        Roll -> 0.1 s settle -> Incline -> Shake -> restore tip-up 5 degrees ->
        final settle, and returns one reward.
        """
        (
            observations,
            rewards,
            terminated,
            truncated,
            extras,
        ) = env.step(action)
        print(f"Observations:\n{observations['policy']}")
        print(f"Reward{rewards}")
        print(f"Terminated{terminated}")
        print(f"Timeout{truncated}")
        # Reuse the final macro observation's particle readback.
        metrics = env.get_powder_metrics()
        mass_mg = metrics.mass_on_spoon_kg.detach().cpu() * 1e6
        total_mass_mg = metrics.total_mass_kg.detach().cpu() * 1e6
        mean_h = metrics.mean_height_m.detach().cpu()
        std_h = metrics.std_height_m.detach().cpu()
        print(
            f"Spoon Weight (mg){mass_mg}\n"
            f"Total Weight (mg){total_mass_mg}\n"
            f"Mean Height (m){mean_h}\nStd Height (m){std_h}"
        )


        #if bool(torch.any(terminated | truncated).item()):
        #    break
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
