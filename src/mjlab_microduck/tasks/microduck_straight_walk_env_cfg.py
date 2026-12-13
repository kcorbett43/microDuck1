"""Flat-ground walking at a fixed speed along the world's positive X axis."""

from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg

from .microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

TARGET_SPEED_MPS = 0.20


def make_microduck_straight_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play)
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (TARGET_SPEED_MPS, TARGET_SPEED_MPS)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.rel_world_envs = 1.0

    # Preserve the world-space direction even when the duck yaws off course.
    twist.heading_command = True
    twist.rel_heading_envs = 1.0
    twist.ranges.heading = (0.0, 0.0)
    twist.ranges.ang_vel_z = (-0.5, 0.5)

    twist.rel_standing_envs = 0.0
    twist.rel_forward_envs = 0.0  # The stock forward-only sampler clamps speed to 0.3 m/s.
    twist.rel_turn_in_place_envs = 0.0
    del cfg.curriculum["standing_envs"]
    del cfg.curriculum["head_pose_range"]
    del cfg.curriculum["body_pose_range"]

    cfg.events["reset_base"].params["pose_range"].update(
        x=(0.0, 0.0), y=(0.0, 0.0), yaw=(0.0, 0.0)
    )
    cfg.events.pop("push_robot", None)
    return cfg


MicroduckStraightWalkRlCfg = deepcopy(MicroduckRlCfg)
MicroduckStraightWalkRlCfg.experiment_name = "straight_walk"
MicroduckStraightWalkRlCfg.run_name = "straight_walk"
