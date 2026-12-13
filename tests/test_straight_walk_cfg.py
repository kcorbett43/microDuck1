import pytest
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import mjlab_microduck.tasks  # noqa: F401 (registers tasks)

STRAIGHT_WALK_TASK = "Mjlab-StraightWalk-Flat-MicroDuck"
VELOCITY_TASK = "Mjlab-Velocity-Flat-MicroDuck"


@pytest.mark.parametrize("play", [False, True])
def test_registered_task_has_fixed_world_velocity_and_heading(play):
    cfg = load_env_cfg(STRAIGHT_WALK_TASK, play=play)
    twist = cfg.commands["twist"]
    assert cfg.scene.terrain.terrain_type == "plane"
    assert twist.ranges.lin_vel_x == (0.20, 0.20)
    assert twist.ranges.lin_vel_y == (0.0, 0.0)
    assert twist.rel_world_envs == 1.0
    assert twist.heading_command and twist.rel_heading_envs == 1.0
    assert twist.ranges.heading == (0.0, 0.0)
    lo, hi = twist.ranges.ang_vel_z
    assert lo < 0.0 < hi
    assert twist.rel_standing_envs == twist.rel_forward_envs == twist.rel_turn_in_place_envs == 0.0

    pose_range = cfg.events["reset_base"].params["pose_range"]
    assert all(pose_range[axis] == (0.0, 0.0) for axis in ("x", "y", "yaw"))
    assert "push_robot" not in cfg.events
    assert {"standing_envs", "head_pose_range", "body_pose_range"}.isdisjoint(cfg.curriculum)
    assert cfg.rewards["track_linear_velocity"].weight > 0.0
    assert cfg.rewards["track_angular_velocity"].weight > 0.0


def test_standard_velocity_task_keeps_its_command_ranges_and_experiment_name():
    cfg = load_env_cfg(VELOCITY_TASK)
    assert cfg.commands["twist"].ranges.lin_vel_x == (-0.4, 0.4)
    assert "standing_envs" in cfg.curriculum
    assert load_rl_cfg(VELOCITY_TASK).experiment_name == "velocity"
    assert load_rl_cfg(STRAIGHT_WALK_TASK).experiment_name == "straight_walk"
