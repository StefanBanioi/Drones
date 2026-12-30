# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause


import os
import sys

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR


@configclass
class ArmDroneCommunicationEnvCfg(DirectRLEnvCfg):
    episode_length_s = 8  # second
    decimation = 2  # (120Hz simulation, 60Hz inputs)
    action_space = 10  # this means we have 10 actions output. (for the drone 4 + the arm 6)
    safety_mode = os.getenv("DRONE_CAPTURE_MODE", "hybrid").lower()
    observation_space = int(os.getenv("DRONE_CAPTURE_OBS", "27" if safety_mode == "monitor" else "37"))
    state_space = 0
    debug_vis = os.getenv("DRONE_CAPTURE_VIS", "1" if os.path.basename(sys.argv[0]).lower() == "play.py" else "0") == "1"

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=True)
    robotDrone: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    thrust_to_weight = 1.9
    moment_scale = 0.8
    ur10_action_scale = (
        1.5708,  # Shoulder pan:  +/- 90 degrees
        0.7854,  # Shoulder lift: +/- 45 degrees
        0.7854,  # Elbow:         +/- 45 degrees
        0.7854,  # Wrist 1:       +/- 45 degrees
        1.5708,  # Wrist 2:       +/- 90 degrees
        0.7854,  # Wrist 3:       +/- 45 degrees
    )

    flight_x_limit = 2.5
    flight_y_limit = 2.5
    flight_z_min = 0.3
    flight_z_max = 4.0

    UR10_CFG = ArticulationCfg(
        prim_path="/World/envs/env_.*/UR10",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/UniversalRobots/UR10/ur10_instanceable.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,  # Set to True to disable gravity for the UR10 arm
                max_depenetration_velocity=2.0,
            ),
            activate_contact_sensors=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "shoulder_pan_joint": 1.5708,
                "shoulder_lift_joint": -0.7854,
                "elbow_joint": -0.7854,
                "wrist_1_joint": 0.0,
                "wrist_2_joint": 1.5708,
                "wrist_3_joint": 0.0,
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                effort_limit=87.0,
                stiffness=800.0,
                damping=40.0,
            ),
        },
    )
    """Configuration of UR-10 arm using implicit actuator models."""

    enable_wind = os.getenv("DRONE_CAPTURE_WIND", "0") == "1"
    lower_wind_scale = 0.30
    upper_wind_scale = 0.45

    # Legacy reward rates and gates for checkpoint replay and incremental ablations.
    distance_to_goal_reward_scale = 300.0
    smooth_landing_bonus = 180.0
    proximity_bonus = 250.0
    time_bonus_scale = 5.0
    orientation_reward_scale = 25.0
    alignment_reward = 25.0
    magnet_reward = 1000.0
    lin_vel_reward_scale = 0.0
    ang_vel_reward_scale = -1.0
    died_penalty = -100.0
    magnet_condition_distance = 0.40
    smooth_max_relative_speed = 10.0**0.5
    magnet_max_relative_speed = 15.0**0.5
    magnet_time_threshold_in_seconds = 1.0 if os.getenv("DRONE_CAPTURE_STRICT") == "1" else 0.25
    strict_input = os.getenv("DRONE_CAPTURE_STRICT_INPUT") == "1"
    approach_zone = 0.90
    alignment_threshold = 0.70

    # No physical plate exists in this asset. Every measured arm contact is forbidden.
    # Provisional virtual capture settings in SI units.
    capture_radius = 0.25
    capture_speed = 0.75 if os.getenv("DRONE_CAPTURE_STRICT") == "1" else 1.25
    capture_cos = 0.90 if os.getenv("DRONE_CAPTURE_STRICT") == "1" else 0.85
    plate_cos = 0.70
    contact_threshold_n = 0.0
    # Ordered by physical chain, independent of articulation body index order.
    # Provisional proxy radii for the 7 collision-bearing UR10 bodies in metres.
    arm_proxy_radii = (0.095, 0.090, 0.082, 0.071, 0.060, 0.056, 0.050)
    hull_radius = 0.060
    rotor_radius = 0.070
    warning = 0.15
    critical = 0.05
    recovery_exit = 0.10
    recovery_stable_s = 0.20
    prediction_s = 0.10
    cone_height = 0.45
    cone_radius = 0.15
    cone_slope = 0.57735026919  # tan(30 degrees)
    cone_blend = 0.03
    spawn_margin = 0.02
    arm_penalty = -300.0
    win_bonus = 300.0
    near_cost = 12.0
    closing_cost = 12.0
    cone_cost = 6.0
    spin_cost = 6.0
    spin_ref = 4.0
    time_cost = 1.0
    goal_gain = 50.0
    escape_gain = 10.0
    gamma = 0.99
    vis_limit = int(os.getenv("DRONE_CAPTURE_VIS_ENVS", "4"))
    show_fireworks = os.getenv("DRONE_CAPTURE_FIREWORKS", "1") == "1"
    show_magnet = True
    show_geometry = os.getenv("DRONE_CAPTURE_PRESENT") != "1"
    show_clearance = os.getenv("DRONE_CAPTURE_PRESENT") != "1"
    show_rotors = False
    show_frustum = os.getenv("DRONE_CAPTURE_PRESENT") != "1"
    show_closest = os.getenv("DRONE_CAPTURE_PRESENT") != "1"
    show_recovery = os.getenv("DRONE_CAPTURE_PRESENT") != "1"
    show_status = True
    show_approach = os.getenv("DRONE_CAPTURE_PRESENT") != "1"
    show_wind = True
    grid_interval = 30
    grid_limit = 20
    grid_columns = 4
