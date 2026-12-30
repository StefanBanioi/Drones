# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import os
import shutil
import sys
import time

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor, ContactSensorCfg

from . import arm_drone_safety as safety
from .arm_drone_communication_env_cfg import ArmDroneCommunicationEnvCfg
from .arm_drone_geometry import arm_chain, collision, inventory, walk


class ArmDroneCommunicationEnv(DirectRLEnv):
    cfg: ArmDroneCommunicationEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        self._visuals = None
        self._snapshot = None
        self.mode = cfg.safety_mode
        if self.mode not in ("monitor", "contact", "clearance", "direction", "hybrid", "progress"):
            raise ValueError(f"Unknown DRONE_CAPTURE_MODE {self.mode}")
        if cfg.observation_space not in (27, 37) or not 0 < cfg.critical < cfg.recovery_exit < cfg.warning:
            raise ValueError("Check DRONE_CAPTURE_OBS and clearance settings")
        if cfg.decimation < 1 or cfg.grid_interval < 1 or cfg.vis_limit < 1:
            raise ValueError("Invalid sensor or debug interval")
        cfg.robotDrone = cfg.robotDrone.copy()
        cfg.robotDrone.spawn.activate_contact_sensors = True
        super().__init__(cfg, render_mode, **kwargs)
        self._step_count = 0
        self._processed = -1
        self._pending = None
        self._play = os.path.basename(sys.argv[0]).lower() == "play.py"
        self._show_grid = os.getenv("DRONE_CAPTURE_GRID", "1" if self._play else "0") == "1"
        self._magnet_required_steps = max(1, math.ceil(cfg.magnet_time_threshold_in_seconds / self.step_dt))
        self._old_steps = math.ceil(1.0 / self.step_dt)
        print(
            f"[DroneCapture magnet] d<{cfg.capture_radius}m speed<{cfg.capture_speed}m/s alignment>{cfg.capture_cos} plate_z>{cfg.plate_cos} TOP gap>0 no impact, {self._magnet_required_steps} consecutive steps. v1.1 observation={cfg.strict_input}"
        )
        self._stable_steps = max(1, math.ceil(cfg.recovery_stable_s / self.step_dt))

        def zeros(*shape, dtype=torch.float):
            return torch.zeros((self.num_envs, *shape), device=self.device, dtype=dtype)

        # Each completed episode enters the window once, including startup failures.
        self._window = torch.zeros((4096, 5), device=self.device)
        self._cursor = self._filled = 0
        self._window_sum = torch.zeros(5, device=self.device)
        self._primed = False
        self._actions = zeros(10)
        self._thrust, self._moment = zeros(1, 3), zeros(1, 3)
        self.wind_force, self.active_wind_force = zeros(1, 3), zeros(1, 3)
        self.wind_timer, self.wind_gust_timer, self.wind_gust_cooldown = zeros(), zeros(), zeros()
        self._hold, self._stable, self._duration = [zeros(dtype=torch.long) for _ in range(3)]
        self._legacy_hold = zeros(dtype=torch.long)
        self._strict_hold = zeros(dtype=torch.long)
        self._strict_best = zeros(dtype=torch.long)
        self._best_hold = zeros(dtype=torch.long)
        self._burst_start = zeros(dtype=torch.long).fill_(-10000)
        self._burst_center = zeros(3)
        self._breaks = torch.zeros(8, device=self.device, dtype=torch.long)
        self._recovering, self._ever = zeros(dtype=torch.bool), zeros(dtype=torch.bool)
        self._phi, self._extra = zeros(), zeros(10)
        self._x = zeros(3)
        self._x[:, 0] = 1.0
        self._episode = {
            k: zeros()
            for k in (
                "arm",
                "rotor_contact",
                "rotor_proxy",
                "ground",
                "entries",
                "recovered",
                "unsafe_s",
                "recovery_s",
                "peak_n",
                "impulse_ns",
                "min_m",
                "steps",
                "near_ee_hit",
            )
        }
        self._episode["min_m"].fill_(float("inf"))
        self._terms = {}
        self._started = None
        self._capture_stats = torch.zeros(7, device=self.device)
        self._first = zeros(3)
        self._legacy_won = zeros(dtype=torch.bool)
        self._totals = torch.zeros(7, device=self.device, dtype=torch.long)
        self._flash = zeros(3)
        self._flash_until = zeros(dtype=torch.long)
        self._body_id = self._DroneRobot.find_bodies("body")[0]

        # Cache the UR10 end-effector body index
        ee_body_ids, _ = self._finalUr10.find_bodies("ee_link")

        # Resolve UR10 joints in the intended action order
        ur10_joint_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ]

        self._ur10_joint_ids, _ = self._finalUr10.find_joints(ur10_joint_names, preserve_order=True)

        if len(self._ur10_joint_ids) != 6:
            raise RuntimeError("Expected six UR10 control joints.")

        self._ur10_action_scale = torch.tensor(self.cfg.ur10_action_scale, dtype=torch.float32, device=self.device)

        print("[CONTROL] UR10 joint order:", [self._finalUr10.joint_names[i] for i in self._ur10_joint_ids])

        if len(ee_body_ids) != 1:
            raise RuntimeError("Expected exactly one UR10 ee_link body.")

        self._ee_body_id = ee_body_ids[0]

        # Physically consistent scaling of the Crazyflie
        scale = self._DroneRobot.cfg.spawn.scale
        scale_factor = 1.0 if scale is None else float(scale[0])

        # Ensure uniform geometric scaling
        if scale is not None and not all(abs(axis - scale_factor) < 1e-6 for axis in scale):
            raise ValueError("Drone scaling must be uniform.")

        print(f"[PHYSICS] Drone scale factor: {scale_factor}")

        physx_view = self._DroneRobot.root_physx_view

        masses = physx_view.get_masses().clone()
        inertias = physx_view.get_inertias().clone()

        masses *= scale_factor**3
        inertias *= scale_factor**5

        env_indices = torch.arange(self.num_envs, dtype=torch.int32, device="cpu")

        physx_view.set_masses(masses, env_indices)
        physx_view.set_inertias(inertias, env_indices)

        self._robot_mass = self._DroneRobot.root_physx_view.get_masses()[0].sum()

        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()

        print(
            f"[DroneCapture] mode={self.mode} obs={cfg.observation_space} mass={self._robot_mass.item():.4f} kg "
            f"dt={self.step_dt:.6f} wind={cfg.enable_wind} virtual capture, all arm contacts forbidden"
        )
        self._drone_ids, _ = self._DroneRobot.find_bodies(
            ["body", "m1_prop", "m2_prop", "m3_prop", "m4_prop"], preserve_order=True
        )
        self._names = self._chain[:-1]
        self._link_ids = [self._finalUr10.body_names.index(name) for name in self._chain]
        self._radii = torch.tensor(cfg.arm_proxy_radii, device=self.device, dtype=torch.float32)
        self._sizes = torch.tensor(
            [cfg.hull_radius] + [cfg.rotor_radius] * 4, device=self.device, dtype=torch.float32
        )
        print(f"[DroneCapture] Live link proxies: {self._names}, radii={cfg.arm_proxy_radii}", flush=True)
        offsets = self._DroneRobot.data.body_link_pos_w[0, self._drone_ids]
        self._spawn_sizes = (torch.linalg.vector_norm(offsets - offsets[:1], dim=1) + self._sizes).max().expand(5)
        self._rotor_channels = [i for i, name in enumerate(self._reporting) if name != "body"]
        for name in ("_rotor_channels", "_link_ids", "_drone_ids", "_ur10_joint_ids"):
            setattr(self, name, torch.as_tensor(getattr(self, name), dtype=torch.long, device=self.device))
        for sensor in self._arm_sensors + self._ground_sensors:
            hist = sensor.data.force_matrix_w_history
            if hist is None or hist.shape[:3] != (self.num_envs, cfg.decimation, 1) or hist.shape[3] == 0:
                raise RuntimeError(f"Invalid contact history at {sensor.cfg.prim_path}")
        print(
            f"[DroneCapture] reporting {self._reporting}, {len(self._names)} hazardous links, "
            f"{cfg.decimation} samples per step, ground filters={len(self._ground_sensors)}"
        )
        self.set_debug_vis(cfg.debug_vis and (self.sim.has_gui() or self.sim.has_rtx_sensors()))

    def _setup_scene(self):
        self._DroneRobot = Articulation(self.cfg.robotDrone)
        self._finalUr10 = Articulation(self.cfg.UR10_CFG)
        self.scene.articulations["robotDrone"] = self._DroneRobot
        self.scene.articulations["UR10"] = self._finalUr10
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        stage = self.sim.get_initial_stage()
        base = "/World/envs/env_0"
        drone = inventory(stage, base + "/Robot")
        arm = inventory(stage, base + "/UR10")
        if not drone or not arm or not any(p.endswith("/body") for p in drone):
            raise RuntimeError(
                "Missing physical collision geometry. Inspect [DroneCapture asset] before training."
            )
        self._chain = arm_chain(arm, self.cfg.arm_proxy_radii)
        print("[DroneCapture scene] Inventory OK. Cloning environments with live link proxies.", flush=True)
        self.scene.clone_environments(copy_from_source=False)
        if str(self.device) == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        self._arm_sensors, self._ground_sensors, self._reporting = [], [], []

        def pattern(path):
            return path.replace(base + "/", "/World/envs/env_.*/", 1)

        print("[DroneCapture scene] Clones created. Inspecting ground.", flush=True)
        ground = [str(p.GetPath()) for p in walk(stage.GetPrimAtPath(self.cfg.terrain.prim_path)) if collision(p)]
        if not ground:
            raise RuntimeError("Ground collider missing. Inspect terrain before training.")
        # One monitored rigid body per sensor. Keep ground and arm groups separate.
        for path in drone:
            label = path.split("/")[-1]
            self._reporting.append(label)
            for key, filters, group in (
                ("arm", [pattern(x) for x in arm], self._arm_sensors),
                ("floor", ground, self._ground_sensors),
            ):
                print(f"[DroneCapture scene] Registering {key} sensor on {label}: {filters}", flush=True)
                sensor = ContactSensor(
                    ContactSensorCfg(
                        prim_path=pattern(path),
                        filter_prim_paths_expr=filters,
                        update_period=0.0,
                        history_length=self.cfg.decimation,
                    )
                )
                self.scene.sensors[f"drone_capture_{key}_{label}"] = sensor
                group.append(sensor)
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)
        print("[DroneCapture scene] Sensors registered. Starting PhysX.", flush=True)

    def _pre_physics_step(self, actions: torch.Tensor):
        # Clamp actions to [-1, 1]
        self._actions = actions.clamp(-1.0, 1.0)
        if self._started is None:
            self._started = time.perf_counter()
        self.extras["log"] = {}
        self._in_step = True
        self._step_count += 1

        # ----------------------------------------------------------------------
        # Drone thrust and body torques
        # ----------------------------------------------------------------------
        # Scale thrust relative to weight (maps action[0] in [-1,1] → [0, thrust_to_weight * weight])
        thrust_cmd = self.cfg.thrust_to_weight * self._robot_weight * (self._actions[:, 0] + 1.0) / 2.0
        # Safety clamp to avoid crazy impulses
        thrust_cmd = torch.clamp(thrust_cmd, 0.0, 2.5 * self._robot_weight)
        self._thrust[:, 0, 2] = thrust_cmd

        # Map normalized actions to body-frame torques [N·m].
        # Actions are already clamped to [-1, 1].
        self._moment[:, 0, :] = self.cfg.moment_scale * self._actions[:, 1:4]

        # ==========================================================
        # UR10 joint position control
        # ==========================================================

        # Default joint configuration
        default_joint_pos = self._finalUr10.data.default_joint_pos[:, self._ur10_joint_ids]

        # Map normalized actions to offsets from the default pose
        joint_target_pos = default_joint_pos + self._actions[:, 4:] * self._ur10_action_scale

        # Respect articulation soft joint position limits
        joint_limits = self._finalUr10.data.soft_joint_pos_limits[:, self._ur10_joint_ids, :]

        joint_target_pos = torch.clamp(joint_target_pos, min=joint_limits[..., 0], max=joint_limits[..., 1])

        # Apply joint position targets
        self._finalUr10.set_joint_position_target(joint_target_pos, joint_ids=self._ur10_joint_ids)

    def _apply_action(self):
        if self.cfg.enable_wind:
            dt = self.cfg.sim.dt
            self.wind_timer -= dt
            change = self.wind_timer <= 0
            dirs = torch.nn.functional.normalize(torch.randn_like(self.wind_force[:, 0, :2]), dim=-1)
            mag = torch.empty_like(self.wind_timer).uniform_(self.cfg.lower_wind_scale, self.cfg.upper_wind_scale)
            self.wind_force[:, 0, :2] = torch.where(
                change[:, None], dirs * mag[:, None], self.wind_force[:, 0, :2]
            )
            # Both original clocks run concurrently. Resampling waits for both.
            duration = torch.maximum(
                torch.empty_like(mag).uniform_(0.5, 1.5), torch.empty_like(mag).uniform_(1, 3)
            )
            self.wind_timer = torch.where(change, duration, self.wind_timer)
            self.wind_gust_timer -= dt
            self.wind_gust_cooldown -= dt
            ended = self.wind_gust_timer <= 0
            start = ended & (self.wind_gust_cooldown <= 0) & (torch.rand_like(mag) < 0.02)
            gust = torch.nn.functional.normalize(torch.randn_like(self.active_wind_force), dim=-1)
            gust *= torch.empty_like(mag).uniform_(0.1, 0.3)[:, None, None]
            self.active_wind_force = torch.where(
                start[:, None, None], gust, torch.where(ended[:, None, None], 0.0, self.active_wind_force)
            )
            self.wind_gust_timer = torch.where(
                start, torch.empty_like(mag).uniform_(0.15, 0.4), self.wind_gust_timer
            )
            self.wind_gust_cooldown = torch.where(
                start, torch.empty_like(mag).uniform_(1, 3), self.wind_gust_cooldown
            )
            force = (
                self._thrust
                + safety.inverse_rotate(
                    self._DroneRobot.data.root_quat_w, (self.wind_force + self.active_wind_force)[:, 0]
                )[:, None]
            )
        else:
            force = self._thrust
        self._DroneRobot.set_external_force_and_torque(forces=force, torques=self._moment, body_ids=self._body_id)

    def _geometry(self, ids=slice(None)):
        d = self._DroneRobot.data.body_link_state_w[ids]
        a = self._finalUr10.data.body_link_state_w[ids]
        chain = a[:, self._link_ids]
        return safety.assess(
            self.cfg,
            d[:, self._drone_ids],
            chain[:, :-1],
            chain[:, 1:, :3],
            self._radii,
            self._sizes,
            a[:, self._ee_body_id],
            self._x[ids],
        )

    def _get_observations(self):
        d, a = self._DroneRobot.data, self._finalUr10.data
        if self._pending is not None:
            ids = self._pending
            reset = self._geometry(ids)
            self._phi[ids] = safety.potential(self.cfg, reset)
            self._extra[ids] = safety.features(
                reset, d.root_quat_w[ids], self._hold[ids], self._magnet_required_steps
            )
            self._pending = None
        rel = safety.inverse_rotate(d.root_quat_w, a.body_link_pos_w[:, self._ee_body_id] - d.root_pos_w)
        # Keep the original 27 features in order. Gusts remain unobserved disturbances.
        parts = [
            d.root_lin_vel_b,
            d.root_ang_vel_b,
            d.projected_gravity_b,
            rel,
            a.joint_pos,
            a.joint_vel,
            self.wind_force[:, 0],
        ]
        if self.cfg.observation_space == 37:
            parts.append(self._extra)
        obs = torch.cat(parts, dim=-1)
        return {"policy": obs}


    def _recent_rates(self, samples):
        size = len(self._window)
        samples = samples[-size:]
        n = len(samples)
        # Unique indices even for simultaneous resets exceeding the window.
        idx = (torch.arange(n, device=self.device) + self._cursor) % size
        self._window_sum += samples.sum(0) - self._window[idx].sum(0)
        self._window[idx] = samples
        self._cursor = (self._cursor + n) % size
        self._filled = min(size, self._filled + n)
        return self._window_sum / max(self._filled, 1)

    def _contacts(self, group):
        return safety.contact_summary(
            [sensor.data.force_matrix_w_history for sensor in group], self.physics_dt, self.cfg.contact_threshold_n
        )

    def _get_dones(self):
        # DirectRLEnv increments common_step_counter, calls dones then rewards, then resets.
        if self._processed == self.common_step_counter:
            return self._done_masks
        c = self.cfg
        s = self._snapshot = self._geometry()
        flags, peak, impulse = self._contacts(self._arm_sensors)
        hit = flags.any(1)
        floor = self._contacts(self._ground_sensors)[0].any(1)
        local = self._DroneRobot.data.root_pos_w - self._terrain.env_origins
        out = (
            (local[:, 0].abs() > c.flight_x_limit)
            | (local[:, 1].abs() > c.flight_y_limit)
            | (local[:, 2] < c.flight_z_min)
            | (local[:, 2] > c.flight_z_max)
        )
        crash = out | floor
        limit = self.episode_length_buf >= self.max_episode_length
        before = self._hold
        self._hold, code = safety.transition(c, s, self._hold, self._magnet_required_steps, hit, crash, limit)
        s.locked = self._hold >= self._magnet_required_steps
        s.charging = (self._hold > 0) & ~s.locked
        self._best_hold = torch.maximum(self._best_hold, self._hold)
        if c.strict_input or self._show_grid:
            strict = (
                (s.distance < 0.25)
                & (s.speed < 0.75)
                & (s.alignment > 0.90)
                & (s.up[:, 2] > 0.70)
                & (s.height > 0)
                & (s.gap > 0)
                & ~hit
                & ~crash
            )
            self._strict_hold = torch.where(strict, self._strict_hold + 1, 0)
            self._strict_best = torch.maximum(self._strict_best, self._strict_hold)
        if self._show_grid:
            broken = (before > 0) & (self._hold == 0)
            self._breaks += (
                broken[:, None]
                & torch.stack(
                    (
                        s.distance >= c.capture_radius,
                        s.speed >= c.capture_speed,
                        s.alignment <= c.capture_cos,
                        s.up[:, 2] <= c.plate_cos,
                        s.height <= 0,
                        s.gap <= 0,
                        hit,
                        crash,
                    ),
                    1,
                )
            ).sum(0)
        # Monitoring deliberately keeps legacy capture separate from clean capture.
        legacy = (
            (s.distance < c.magnet_condition_distance)
            & (s.speed < c.magnet_max_relative_speed)
            & (s.alignment > c.alignment_threshold)
        )
        self._legacy_hold = torch.where(legacy, self._legacy_hold + 1, 0)
        self._legacy_won |= self._legacy_hold >= self._old_steps
        first = (self._hold >= self._magnet_required_steps) & ~self._ever
        self._first = torch.where(
            first[:, None],
            torch.stack((self.episode_length_buf * self.step_dt, s.distance, s.speed), dim=1),
            self._first,
        )
        self._ever |= s.locked
        if self._visuals is not None:
            self._burst_start = torch.where(
                hit | crash, -10000, torch.where(first, self._step_count, self._burst_start)
            )
            self._burst_center = torch.where(first[:, None], s.ee, self._burst_center)
        if self.mode == "monitor":
            code = torch.where(out, -1, torch.where(limit, 2, 0))
        elif self.mode != "progress":
            # Dense ablations preserve episode length and keep paying for sustained holds.
            code = torch.where(code == 1, torch.where(limit, 2, 0), code)
        self._code = code
        s.hit, s.crash, s.floor = hit, crash, floor
        danger = s.under | (s.gap < c.critical)
        clear = ~s.under & (s.gap >= c.recovery_exit)
        self._recovering, self._stable, self._duration, entered, recovered = safety.recovery(
            self._recovering,
            self._stable,
            self._duration,
            danger & ~hit & ~crash,
            clear,
            hit | crash,
            self._stable_steps,
        )
        e = self._episode
        for key, f in (
            ("arm", hit),
            ("ground", floor),
            ("rotor_proxy", s.rotor_overlap),
            ("near_ee_hit", hit & (s.distance < c.capture_radius)),
            ("rotor_contact", flags[:, self._rotor_channels].any(1)),
        ):
            torch.maximum(e[key], f.float(), out=e[key])
        e["entries"] += entered
        e["recovered"] += recovered
        e["recovery_s"] += recovered * self._duration * self.step_dt
        e["unsafe_s"] += danger * self.step_dt
        e["steps"] += 1
        e["impulse_ns"] += impulse
        e["peak_n"] = torch.maximum(e["peak_n"], peak)
        e["min_m"] = torch.minimum(e["min_m"], s.gap)
        self._extra = safety.features(
            s,
            self._DroneRobot.data.root_quat_w,
            self._strict_hold if c.strict_input else self._hold,
            self._old_steps if c.strict_input else self._magnet_required_steps,
        )
        if self._visuals is not None:
            self._flash = torch.where(hit[:, None], s.surface, self._flash)
            self._flash_until = torch.where(hit, self._step_count + 20, self._flash_until)
        s.recovering = self._recovering
        self._processed = self.common_step_counter
        self._done_masks = ((code < 0) | (code == 1), code == 2)
        return self._done_masks

    def _get_rewards(self):
        s, c, dt = self._snapshot, self.cfg, self.step_dt
        d = self._DroneRobot.data
        spin2 = d.root_ang_vel_b.square().sum(-1)
        if self.mode == "progress":
            terms = safety.shaped_reward(c, s, self._code, self._phi, spin2, dt)
        else:
            close = s.distance < 0.25
            directional = self.mode in ("direction", "hybrid")
            eligible = ((s.height > 0) & (s.gap > 0)) if directional else torch.ones_like(close)
            held = s.locked if directional else self._legacy_hold >= self._old_steps
            terms = {
                "lin_vel": dt * c.lin_vel_reward_scale * d.root_lin_vel_b.square().sum(-1),
                "ang_vel": dt * c.ang_vel_reward_scale * spin2,
                "distance": dt * c.distance_to_goal_reward_scale * (1 - torch.tanh(s.distance / 0.8)),
                "smooth": dt
                * c.smooth_landing_bonus
                * (close & eligible & (s.speed < c.smooth_max_relative_speed)),
                "proximity": dt * c.proximity_bonus * (close & eligible),
                "time": dt * c.time_bonus_scale * (1 - self.episode_length_buf / self.max_episode_length),
                "orientation": dt * c.orientation_reward_scale * s.up[:, 2],
                "alignment": dt * c.alignment_reward * s.alignment * (s.distance < c.approach_zone),
                "magnet": dt * c.magnet_reward * held,
            }
            if self.mode in ("clearance", "direction", "hybrid"):
                costs = safety.costs(c, s, dt)
                terms["clearance"] = costs["clearance"]
                if directional:
                    terms["exclusion"] = costs["exclusion"]
                if self.mode == "hybrid":
                    terms["closing"] = costs["closing"]
            if self.mode != "monitor":
                terms = {k: v.masked_fill(self._code < 0, 0) for k, v in terms.items()}
            terms["event"] = torch.where(
                self._code == -2, c.arm_penalty, torch.where(self._code == -1, c.died_penalty, 0.0)
            )
        self._phi = safety.potential(c, s)
        if not self._terms:
            self._terms = {k: torch.zeros_like(v) for k, v in terms.items()}
        for name, value in terms.items():
            self._terms[name] += value
        reward = torch.stack(tuple(terms.values())).sum(0)
        if self._show_grid and self._step_count % c.grid_interval == 0:
            self._print_capture_grid(reward)
        return reward

    def _log(self, ids):
        e = {k: v[ids] for k, v in self._episode.items()}
        code = self._code[ids]
        win = self._ever[ids] & (code > 0) & (e["arm"] == 0) & (e["ground"] == 0)
        if self._show_grid:
            summary = (
                torch.stack((ids.long(), self._best_hold[ids], self._strict_best[ids], win.long(), code.long()), 1)
                .cpu()
                .tolist()
            )
            for idx, best, old, clean, outcome in summary:
                print(
                    f"[DroneCapture episode] step={self._step_count} env={idx} best={best}/{self._magnet_required_steps} v1.1_best={old}/{self._old_steps} clean={clean} code={outcome}",
                    flush=True,
                )
        arm = e["arm"].bool()
        other = ~arm & ((code < 0) | e["ground"].bool())
        timeout = ~arm & ~other & ~win
        recent = self._recent_rates(torch.stack((win, arm, other, e["entries"], e["recovered"]), 1).float())
        self._totals += torch.stack(
            [x.long().sum() for x in (win, arm, other, timeout, e["entries"], e["recovered"], self._ever[ids])]
        )
        w, a, b, t, attempts, good, ever = self._totals.unbind()
        count = (w + a + b + t).clamp_min(1)
        self._capture_stats[:3] += (self._first[ids] * win[:, None]).sum(0)
        self._capture_stats[3] += e["recovery_s"].sum()
        self._capture_stats[4] += (e["recovered"] > 0).sum()
        self._capture_stats[5] += (win & (e["recovered"] > 0)).sum()
        self._capture_stats[6] += self._legacy_won[ids].sum()
        elapsed = max(time.perf_counter() - self._started, 0.001)
        log = {
            "Performance/env_steps_per_second": self.num_envs * self._step_count / elapsed,
            "Task/time_to_capture_s": self._capture_stats[0] / w.clamp_min(1),
            "Task/capture_distance_m": self._capture_stats[1] / w.clamp_min(1),
            "Task/capture_relative_speed": self._capture_stats[2] / w.clamp_min(1),
            "Task/legacy_hold_rate": self._capture_stats[6] / count,
            "Task/completed": count.float(),
            "Rolling/capture_rate": recent[0],
            "Rolling/arm_collision_rate": recent[1],
            "Rolling/other_failure_rate": recent[2],
            "Rolling/recovery_success_rate": self._window_sum[4] / self._window_sum[3].clamp_min(1),
            "Rolling/episodes": float(self._filled),
            "Task/capture_rate": w / count,
            "Task/best_hold_s": self._best_hold[ids].float().mean() * self.step_dt,
            "Task/timeout_no_capture": t / count,
            "Task/ever_held": ever / count,
            "Task/other_failure_rate": b / count,
            "Safety/arm_collision_rate": a / count,
            "Recovery/success_rate": good / attempts.clamp_min(1),
            "Recovery/entries_per_episode": attempts / count,
            "Recovery/duration_s": self._capture_stats[3] / good.clamp_min(1),
            "Recovery/capture_after_recovery": self._capture_stats[5] / self._capture_stats[4].clamp_min(1),
            "Task/episode_s": e["steps"].mean() * self.step_dt,
            "Task/final_distance_m": self._snapshot.distance[ids].mean(),
        }
        if str(self.device).startswith("cuda"):
            log["Performance/torch_peak_MiB"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        for key in (
            "rotor_contact",
            "rotor_proxy",
            "ground",
            "unsafe_s",
            "peak_n",
            "impulse_ns",
            "min_m",
            "near_ee_hit",
        ):
            log["Safety/" + key] = e[key].mean()
        for key, value in self._terms.items():
            log["Episode_Reward/" + key] = value[ids].mean()
            value[ids] = 0
        # skrl 1.4.3 only accepts scalar tensors. Copy one packed sample rather
        # than triggering separate CUDA synchronisations for each logged term.
        device_keys = [k for k, v in log.items() if isinstance(v, torch.Tensor)]
        values = torch.stack([log[k] for k in device_keys]).detach().cpu()
        for k, v in log.items():
            if k not in device_keys:
                log[k] = torch.tensor(v)
        log.update(zip(device_keys, values.unbind()))
        self.extras["log"] = log

    def _reset_idx(self, env_ids):
        ids = self._DroneRobot._ALL_INDICES if env_ids is None else env_ids
        if getattr(self, "_in_step", False):
            self._log(ids)
        else:
            self.extras["log"] = {}
            for value in self._terms.values():
                value[ids] = 0
        super()._reset_idx(ids)
        self._pending = ids
        for value in (
            self._first,
            self._legacy_won,
            self._hold,
            self._legacy_hold,
            self._strict_hold,
            self._strict_best,
            self._best_hold,
            self._stable,
            self._duration,
            self._ever,
            self._recovering,
            self._actions,
            self.wind_force,
            self.active_wind_force,
            self.wind_timer,
            self.wind_gust_timer,
            self.wind_gust_cooldown,
            *self._episode.values(),
        ):
            value[ids] = 0
        self._episode["min_m"][ids] = float("inf")
        origins = self._terrain.env_origins[ids]
        arm, drone = self._finalUr10, self._DroneRobot
        ar = arm.data.default_root_state[ids].clone()
        ar[:, :3] += origins
        ar[:, :2] += torch.empty_like(ar[:, :2]).uniform_(-0.2, 0.2)
        arm.write_root_pose_to_sim(ar[:, :7], ids)
        arm.write_root_velocity_to_sim(ar[:, 7:], ids)
        q = arm.data.default_joint_pos[ids]
        arm.write_joint_state_to_sim(q, arm.data.default_joint_vel[ids], None, ids)
        arm.set_joint_position_target(q, env_ids=ids)
        dr = drone.data.default_root_state[ids].clone()
        dr[:, :3] += origins
        # Pick first clear candidate. Last option is a well-separated corner.
        poses = arm.data.body_link_pose_w[ids][:, self._link_ids]
        a, b = poses[:, :-1, :3], poses[:, 1:, :3]
        offsets = torch.rand((len(ids), 5, 3), device=self.device)
        offsets[..., :2] = 3 * offsets[..., :2] - 1.5
        offsets[..., 2] *= 0.5
        offsets[:, -1, :2] = 1.5
        # Emergency fallback above the UR10 reach, within the operational envelope.
        offsets[:, -1, 2] = 3.0
        candidates = dr[:, None, :3] + offsets
        g = safety.closest(candidates, a, b, self._radii, self._spawn_sizes)[0].amin(-1)
        valid = g > self.cfg.spawn_margin
        chosen = torch.where(valid.any(1), valid.int().argmax(1), g.argmax(1))
        dr[:, :3] = candidates.gather(1, chosen[:, None, None].expand(-1, 1, 3)).squeeze(1)
        drone.write_root_pose_to_sim(dr[:, :7], ids)
        drone.write_root_velocity_to_sim(dr[:, 7:], ids)
        drone.write_joint_state_to_sim(
            drone.data.default_joint_pos[ids], drone.data.default_joint_vel[ids], None, ids
        )

    def reset(self, seed=None, options=None):
        self._in_step = False
        # Prime once after the mass/inertia update, outside the RL episode.
        # Individual environment resets must never advance the shared simulation.
        if not self._primed:
            drone, arm = self._DroneRobot, self._finalUr10
            ids = drone._ALL_INDICES
            # Stage above the arm. No policy, wind, reward, episode ticks or RNG draws.
            pose = drone.data.default_root_state.clone()
            pose[:, :3] = self._terrain.env_origins
            pose[:, 2] += 3.0
            pose[:, 7:] = 0.0
            drone.write_root_pose_to_sim(pose[:, :7], ids)
            drone.write_root_velocity_to_sim(pose[:, 7:], ids)
            drone.set_external_force_and_torque(
                forces=torch.zeros_like(self._thrust), torques=torch.zeros_like(self._moment),
                body_ids=self._body_id,
            )
            arm.set_joint_position_target(arm.data.default_joint_pos, env_ids=ids)
            self.sim.forward()
            for _ in range(2):
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(dt=self.physics_dt)
            self._primed = True
            print("[DroneCapture] Warm-up complete (2 physics ticks)", flush=True)
        return super().reset(seed=seed, options=options)

    def _set_debug_vis_impl(self, debug_vis):
        if debug_vis and self._visuals is None:
            from .arm_drone_visuals import SafetyView

            self._visuals = SafetyView(self.cfg, self.device)
        if self._visuals is not None:
            self._visuals.visible(debug_vis)

    def _debug_vis_callback(self, event):
        if self._visuals is not None and self._snapshot is not None:
            self._visuals.draw(self)

    def _print_capture_grid(self, reward):
        c, s = self.cfg, self._snapshot
        n = min(c.grid_limit, self.num_envs)
        cols = max(1, min(n, c.grid_columns, (shutil.get_terminal_size((120, 32)).columns - 2) // 27))
        rows = (
            torch.stack(
                [
                    x[:n].float()
                    for x in (
                        s.distance,
                        s.speed,
                        s.gap,
                        s.closing,
                        s.nearest,
                        s.height,
                        s.alignment,
                        self._hold,
                        self._ever,
                        self._recovering,
                        s.hit,
                        s.crash,
                        s.predicted,
                        reward,
                    )
                ],
                1,
            )
            .cpu()
            .tolist()
        )
        win, arm, crash, timeout, entered, recovered, ever = self._totals.tolist()
        total = win + arm + crash + timeout
        rate = win / max(total, 1)
        lines = [
            f"[DroneCapture {self.mode} step {self._step_count}] {n}/{self.num_envs}  completed {total}  clean {win} ({rate:.1%})",
            f"ARM {arm}  OUT {crash}  TIME {timeout}  recovered {recovered}/{entered}  ever held {ever}",
        ]
        lines.append(
            "Hold breaks (overlap possible) "
            + " ".join(
                f"{key}={value}"
                for key, value in zip(
                    ("distance", "speed", "alignment", "plate", "side", "gap", "arm", "crash"),
                    self._breaks.tolist(),
                )
            )
        )
        rule = "+" + ("-" * 26 + "+") * cols
        lines.append(rule)
        cells = []
        for i, (dist, speed, gap, close, link, h, dot, streak, won, recovering, hit, fail, pred, rew) in enumerate(
            rows
        ):
            state = (
                "ARM"
                if hit
                else "OUT"
                if fail
                else "HELD"
                if streak >= self._magnet_required_steps
                else "RECOVER"
                if recovering
                else "WARN"
                if pred < c.warning
                else "HOLD"
                if streak
                else "FLY"
            )
            cells.append(
                (
                    f" {i:02} {state:<7}{'*' if won else ' '} {min(int(streak), self._magnet_required_steps):3}/{self._magnet_required_steps}",
                    f" d{dist:5.2f}m  rel{speed:5.2f}m/s",
                    f" gap{gap:+5.2f}m  in{close:5.2f}m/s",
                    f" {self._names[int(link)][:15]:15} {'TOP' if h > 0 else 'BELOW'}",
                    f" dot{dot:+5.2f} R{rew:+8.2f}",
                )
            )
        for start in range(0, n, cols):
            group = cells[start : start + cols]
            group += [("",) * 5] * (cols - len(group))
            lines.extend("|" + "|".join(f"{p:<26.26}" for p in row) + "|" for row in zip(*group))
            lines.append(rule)
        print("\n" + "\n".join(lines), flush=True)
