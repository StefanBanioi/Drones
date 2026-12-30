"""Non-colliding marker prototypes, restricted to a small playback subset."""

import math

import torch
from isaaclab import sim
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

PALETTE = (
    (0.09, 0.88, 0.30),
    (1.0, 0.83, 0.05),
    (1.0, 0.30, 0.02),
    (1.0, 0.035, 0.035),
    (0.02, 0.85, 1.0),
    (0.66, 0.72, 0.83),
    (0.7, 0.22, 1.0),
    (1.0, 0.015, 0.46),
    (1.0, 0.63, 0.045),
)


def orientation(vec, axis):
    # Unit quaternion taking the named unit axis to vec, including the antipodal case.
    v = torch.nn.functional.normalize(vec, dim=-1)
    u = torch.zeros_like(v)
    u[..., axis] = 1
    q = torch.cat((1 + v[..., axis : axis + 1], torch.linalg.cross(u, v)), -1)
    fallback = torch.zeros_like(q)
    fallback[..., 1 + (axis + 1) % 3] = 1
    return torch.where(q[..., :1] < 1e-6, fallback, torch.nn.functional.normalize(q, dim=-1))


def ring(up, samples):
    x = torch.zeros_like(up)
    x[:, 0] = 1
    y = torch.zeros_like(up)
    y[:, 1] = 1
    a = torch.nn.functional.normalize(torch.linalg.cross(up, torch.where(up[:, :1].abs() < 0.9, x, y)), dim=-1)
    b = torch.linalg.cross(up, a)
    return a[:, None] * samples[0] + b[:, None] * samples[1]


class SafetyView:
    def __init__(self, cfg, device):
        self.c = cfg
        angle = torch.arange(16, device=device) * (2 * math.pi / 16)
        self.samples = torch.stack((angle.cos(), angle.sin()))[:, None, :, None]
        # Fixed directions keep the simulator and policy RNG streams untouched.
        j = torch.arange(24, device=device)
        az = 2.39996323 * j
        z = (j + 0.5) / 12 - 1
        radius = (1 - z.square()).sqrt()
        self.sparks = 1.15 * torch.stack((az.cos() * radius, az.sin() * radius, z + 1.1), 1)
        self.colors = torch.tensor([8, 7, 4], device=device)[j % 3]
        self.markers = {}
        for kind in ("line", "dot", "arrow"):
            prototypes = {}
            for i, color in enumerate(PALETTE):
                mat = sim.PreviewSurfaceCfg(diffuse_color=color)
                if kind == "line":
                    obj = sim.CylinderCfg(radius=1.0, height=1.0, axis="Z", visual_material=mat)
                elif kind == "dot":
                    obj = sim.SphereCfg(radius=1.0, visual_material=mat)
                else:
                    obj = sim.UsdFileCfg(
                        usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd", visual_material=mat
                    )
                prototypes[f"color_{i}"] = obj
            self.markers[kind] = VisualizationMarkers(
                VisualizationMarkersCfg(prim_path=f"/Visuals/DroneCapture/{kind}", markers=prototypes)
            )

    def visible(self, enabled):
        for marker in self.markers.values():
            marker.set_visibility(enabled)

    def draw(self, env):
        c, s = self.c, env._snapshot
        n = min(env.num_envs, c.vis_limit)
        packet = {key: [] for key in self.markers}

        def emit(key, pos, quat, scale, color):
            pos = pos.reshape(-1, 3)
            colors = (
                torch.full((len(pos),), color, device=pos.device, dtype=torch.long)
                if isinstance(color, int)
                else color.reshape(-1).long()
            )
            packet[key].append((pos, quat.reshape(-1, 4), scale.reshape(-1, 3).clamp_min(1e-5), colors))

        def line(a, b, color, radius=0.003):
            v = b - a
            scales = torch.full_like(v, radius)
            scales[..., 2] = torch.linalg.vector_norm(v, dim=-1)
            scales = torch.where(scales[..., 2:] > 1e-6, scales, 0.00001)
            emit("line", (a + b) * 0.5, orientation(v, 2), scales, color)

        def dot(p, color, size):
            q = p.new_zeros((*p.shape[:-1], 4))
            q[..., 0] = 1
            emit("dot", p, q, torch.ones_like(p) * size, color)

        def arrow(p, vector, color, length):
            scale = torch.full_like(p, 0.035)
            scale[:, 0] = length
            emit("arrow", p, orientation(vector, 0), scale, color)

        def outline(p, color):
            line(p, p.roll(-1, dims=1), color, 0.002)

        ee, up, root = s.ee[:n], s.up[:n], s.centers[:n, 0]
        if c.show_geometry or c.show_clearance:
            a, b = s.a[:n].flatten(0, 1), s.b[:n].flatten(0, 1)
            axis = b - a
            axis = torch.where(axis.norm(dim=1, keepdim=True) < 1e-6, env._x[:1].expand_as(axis), axis)
            axis = torch.nn.functional.normalize(axis, dim=1)
            circle = ring(axis, self.samples)
            for margin, color, enable in ((0, 5, c.show_geometry), (c.warning, 1, c.show_clearance)):
                if not enable:
                    continue
                r = (env._radii.repeat(n) + margin)[:, None, None]
                offset = circle * r
                outline(a[:, None] + offset, color)
                outline(b[:, None] + offset, color)
                line(a[:, None] + offset[:, ::4], b[:, None] + offset[:, ::4], color, 0.002)
                # Four meridian arcs show the rounded ends, including sphere-like joints.
                half = self.samples[:, :, :9, :]
                for center, sign in ((a, -1), (b, 1)):
                    for idx in (0, 4):
                        arc = center[:, None] + r * (
                            half[0] * circle[:, idx : idx + 1] + sign * half[1] * axis[:, None]
                        )
                        line(arc[:, :-1], arc[:, 1:], color, 0.002)
        if c.show_rotors:
            centers = s.centers[:n, 1:].flatten(0, 1)
            axis = env._DroneRobot.data.body_link_quat_w[:n, env._body_id[0]]
            from .arm_drone_safety import rotate

            z = torch.zeros_like(root)
            z[:, 2] = 1
            outline(
                centers[:, None]
                + ring(rotate(axis, z).repeat_interleave(4, 0), self.samples)
                * env._sizes[1:].repeat(n)[:, None, None],
                5,
            )
        circle = ring(up, self.samples)
        if c.show_frustum:
            rim = ee[:, None] + circle * c.cone_radius
            far = (ee - up * c.cone_height)[:, None] + circle * (c.cone_radius + c.cone_height * c.cone_slope)
            outline(rim, 2)
            outline(far, 2)
            line(rim[:, ::4], far[:, ::4], 2)
        if c.show_closest:
            a, b = s.surface[:n], s.drone_surface[:n]
            line(a, b, 5)
            dot(a, 5, 0.012)
            dot(b, 5, 0.012)
        if c.show_status:
            status = torch.where(
                s.hit[:n], 3, torch.where(s.recovering[:n], 2, torch.where(s.predicted[:n] < c.warning, 1, 0))
            )
            if c.show_magnet:
                status = torch.where(s.locked[:n], 7, torch.where(s.charging[:n], 8, status))
            dot(root + 0.18 * env._x[:n].roll(2, dims=1), status, 0.025)
            dot(env._flash[:n], 3, ((env._flash_until[:n] > env._step_count).float() * 0.048)[:, None])
        if c.show_magnet:
            # Thin gold ring during qualification, larger pink ring while locked.
            locked = s.locked[:n]
            radius = torch.where(locked, 0.265, 0.21) * (locked | s.charging[:n])
            halo = root[:, None] + circle * radius[:, None, None]
            tone = torch.where(locked, 7, 8)[:, None].expand(-1, circle.shape[1])
            line(halo, halo.roll(-1, 1), tone, 0.006)
        if c.show_fireworks:
            age = (env._step_count - env._burst_start[:n]) * env.step_dt
            active = (age >= 0) & (age < 0.75) & ~s.hit[:n] & ~s.crash[:n]
            t = age.clamp(0, 0.75)[:, None, None]
            vertical = env._x[:n, None].roll(2, dims=2)
            center = env._burst_center[:n, None] + 0.50 * vertical

            def particles(u):
                return center + u * self.sparks - 2.1 * u.square() * vertical

            head = particles(t)
            color = self.colors.expand(n, -1)
            fade = active[:, None, None].float() * (1 - t / 0.75)
            dot(head, color, 0.025 * fade)
            tail = particles((t - 0.065).clamp_min(0))
            line(head, torch.where(active[:, None, None], tail, head), color, 0.004)
        if c.show_approach:
            dot(ee, 4, 0.016)
            arrow(ee, up, 4, 0.30)
            outline((ee + 0.25 * up)[:, None] + circle * 0.10, 4)
        if c.show_recovery:
            active = (s.recovering[:n] | (s.predicted[:n] < c.warning)) & ~s.hit[:n]
            arrow(root, s.normal[:n], 4, 0.28 * active.float())
        if c.show_wind and c.enable_wind:
            w = (env.wind_force[:n] + env.active_wind_force[:n])[:, 0]
            arrow(root, w, 6, w.norm(dim=-1).clamp_max(0.5))
        for key, items in packet.items():
            marker = self.markers[key]
            if items:
                pos, quat, scale, indices = [torch.cat(xs) for xs in zip(*items)]
                marker.visualize(translations=pos, orientations=quat, scales=scale, marker_indices=indices)
            else:
                marker.set_visibility(False)
