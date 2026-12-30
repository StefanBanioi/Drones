"""Batched safety geometry and transition rules. No simulator imports or device transfers."""

from types import SimpleNamespace

import torch


def rotate(q, v):
    # Isaac Lab 2.x uses scalar-first quaternions.
    u = q[..., 1:]
    u, v = torch.broadcast_tensors(u, v)
    t = 2 * torch.linalg.cross(u, v)
    return v + q[..., :1] * t + torch.linalg.cross(u, t)


def inverse_rotate(q, v):
    return rotate(torch.cat((q[..., :1], -q[..., 1:]), -1), v)


def smooth(x):
    x = x.clamp(0, 1)
    return x.square() * (3 - 2 * x)


def closest(centers, a, b, radii, sizes):
    """[N,D,3] spheres against [N,L,3] capsules. All coordinates in world m."""
    axis = b - a
    delta = centers[:, :, None] - a[:, None]
    t = ((delta * axis[:, None]).sum(-1) / axis.square().sum(-1)[:, None].clamp_min(1e-10)).clamp(0, 1)
    points = a[:, None] + t[..., None] * axis[:, None]
    diff = centers[:, :, None] - points
    length = torch.linalg.vector_norm(diff, dim=-1)
    normal = diff / length[..., None].clamp_min(1e-7)
    return length - sizes[:, None] - radii, normal, points


def pick(x, idx):
    flat = x.flatten(1, 2)
    if flat.ndim == 3:
        return flat.gather(1, idx[:, None, None].expand(-1, 1, 3)).squeeze(1)
    return flat.gather(1, idx[:, None]).squeeze(1)


def assess(cfg, drone, links, tips, radii, sizes, target, x_axis):
    """Link states [position, quaternion, origin velocity, angular velocity]."""
    # A and B are live world positions of consecutive UR10 frames. In
    # particular, ee_link supplies the last endpoint, never a contact filter.
    a = links[..., :3]
    b = tips
    centers = drone[..., :3]
    gap, normal, points = closest(centers, a, b, radii, sizes)
    # Both point velocity and origin refer to the same link frame.
    v = links[:, None, :, 7:10] + torch.linalg.cross(links[:, None, :, 10:13], points - links[:, None, :, :3])
    closing = ((v - drone[:, :, None, 7:10]) * normal).sum(-1).clamp_min(0)
    pred = (gap - cfg.prediction_s * closing).amin((1, 2))
    clearance, idx = gap.flatten(1).min(1)
    link = idx % a.shape[1]
    component = idx // a.shape[1]
    n = pick(normal, idx)
    surface = pick(points, idx) + n * radii[link, None]
    ee = target[:, :3]
    up = rotate(target[:, 3:7], x_axis)
    r = centers[:, 0] - ee
    h = (r * up).sum(-1)
    rho = torch.linalg.vector_norm(r - h[:, None] * up, dim=-1)
    radius = cfg.cone_radius + (-h).clamp(0, cfg.cone_height) * cfg.cone_slope
    margin = torch.minimum(torch.minimum(-h, h + cfg.cone_height), radius - rho)
    under = margin > 0
    cone = smooth(margin / cfg.cone_blend)
    width = cfg.warning - cfg.critical
    cost = smooth((cfg.warning - clearance) / width)
    forecast = smooth((cfg.warning - pred) / width)
    z = torch.stack((x_axis[:, 1], x_axis[:, 2], x_axis[:, 0]), -1)
    return SimpleNamespace(
        a=a,
        b=b,
        centers=centers,
        surface=surface,
        nearest=link,
        component=component,
        drone_surface=surface + clearance[:, None] * n,
        normal=n,
        gap=clearance,
        closing=pick(closing, idx),
        predicted=pred,
        rotor_overlap=gap[:, 1:].amin((1, 2)) <= 0,
        under=under,
        height=h,
        up=up,
        ee=ee,
        distance=torch.linalg.vector_norm(r, dim=-1),
        speed=torch.linalg.vector_norm(drone[:, 0, 7:10] - target[:, 7:10], dim=-1),
        alignment=(rotate(drone[:, 0, 3:7], z) * up).sum(-1),
        near=cost,
        predictive=(forecast - cost).clamp_min(0),
        cone=cone,
    )


def features(s, quat, hold, required):
    return torch.cat(
        (
            inverse_rotate(quat, s.normal),
            s.gap[:, None],
            s.closing[:, None],
            s.predicted[:, None],
            inverse_rotate(quat, s.up),
            (hold / required).clamp_max(1)[:, None],
        ),
        -1,
    )


def contact_summary(histories, dt, threshold):
    """Each sensor has N,T,1,M,3 filtered normal forces. Preserve substep peaks."""
    force = torch.stack([torch.linalg.vector_norm(h, dim=-1).sum((2, 3)) for h in histories], -1)
    total = force.sum(2)
    return force.amax(1) > threshold, total.amax(1), total.sum(1) * dt


def recovery(active, stable, duration, danger, clear, failed, settle_steps):
    entered = ~active & danger
    active = active | entered
    duration = torch.where(active, duration + 1, 0)
    stable = torch.where(active & clear, stable + 1, 0)
    recovered = (stable >= settle_steps) & ~failed
    return active & ~recovered, stable, duration, entered, recovered


def transition(cfg, s, count, required, hit, crash, limit):
    # A virtual plate has no allowed physical contact. A proxy overlap is only
    # a warning, but cannot qualify as a clean capture.
    valid = (
        (s.distance < cfg.capture_radius)
        & (s.speed < cfg.capture_speed)
        & (s.alignment > cfg.capture_cos)
        & (s.up[:, 2] > cfg.plate_cos)
        & (s.height > 0)
        & (s.gap > 0)
        & ~hit
        & ~crash
    )
    count = torch.where(valid, count + 1, 0)
    win = count >= required
    code = torch.where(hit, -2, torch.where(crash, -1, torch.where(win, 1, torch.where(limit, 2, 0))))
    return count, code


def potential(cfg, s):
    return cfg.goal_gain * (1 - torch.tanh(s.distance / 0.8)) + cfg.escape_gain * (1 - s.near)


def costs(cfg, s, dt):
    return {
        "clearance": -cfg.near_cost * s.near * dt,
        "closing": -cfg.closing_cost * s.predictive * dt,
        "exclusion": -cfg.cone_cost * s.cone * dt,
    }


def shaped_reward(cfg, s, code, old_phi, spin2, dt):
    # Finite-horizon episodes. Archived PPO uses time_limit_bootstrap=False.
    phi = torch.where(code == 0, potential(cfg, s), 0.0)
    event = torch.where(
        code == -2,
        cfg.arm_penalty,
        torch.where(code == -1, cfg.died_penalty, torch.where(code == 1, cfg.win_bonus, 0.0)),
    )
    terms = costs(cfg, s, dt)
    terms.update(
        event=event,
        progress=cfg.gamma * phi - old_phi,
        spin=-dt * cfg.spin_cost * (spin2 / cfg.spin_ref**2).clamp_max(1),
        time=torch.full_like(phi, -cfg.time_cost * dt),
    )
    return terms
