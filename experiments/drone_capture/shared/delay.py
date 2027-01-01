"""The ring advances once per policy decision. Each row has its own age."""
DELAYS = (0, 1, 2, 3, 6)


class History:
    def __init__(self, storage, neutral, ages, rows):
        self.data, self.neutral = storage, neutral
        self.ages, self.rows = ages, rows
        self.cursor = 0
        self.data[:] = neutral

    def reset(self, ids, ages):
        self.data[:, ids, :] = self.neutral
        self.ages[ids] = ages

    def step(self, commands):
        self.data[self.cursor] = commands
        slot = (self.cursor - self.ages) % len(self.data)
        self.cursor = (self.cursor + 1) % len(self.data)
        return self.data[slot, self.rows]


def attach(env, policy, seed):
    import torch

    e = env.unwrapped
    if hasattr(e, "_experiment_history"):
        raise RuntimeError("Training delay already attached")
    if e._actions.shape[-1] != 10 or e.cfg.observation_space != 37:
        raise RuntimeError("Expected 37 observations and ten actions")
    if abs(e.step_dt - 1/60) > 1e-6:
        raise RuntimeError("Expected 60 Hz")
    if policy == "A":
        print("[Policy A] ACTIVE immediate", flush=True)
        return env
    assert policy in ("B", "C")
    pre, reset = e._pre_physics_step, e._reset_idx
    n, device = e._actions.shape[0], e._actions.device
    rows = torch.arange(n, device=device)
    neutral = e._actions.new_zeros(10)
    neutral[0] = 2 / e.cfg.thrust_to_weight - 1
    choices = torch.tensor(DELAYS, device=device)
    rng = torch.Generator(device=device).manual_seed(seed + 1000003)

    def draw(count):
        if policy == "B":
            return torch.full((count,), 2, dtype=torch.long, device=device)
        return choices[torch.randint(len(DELAYS), (count,), generator=rng, device=device)]

    history = History(e._actions.new_empty((7, n, 10)), neutral, draw(n), rows)
    e._experiment_history = history
    seen = False

    def before(actions):
        nonlocal seen
        if not seen:
            counts = [(history.ages == d).sum().item() for d in DELAYS]
            print(f"[Policy {policy}] ACTIVE steps={DELAYS} first batch counts={counts}", flush=True)
            seen = True
        return pre(history.step(actions.detach()))

    def on_reset(env_ids=None):
        output = reset(env_ids)
        ids = rows if env_ids is None else env_ids
        history.reset(ids, draw(len(ids)))
        return output

    e._pre_physics_step, e._reset_idx = before, on_reset
    return env
