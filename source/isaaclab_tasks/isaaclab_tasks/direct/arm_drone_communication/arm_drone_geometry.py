"""Discover collision-bearing bodies without extracting USD mesh data."""

from pxr import Usd, UsdPhysics

CHAIN = (
    "base_link",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "ee_link",
)


def arm_chain(arm, radii):
    found = {p.rsplit("/", 1)[-1] for p in arm}
    if found != set(CHAIN[:-1]) or len(arm) != 7:
        raise RuntimeError(f"Unexpected UR10 collider layout: {sorted(found)}. Check the asset inventory.")
    if len(radii) != 7 or any(not 0 < r < 0.3 for r in radii):
        raise ValueError("Expected seven positive UR10 proxy radii in metres")
    return list(CHAIN)


def walk(root):
    if not root:
        raise RuntimeError("Missing USD robot or terrain prim")
    return Usd.PrimRange(root, Usd.TraverseInstanceProxies())


def collision(prim):
    return (
        prim.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
    )


def inventory(stage, root):
    """Include collision meshes inside instanceable USD references."""
    rigids = {}
    for p in walk(stage.GetPrimAtPath(root)):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            rigids[str(p.GetPath())] = []
        if collision(p):
            owner = p
            while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                owner = owner.GetParent()
            if owner:
                rigids.setdefault(str(owner.GetPath()), []).append(p)
    for name, meshes in rigids.items():
        print(f"[DroneCapture asset] {name} has {len(meshes)} active collider prim(s)")
    return {path: shapes for path, shapes in rigids.items() if shapes}
