"""PhysX coffee bench in the pelvis frame. All distances are in meters.

Build a private USD layer referencing the team's lw_cafe visuals. The source
scans use different pivots and dimensions. Physical contact surfaces follow
the 70 mm station geometry in scene/cena_cafe_medidas.xml and sim_fixture.py.
Only the simulator process imports USD.
"""

from math import cos, pi, sin
from pathlib import Path

from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from kettle_switch import (
    BASE_HEIGHT_M,
    BUTTON_CENTER_M,
    BUTTON_HALF_HEIGHT_M,
    BUTTON_OFFSET_M,
    BUTTON_RADIUS_M,
    KETTLE_YAW_DEG,
)

_ASSETS = {
    "mug": "copo",
    "stand": "coador",
    "base": "base_eletrica",
    "kettle": "chaleira",
    "jar": "pote",
    "lid": "tampa",
}
_DARK = (0.045, 0.05, 0.055)
_MATERIAL = "/World/BenchMaterial"


def _physx(prim, api, **values):
    """Author PhysX schema properties, also readable in standalone OpenUSD."""
    prim.AddAppliedSchema(f"Physx{api}API")
    for key, value in values.items():
        attr = prim.CreateAttribute(f"physx{api}:{key}", Sdf.ValueTypeNames.Float, custom=False)
        attr.Set(value)


def _body(stage, assets, name, position, yaw=0, *, free=False):
    root = UsdGeom.Xform.Define(stage, f"/World/{name}")
    prim = root.GetPrim()
    if name in _ASSETS:
        path = assets / (_ASSETS[name] + ".usda")
        if not path.is_file():
            raise FileNotFoundError(f"Missing lw_cafe asset: {path}")
        prim.GetReferences().AddReference(str(path))
        # Replace the original convex hulls without modifying the source USD.
        group = "Collision" if name == "mug" else "Colisao"
        collision = prim.GetChild(group)
        if not collision:
            raise ValueError(f"Expected {group} in {path}")
        collision.SetActive(False)
    root.AddTranslateOp().Set(Gf.Vec3d(*position))
    if yaw:
        root.AddRotateZOp().Set(yaw)
    body = UsdPhysics.RigidBodyAPI.Apply(prim)
    body.CreateKinematicEnabledAttr(not free)
    if free:
        # Sleeping props stop producing contact reports on a loaded support.
        _physx(prim, "RigidBody", sleepThreshold=0.0, maxDepenetrationVelocity=1.0)
        _physx(prim, "ContactReport", threshold=0.0)
    return prim


def _inertia(prim, mass, center, moments, axes):
    # Use the same mass tensors as the 70 mm benchmark instead of deriving
    # density from the overlapping wall segments and the scanned meshes.
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    api.CreatePrincipalAxesAttr(Gf.Quatf(*axes).GetNormalized())


def _shape(
    body, name, center, *, box=None, cylinder=None, capsule=None, yaw=0, color=None, collide=True
):
    """Create a local collision primitive or a visible shape, optionally both."""
    stage = body.GetStage()
    path = body.GetPath().AppendChild(name)
    if box is not None:
        geom = UsdGeom.Cube.Define(stage, path)
        geom.CreateSizeAttr(1)
    elif cylinder is not None:
        geom = UsdGeom.Cylinder.Define(stage, path)
        geom.CreateRadiusAttr(cylinder[0])
        geom.CreateHeightAttr(cylinder[1])
    else:
        geom = UsdGeom.Capsule.Define(stage, path)
        radius, height, quat = capsule
        geom.CreateRadiusAttr(radius)
        geom.CreateHeightAttr(height)
    geom.AddTranslateOp().Set(Gf.Vec3d(*center))
    if capsule is not None:
        geom.AddOrientOp().Set(Gf.Quatf(*quat).GetNormalized())
    if yaw:
        geom.AddRotateZOp().Set(yaw)
    if box is not None:
        geom.AddScaleOp().Set(Gf.Vec3f(*box))
    if color is None:
        geom.MakeInvisible()
    else:
        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        prim = geom.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        _physx(prim, "Collision", contactOffset=0.0005, restOffset=0.0)
        material = UsdShade.Material.Get(stage, _MATERIAL)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics"
        )


def _table(table):
    _shape(table, "collision", (0, 0, -0.375), box=(0.5, 1, 0.75))
    _shape(
        table, "top", (0, 0, -0.020), box=(0.5, 1, 0.04), color=(0.18, 0.32, 0.47), collide=False
    )
    for i, x in enumerate((-0.21, 0.21)):
        for j, y in enumerate((-0.45, 0.45)):
            _shape(
                table,
                f"leg_{i}_{j}",
                (x, y, -0.395),
                box=(0.05, 0.05, 0.71),
                color=_DARK,
                collide=False,
            )


def _rim(parent, inner, outer, bottom, top, color):
    rim = UsdGeom.Mesh.Define(parent.GetStage(), parent.GetPath().AppendChild("rim"))
    profile = ((inner, bottom), (outer, bottom), (outer, top), (inner, top))
    points, indices = [], []
    segments = 64
    for i in range(segments):
        a = 2 * pi * i / segments
        for j, (radius, z) in enumerate(profile):
            points.append(Gf.Vec3f(radius * cos(a), radius * sin(a), z))
            here, nxt = 4 * i, 4 * ((i + 1) % segments)
            k = (j + 1) % 4
            indices.extend((here + j, nxt + j, nxt + k, here + k))
    rim.CreatePointsAttr(points)
    rim.CreateFaceVertexCountsAttr([4] * len(points))
    rim.CreateFaceVertexIndicesAttr(indices)
    rim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    rim.CreateDoubleSidedAttr(True)
    rim.CreateDisplayColorAttr([Gf.Vec3f(*color)])


def _mug(mug):
    # The handle of the scan points along -X. Its rim center is offset by
    # 12 mm from the USD origin and the original rim is 92 mm above the floor.
    mesh = UsdGeom.Mesh(mug.GetChild("Mesh"))
    radial = 35 / 39.7
    mesh.AddTranslateOp().Set(Gf.Vec3d(0.012 * radial, 0.0005 * radial, 0))
    mesh.AddRotateZOp().Set(180)
    mesh.AddScaleOp().Set(Gf.Vec3f(radial, radial, 83 / 92))
    # A dark enamel lip gives contrast against white ceramic under RTX lighting.
    # Its outer edge and height coincide with the physical wall.
    _rim(mug, 0.0324, 0.035, 0.0818, 0.083, (0.012, 0.028, 0.062))
    # The white ceramic shader has an unused texture node for a missing PNG.
    mug.GetChild("Material").GetChild("diffuseTex").SetActive(False)
    _inertia(
        mug,
        0.22029583,
        (0.001905, -0.000003, 0.040117),
        (0.00027268, 0.00025801, 0.00025178),
        (0.568283, 0.420733, 0.420722, 0.568358),
    )
    # Retain a hollow cup including the opening between the handle and wall.
    radius = 0.0336875
    _shape(mug, "foot", (0, 0, 0.00276667), cylinder=(radius, 0.00553334))
    for i in range(24):
        a = 2 * pi * i / 24
        _shape(
            mug,
            f"wall_{i}",
            (radius * cos(a), radius * sin(a), 0.0415),
            box=(0.002625, 0.00945, 0.083),
            yaw=i * 15,
        )
    for name, z in (("bottom", 0.020), ("top", 0.076)):
        _shape(
            mug,
            f"handle_{name}",
            (0.0459375, 0, z * 83 / 90),
            box=(0.021875, 0.007875, 0.008 * 83 / 90),
        )
    _shape(
        mug,
        "handle_bar",
        (0.0564375, 0, 0.048 * 83 / 90),
        box=(0.007875, 0.007875, 0.065 * 83 / 90),
    )


def _stand(stand):
    stage = stand.GetStage()
    visual = UsdGeom.Xform.Define(stage, stand.GetPath().AppendChild("Visual"))
    visual.AddScaleOp().Set(Gf.Vec3f(1, 1, 199 / 214))
    _shape(stand, "disc", (0, 0, 0.0025), cylinder=(0.04, 0.005))
    _shape(stand, "post", (-0.0395, 0, 0.1035), cylinder=(0.003, 0.197))
    _shape(stand, "cone", (0, 0, 0.166), cylinder=(0.04, 0.074))
    # Fit the calibrated metal collar over the irregular rim of the cloth scan.
    _rim(stand, 0.031, 0.0397, 0.196, 0.2015, _DARK)
    _shape(
        stand,
        "grounds",
        (0, 0, 0.190),
        cylinder=(0.030, 0.008),
        color=(0.16, 0.052, 0.012),
        collide=False,
    )


def _kettle(kettle):
    visual = UsdGeom.Xform.Define(kettle.GetStage(), kettle.GetPath().AppendChild("Visual"))
    # Scale the 127 mm handle lever of the scanned kettle to the station grip.
    visual.AddScaleOp().Set(Gf.Vec3f(91 / 127, 0.66, 0.96))
    _inertia(
        kettle,
        1.0,
        (0.00926, 0, 0.11384),
        (0.00537996, 0.00474611, 0.0019991),
        (0.706504, 0.029202, 0.029202, 0.706504),
    )
    _shape(kettle, "body", (0, 0, 0.100), cylinder=(0.0565, 0.2))
    _shape(kettle, "lid", (0, 0, 0.216), cylinder=(0.046, 0.032))
    # Individual rails leave room to wrap the fingers through the handle.
    _shape(
        kettle, "handle_bar", (0.091, 0, 0.14), capsule=(0.008, 0.0801, (0.999688, 0, 0.0249766, 0))
    )
    _shape(
        kettle, "handle_top", (0.069, 0, 0.196), capsule=(0.008, 0.038, (0.707107, 0, -0.707107, 0))
    )
    _shape(
        kettle,
        "handle_bottom",
        (0.0715, 0, 0.078),
        capsule=(0.008, 0.0460108, (0.932458, 0, 0.361278, 0)),
    )


def _base(base):
    base.GetChild("Visual").GetChild("botao_chaleira").SetActive(False)
    _shape(base, "pad", (0, 0, BASE_HEIGHT_M / 2), cylinder=(0.08, BASE_HEIGHT_M))


def _handle_switch(kettle, switch):
    """Attach the spring-loaded plunger along the kettle's local vertical."""
    _shape(
        switch,
        "plunger",
        (0, 0, 0),
        cylinder=(BUTTON_RADIUS_M, 2 * BUTTON_HALF_HEIGHT_M),
        color=(0.98, 0.06, 0.04),
    )
    UsdPhysics.MassAPI.Apply(switch).CreateMassAttr(0.01)
    slide = UsdPhysics.PrismaticJoint.Define(
        switch.GetStage(), switch.GetPath().AppendChild("travel")
    )
    slide.CreateBody0Rel().SetTargets([kettle.GetPath()])
    slide.CreateBody1Rel().SetTargets([switch.GetPath()])
    slide.CreateLocalPos0Attr(Gf.Vec3f(*BUTTON_CENTER_M))
    # The plunger sinks into the rail when pressed. Only the two connected
    # bodies ignore one another. The fingertip still contacts the plunger.
    slide.CreateCollisionEnabledAttr(False)
    slide.CreateAxisAttr("Z")
    slide.CreateLowerLimitAttr(-0.007)
    slide.CreateUpperLimitAttr(0)
    drive = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(180)
    drive.CreateDampingAttr(4)
    drive.CreateTargetPositionAttr(0.001)


def build_props(stage, asset_dir: Path, cup, filter_xy, kettle, table_z=0.058):
    """Populate a Z-up stage in meters, with the pelvis at the world origin."""
    assets = Path(asset_dir).resolve()
    material = UsdShade.Material.Define(stage, _MATERIAL)
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(0.9)
    friction.CreateDynamicFrictionAttr(0.8)
    friction.CreateRestitutionAttr(0)
    props = {}

    def add(name, xy, height=0, yaw=0, free=False):
        prim = _body(stage, assets, name, (*xy, table_z + height), yaw, free=free)
        props[name] = str(prim.GetPath())
        return prim

    _table(add("table", (0.45, 0)))
    _mug(add("mug", cup, 0.0002, 90, free=True))
    _stand(add("stand", filter_xy, yaw=-105))
    kettle_z = BASE_HEIGHT_M + 0.0002  # Initial clearance before settling.
    vessel = add("kettle", kettle, kettle_z, KETTLE_YAW_DEG, free=True)
    _kettle(vessel)
    _base(add("base", kettle))
    switch_xy = (kettle[0] + BUTTON_OFFSET_M[0], kettle[1] + BUTTON_OFFSET_M[1])
    switch_z = kettle_z + BUTTON_CENTER_M[2]
    _handle_switch(vessel, add("switch", switch_xy, switch_z, KETTLE_YAW_DEG, free=True))
    for name, height, radius, length in (
        ("jar", 0.001, 0.055, 0.060),
        ("lid", 0.062, 0.055, 0.035),
    ):
        _shape(
            add(name, (0.49, 0.235), height), "body", (0, 0, length / 2), cylinder=(radius, length)
        )
    return props
