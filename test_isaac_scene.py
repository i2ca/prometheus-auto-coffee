"""Optional OpenUSD checks. Run with python -m unittest test_isaac_scene."""

import unittest
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "UnifoLM-WLA-Prometheus/lw_cafe/objetos_usd"


class TestIsaacScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from pxr import Usd, UsdGeom
        except ModuleNotFoundError as exc:
            if exc.name != "pxr":
                raise
            raise unittest.SkipTest("Use an environment with OpenUSD (usd-core)") from exc
        if not ASSETS.is_dir():
            raise unittest.SkipTest("Missing the sibling lw_cafe USD models")

        from isaac_scene import build_props

        cls.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(cls.stage, 1.0)
        UsdGeom.SetStageUpAxis(cls.stage, "Z")
        cls.paths = build_props(cls.stage, ASSETS, (0.265, -0.055), (0.365, 0.025), (0.455, -0.160))

    def world(self, path, local=(0, 0, 0)):
        from pxr import Usd, UsdGeom

        transform = UsdGeom.Xformable(self.stage.GetPrimAtPath(path))
        return transform.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).Transform(local)

    def test_models_keep_the_measured_work_planes(self):
        from pxr import Gf, UsdGeom

        # The scanned mug origin is offset from the actual rim center.
        rim = self.world("/World/mug/Mesh", (0.012, 0.0005, 0.092))
        self.assertTrue(Gf.IsClose(rim, Gf.Vec3d(0.265, -0.055, 0.1412), 1e-7))
        self.assertGreater(self.world("/World/mug/handle_bar")[1], rim[1])
        top = self.world("/World/stand/disc", (0, 0, 0.0025))
        self.assertTrue(Gf.IsClose(top, Gf.Vec3d(0.365, 0.025, 0.063), 1e-7))
        points = UsdGeom.Mesh.Get(self.stage, "/World/stand/rim").GetPointsAttr().Get()
        self.assertAlmostEqual(max(p[2] for p in points), 0.2015)
        self.assertAlmostEqual(max(p[0] for p in points), 0.0397)
        self.assertLess(self.world("/World/kettle/handle_bar")[1], -0.16)

    def test_only_three_bodies_move_and_all_report_contacts(self):
        from pxr import UsdPhysics

        free = set()
        for name, path in self.paths.items():
            prim = self.stage.GetPrimAtPath(path)
            self.assertTrue(prim.HasAPI(UsdPhysics.RigidBodyAPI))
            if not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get():
                free.add(name)
                self.assertEqual(prim.GetAttribute("physxRigidBody:sleepThreshold").Get(), 0.0)
                self.assertEqual(prim.GetAttribute("physxContactReport:threshold").Get(), 0.0)
        self.assertEqual(free, {"mug", "kettle", "switch"})
        for name in ("bar", "top", "bottom"):
            rail = self.stage.GetPrimAtPath(f"/World/kettle/handle_{name}")
            self.assertTrue(rail.HasAPI(UsdPhysics.CollisionAPI))
        self.assertFalse(self.stage.GetPrimAtPath("/World/mug/Collision").IsActive())
        self.assertFalse(self.stage.GetPrimAtPath("/World/kettle/Colisao").IsActive())

    def test_button_geometry_and_return_spring(self):
        from pxr import Gf, UsdGeom, UsdPhysics

        base = self.stage.GetPrimAtPath("/World/base")
        self.assertFalse(base.GetChild("Visual").GetChild("botao_chaleira").IsActive())
        self.assertFalse(base.GetChild("floor"))
        button = UsdGeom.Cylinder.Get(self.stage, "/World/switch/plunger")
        self.assertTrue(button.GetPrim().HasAPI(UsdPhysics.CollisionAPI))
        self.assertAlmostEqual(button.GetRadiusAttr().Get(), 0.011)
        self.assertAlmostEqual(button.GetHeightAttr().Get(), 0.012)
        top = self.world("/World/switch/plunger", (0, 0, 0.006))
        # 235 mm above the bench plus 0.2 mm of initial settling clearance.
        self.assertTrue(Gf.IsClose(top, Gf.Vec3d(0.4135, -0.23188011, 0.2932), 1e-7))
        slide = UsdPhysics.PrismaticJoint.Get(self.stage, "/World/switch/travel")
        self.assertEqual(slide.GetBody0Rel().GetTargets(), [self.paths["kettle"]])
        self.assertEqual(slide.GetBody1Rel().GetTargets(), [self.paths["switch"]])
        anchor = self.world("/World/kettle", slide.GetLocalPos0Attr().Get())
        self.assertTrue(Gf.IsClose(anchor, self.world("/World/switch"), 1e-7))
        self.assertFalse(slide.GetCollisionEnabledAttr().Get())
        self.assertEqual(slide.GetAxisAttr().Get(), "Z")
        self.assertAlmostEqual(slide.GetLowerLimitAttr().Get(), -0.007)
        self.assertEqual(slide.GetUpperLimitAttr().Get(), 0.0)
        drive = UsdPhysics.DriveAPI.Get(slide.GetPrim(), "linear")
        self.assertEqual(drive.GetStiffnessAttr().Get(), 180)
        self.assertEqual(drive.GetDampingAttr().Get(), 4)
        self.assertAlmostEqual(drive.GetTargetPositionAttr().Get(), 0.001)
