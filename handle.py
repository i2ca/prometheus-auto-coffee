"""Contact and enclosure checks for the simulated Dex3 and the Ψ0 kettle."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Grip:
    palm: bool
    fingers: int
    through: bool

    @property
    def wrapped(self):
        return self.palm and self.through and self.fingers >= 2


class HandleSensor:
    """Check the vertical handle independently of the commanded hand pose."""

    def __init__(self, m, d, side="left"):
        self.data = d
        self.sign = 1 if side == "left" else -1
        self.bar = d.geom("chaleira_alca_v")
        self.radius, self.half_length = m.geom_size[self.bar.id, :2]
        # The palm and wrist share a body. Only count the actual palm mesh.
        palm = m.mesh(f"{side}_hand_palm_link").id
        self.palm = next(
            i for i, mesh in enumerate(m.geom_dataid) if m.geom_contype[i] and mesh == palm
        )
        self.fingers = {}
        for i, body in enumerate(m.geom_bodyid):
            name = m.body(body).name
            if name.startswith(f"{side}_hand_"):
                self.fingers[i] = name.split("_")[2]
        self.distal = [d.body(f"{side}_hand_{name}_1_link") for name in ("index", "middle")]

    def through(self, link):
        # Express the first 40 mm of the distal phalanx in the slanted bar
        # frame, even while pouring. Its centerline must cross y=0 on the
        # inner side of the bar, within the span between the two crosspieces.
        frame = self.bar.xmat.reshape(3, 3)
        p = (link.xpos - self.bar.xpos) @ frame
        v = link.xmat.reshape(3, 3)[:, 0] @ frame
        if not self.sign * p[1] < 0 < self.sign * (p[1] + 0.040 * v[1]):
            return False
        x, _, z = p - (p[1] / v[1]) * v
        return bool(x < -self.radius and abs(z) < self.half_length)

    def read(self):
        touching = set()
        bar = self.bar.id
        for i, j in self.data.contact.geom:
            if i == bar:
                touching.add(j)
            elif j == bar:
                touching.add(i)
        fingers = {self.fingers[i] for i in touching if i in self.fingers}
        return Grip(
            self.palm in touching,
            len(fingers),
            all(self.through(link) for link in self.distal),
        )
