"""Install the coffee props on the calibrated bench before MuJoCo compilation."""

import xml.etree.ElementTree as ET

import numpy as np

from engine import TABLE, xyz
from kettle_switch import BUTTON_CENTER_M, BUTTON_HALF_HEIGHT_M, BUTTON_RADIUS_M, KETTLE_YAW_DEG

MUG_XY = (0.265, -0.055)
FILTER_XY = (0.365, 0.025)
KETTLE_XY = (0.455, -0.160)


def right_hand_station(xml):
    """Point the handle toward the right hand, 30 degrees back from -Y."""
    world = xml.find("worldbody")
    kettle = world.find("./body[@name='chaleira']")
    half_angle = np.deg2rad(KETTLE_YAW_DEG) / 2
    kettle.set("quat", xyz([np.cos(half_angle), 0, 0, np.sin(half_angle)]))
    # Keep the support post on the far side of the right-hand approach.
    world.find("./body[@name='coador']").set("quat", "0.608761429 0 0 -0.79335334")
    # Keep the coffee jar visible on the unoccupied side of the table.
    for name in ("pote", "tampa"):
        part = world.find(f"./body[@name='{name}']")
        pos = np.fromstring(part.get("pos"), sep=" ")
        pos[:2] = (0.49, 0.235)
        part.set("pos", xyz(pos))
    # The historical scene has a separate button housing on the base. Move
    # its spring joint to the handle so travel is relative to the moving jar.
    base = world.find("./body[@name='base_eletrica']")
    for part in base.findall("geom"):
        if part.get("name", "").startswith("suporte_"):
            base.remove(part)
    button = base.find("./body[@name='chave']")
    base.remove(button)
    button.set("pos", xyz(BUTTON_CENTER_M))
    button.find("./geom[@name='botao']").set("size", xyz([BUTTON_RADIUS_M, BUTTON_HALF_HEIGHT_M]))
    kettle.append(button)
    # The simplified handle mesh ends below the switch. Draw the fixed sleeve
    # around the spring without adding mass or duplicating its contact surface.
    ET.SubElement(
        kettle,
        "geom",
        name="switch_sleeve",
        type="cylinder",
        pos=xyz([*BUTTON_CENTER_M[:2], BUTTON_CENTER_M[2] - 0.010]),
        size=xyz([BUTTON_RADIUS_M + 0.001, 0.007]),
        material="plastico_preto",
        mass="0",
        contype="0",
        conaffinity="0",
    )


def align_props(xml, top):
    # The source mesh offsets include the clearance under the kettle and lid.
    # Retain their collision geometries and joints. Only move the support plane.
    world = xml.find("worldbody")
    for name in ("pote", "tampa", "base_eletrica", "chaleira", "coador"):
        body = world.find(f"./body[@name='{name}']")
        pos = np.fromstring(body.get("pos"), sep=" ")
        pos[2] += top - TABLE
        body.set("pos", xyz(pos))
