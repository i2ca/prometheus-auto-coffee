"""Export the simulation mug and the 210 mm dripper as standalone glTF models."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

OUTPUT = Path(__file__).resolve().parent
SCENE = OUTPUT.parents[1] / "scene"
XML = ET.parse(SCENE / "cena_cafe_medidas.xml").getroot()
DRIPPER_HEIGHT = 0.210


def parts(body):
    """Read the visible, object-local geometry without the scene placement pose."""
    result = {}
    for geom in XML.findall(f"./worldbody/body[@name='{body}']/geom[@group='1']"):
        name = geom.get("name").removesuffix("_vis")
        if geom.get("type") == "mesh":
            asset = XML.find(f"./asset/mesh[@name='{geom.get('mesh')}']")
            mesh = trimesh.load_mesh(SCENE / "assets" / asset.get("file"))
            # Coincident vertices at the axis of revolution form zero-area faces.
            mesh.update_faces(mesh.nondegenerate_faces())
            mesh.remove_unreferenced_vertices()
            if mesh.volume < 0:
                mesh.invert()
        elif geom.get("type") == "cylinder":
            radius, half = map(float, geom.get("size").split())
            mesh = trimesh.creation.cylinder(radius=radius, height=2 * half, sections=72)
        else:
            raise ValueError(f"Unsupported part {name}")
        mesh.apply_translation(np.fromstring(geom.get("pos", "0 0 0"), sep=" "))
        material = XML.find(f"./asset/material[@name='{geom.get('material')}']")
        rgba = np.fromstring(material.get("rgba"), sep=" ")
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name=material.get("name"),
                baseColorFactor=rgba,
                metallicFactor=0.4 if material.get("name") == "aco_preto" else 0.0,
                roughnessFactor=1.0 - float(material.get("shininess")),
                doubleSided=not mesh.is_watertight,
            )
        )
        result[name] = mesh
    return result


def export(filename, meshes, height):
    scene = trimesh.Scene()
    for name, mesh in meshes.items():
        # MuJoCo Z up to glTF Y up, with the base on the origin plane.
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    data = scene.export(file_type="glb", include_normals=True)
    restored = trimesh.load_scene(trimesh.util.wrap_as_stream(data), file_type="glb")
    np.testing.assert_allclose(restored.bounds[:, 1], [0, height], atol=1e-7)
    for name, mesh in meshes.items():
        np.testing.assert_allclose(restored.geometry[name].bounds, mesh.bounds, atol=1e-7)
    (OUTPUT / filename).write_bytes(data)


def main():
    mug = parts("copo")
    np.testing.assert_allclose(mug["copo"].extents, [0.080, 0.080, 0.090])
    export("caneca.glb", mug, 0.090)

    dripper = parts("coador")
    # Raise the complete upper assembly. Leave the base and post foot in place.
    delta = DRIPPER_HEIGHT - max(mesh.bounds[1, 2] for mesh in dripper.values())
    post = dripper["coador_haste"]
    post.vertices[post.vertices[:, 2] > post.bounds[:, 2].mean(), 2] += delta
    for name in ("coador_aro", "coador_braco", "coador_filtro"):
        dripper[name].apply_translation([0, 0, delta])
    export("coador-210mm.glb", dripper, DRIPPER_HEIGHT)


if __name__ == "__main__":
    main()
