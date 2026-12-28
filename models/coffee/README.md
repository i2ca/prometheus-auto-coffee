# Coffee station models

## Current equipment

| Model | Source and dimensions |
| --- | --- |
| [caneca.glb](caneca.glb) | Simulation mug including its handle. Height 90 mm, outside body diameter 80 mm excluding the handle. |
| [coador-210mm.glb](coador-210mm.glb) | Simulation dripper with a 210 mm overall height from the tabletop to the highest point of the assembled stand. |
| [chaleira.glb](chaleira.glb) | Original textured kettle supplied by the team. Its physical scale still needs verification. |

The mug and dripper exports use meters, Y up, and a base at Y = 0. The dripper
post is 6 mm longer than in the [MuJoCo scene](../../scene/cena_cafe_medidas.xml).
The arm, ring and cloth move up together. The base stays fixed. The ring axis
intersects the ring plane 207.5 mm above the tabletop.

These standalone visual models leave the simulation, collision geometry and
physical controller unchanged. To rebuild the mug and dripper, run
`python models/coffee/export_models.py` in an environment with NumPy and
trimesh 5.2.6. The exporter loads the saved GLBs and checks each part's bounds.

## Earlier references

Keep these files for visual comparison only. Use the models above for the mug
and dripper dimensions.

| File | Object |
| --- | --- |
| [coador.glb](coador.glb) | Earlier dripper |
| [copo_physics.usda](copo_physics.usda) | Earlier mug with 28 convex collision meshes |
| [pote.glb](pote.glb) | Jar |
| [scoop.glb](scoop.glb) | Scoop |
| [tampa.glb](tampa.glb) | Lid |

The USDA mug uses Z up and declares meters as the unit.
Its original workstation paths have been made relative. The source omitted
`copo_texture.png`. Place that file beside the USDA to restore the mug's texture.
