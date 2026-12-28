# Coffee station reference models

These assets are for visual inspection. Their scale and physical properties have
not been verified against the equipment. The simulator uses [the MuJoCo scene](../../scene/)
and the physical planner uses independent measurements.

| File | Object |
| --- | --- |
| [chaleira.glb](chaleira.glb) | Kettle |
| [coador.glb](coador.glb) | Coffee dripper |
| [copo_physics.usda](copo_physics.usda) | Mug with 28 convex collision meshes |
| [pote.glb](pote.glb) | Jar |
| [scoop.glb](scoop.glb) | Scoop |
| [tampa.glb](tampa.glb) | Lid |

Each GLB includes its texture. The mug uses Z up and declares meters as the unit.
Its original workstation paths have been made relative. The source omitted
`copo_texture.png`. Place that file beside the USDA to restore the mug's texture.
