# Sources and design decisions

The team reviewed both I2CA repositories and their GitHub wikis on 18 December 2026. The code links below point to the revisions used for the simulation. Wiki links open the current pages, so each section also records the wiki revision reviewed.

## Current I/O adapters

[Arm positioning](shared-pickup.md#arm-positioning) uses a [local trajectory](../pose_motion.py) and [common controller](../initial_pose.py) across all adapters. The physical adapter reads the panel’s busy status before acquiring the arms. It never dispatches a Jetson pose routine.

The [v3 command and panic service](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/robo_g1/dex3_g1_server_v3_panico.py) informs the simulated stop latch. The [Jetson launch script](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/robo_g1/init_prometheus-vla.sh) supplies the firm-grip defaults for the [simulated hand drive](../sim_dex3.py). See the [shared controller](shared-pickup.md) for the scope of the emulation.

The [Isaac Sim adapter](isaacsim.md) uses the visual models and fixed-base G1 selection from [lw_cafe](https://github.com/i2ca/UnifoLM-WLA-Prometheus/tree/6c385e31553211f08b45afd7073131e52db5316b/lw_cafe). Its [asset installer](../tools/isaac_assets.py) pins four Unitree USD layers. The [scene builder](../isaac_scene.py) adjusts the visuals and authors collision geometry in memory for the shared 70 mm mug and bench.

## Components used in the historical simulation benchmark

| Component | Upstream source | How this project uses it |
| --- | --- | --- |
| Unitree G1, Dex3 hands and coffee station | [Ψ0 scene and assets](https://github.com/i2ca/prometheus-vla/tree/4b6e750e8e89494ef6fd8cbe999579084eb83d61/psi0/cena) from `prometheus-vla` | The scene XML and its mesh and texture files retain their upstream names under `scene/`. The [Ψ0 notes](https://github.com/i2ca/prometheus-vla/blob/4b6e750e8e89494ef6fd8cbe999579084eb83d61/psi0/README.md) give the laboratory dimensions, including the 90 mm tall, 80 mm diameter mug and 232 mm tall kettle. |
| Mug grasp and arm motion | [Scripted mug demonstration](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/demo_caneca_v2.py) and [v2 simulator](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/lerobot-ext/wla/sim_cafe_v2.py) from `UnifoLM-WLA-Prometheus` | The local controller adapts the finger configurations, lateral grasp offset, 0.785 m tabletop height and minimum-jerk interpolation. It solves inverse kinematics for the wrists in the Ψ0 model. |
| Kettle heating and water flow | [Heater](https://github.com/i2ca/prometheus-vla/blob/77ba62e33b44c950e58a05404108f40565a7168d/gpt6-astra-direct/coffee-cloth/scripts/kettle_heater.py) and [liquid model](https://github.com/i2ca/prometheus-vla/blob/77ba62e33b44c950e58a05404108f40565a7168d/gpt6-astra-direct/coffee-cloth/scripts/kettle_liquid.py) from the `Luiz-astra-direct` branch of `prometheus-vla` | The simulator maps physical switch travel and fingertip contact to the heater, accelerates the heating clock, uses the Ψ0 spout location and makes the drainage coefficient configurable. These are simplified models of heat and liquid transfer. |

The simulator adapts the XML in memory. It repositions the utensils, fixes the coffee jar and lid, removes the scoop, and models the dripper base, post and filter with simple collision shapes. A spring-loaded switch replaces the fixed button. The kettle and mug keep their free joints. The filter starts with grounds and the kettle starts with water.

The [upstream credits](https://github.com/i2ca/UnifoLM-WLA-Prometheus/blob/61afdd5525e1996dc859b378e3f00029b3f3c14d/README.md) identify Unitree Robotics as the source of the G1 robot description and meshes. The scene and its third-party assets retain their respective upstream terms. The project’s MIT license does not grant additional rights to third-party material.

## Prometheus VLA wiki

[Wiki home](https://github.com/i2ca/prometheus-vla/wiki) · reviewed revision `c14d2882092989f6329519052db342da0828db43`

The wiki identifies Prometheus as a Unitree G1 EDU Ultimate B and describes the broader goal of preparing coffee in an unfamiliar kitchen. Its [environment](https://github.com/i2ca/prometheus-vla/wiki/instala%C3%A7%C3%A3o_do_ambiente), [recording](https://github.com/i2ca/prometheus-vla/wiki/Record) and [inference](https://github.com/i2ca/prometheus-vla/wiki/inferencia-assync) guides refer to the `lerobot-nn` branch and the team's teleoperation and training workflow. This simulation takes the coffee scene from `main`.

The [Direct policy contract](https://github.com/i2ca/prometheus-vla/blob/4b6e750e8e89494ef6fd8cbe999579084eb83d61/gpt6-astra-direct/docs/CONTRATO-DIRECT.md) describes a separate experiment in which a model issues short palm movements using three RGB images and proprioception. Here, GPT-6.3 Astra selects a skill command and a visible target from an annotated camera panel. The local controller turns those selections into wrist trajectories and actuator commands. The simulator uses physical state to evaluate contacts, heat and flow. The saved decision panels, instructions and responses document what the model saw and selected.

The earlier [coffee sequence script](https://github.com/i2ca/prometheus-vla/blob/77ba62e33b44c950e58a05404108f40565a7168d/gpt6-astra-direct/coffee-cloth/scripts/run_cadeia_completa.py) references saved results and a grasp seed absent from that revision. The current sequence starts with the prepared scene and carries the resulting physical state through all five skills.

## UnifoLM WLA Prometheus wiki

[Wiki home](https://github.com/i2ca/UnifoLM-WLA-Prometheus/wiki) · reviewed revision `f0299228ba1169e9508b2aaa39769debdec4c391`

The [v1 simulation guide](https://github.com/i2ca/UnifoLM-WLA-Prometheus/wiki/Simulacao) describes a fixed pelvis, head and wrist cameras, and a bridge that exposes the same ports as the real robot. Both simulator adapters run locally without starting that bridge. The [v2 simulation and model guide](https://github.com/i2ca/UnifoLM-WLA-Prometheus/wiki/Simulacao-e-Modelos) reported that the compiled v2 scene was pending publication at the time of review. The WLA v15 server uses private weights and lists a 24 GB NVIDIA GPU requirement. The default MuJoCo adapter uses the portable Ψ0 scene. Neither simulator requires the WLA server or its weights.

### What to check when extending the experiment

- **Skill transitions.** [Lessons 19–23](https://github.com/i2ca/UnifoLM-WLA-Prometheus/wiki/Licoes-Aprendidas) describe how the height and visibility of the lifted mug affect placement. Check that each skill can start from the actual final state of the preceding skill. Vary the target position to test whether the controller follows the image.
- **Placement.** The team’s [v8 placement analysis](https://github.com/i2ca/UnifoLM-WLA-Prometheus/wiki/Por-que-o-v8-erra-no-coador) found releases roughly 7 cm above the training height. Check support contact, lateral alignment and stability after the fingers withdraw.
- **Scope of the evidence.** The [reported WLA results](https://github.com/i2ca/UnifoLM-WLA-Prometheus/wiki/Resultados) cover earlier robot trials, including mug manipulation. The switch, kettle grasp and pour in this repository have been evaluated in simulation. The videos document a prepared workbench and do not establish performance on physical hardware or in an unfamiliar kitchen.
