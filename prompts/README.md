# GPT-6.3 Astra prompts

Each `.txt` file supplies the instructions for one kind of model request. The nine coffee tasks share the same planner. [Task definitions](../task_machine.py) supply the current goal, entry condition and expected result. The [planner](../task_policy.py) adds the available primitives, measurements, decision history and optional demonstrations at each step.

| Template | When Astra receives it | Caller |
| --- | --- | --- |
| [plan_motion_primitives.txt](plan_motion_primitives.txt) | Choose a batch of movements, observe, finish or stop for the current goal. Also used by the wrist experiment. | [task_policy.py](../task_policy.py) |
| [localize_landmarks.txt](localize_landmarks.txt) | Locate requested features such as the mug rim in one head image. | [head_vision.py](../head_vision.py) |
| [plan_mug_pickup.txt](plan_mug_pickup.txt) | Propose six constrained primitives, request another observation or stop at the supervised RGB-D station. | [real_policy.py](../real_policy.py) |
| [check_grasp_approach.txt](check_grasp_approach.txt) | Check the open-hand approach before finger closure when guidance is enabled. | [approach_check.py](../approach_check.py) |
| [review_mug_pickup.txt](review_mug_pickup.txt) | Assess whether the mug stayed raised after a confirmed stop when review is enabled. | [pickup_review.py](../pickup_review.py) |
| [inspect_scene.txt](inspect_scene.txt) | List visible objects in a read-only scene inspection. | [scene_vision.py](../scene_vision.py) |
| [select_legacy_coffee_action.txt](select_legacy_coffee_action.txt) | Choose one command and target in the earlier five-stage simulation. | [policy.py](../policy.py) |

## Editing and reproducing a request

Edit the English text between runs and restart the program. Keep the named placeholders in each template. The [loader](../prompt_loader.py) substitutes them once and drops the file's final newline. Write `$$` for a literal dollar sign. A missing or unexpected placeholder stops rendering before the model call.

- `$observation_json` carries the current measurements and the context needed for that decision.
- `$width`, `$height`, `$max_u` and `$max_v` describe image dimensions and the last valid pixel indices. `$landmarks` includes only the requested entries from [landmark_descriptions.json](landmark_descriptions.json).
- `$goal`, `$targets`, `$actions` and `$history` reflect the selected legacy stages and completed commands. [legacy_coffee_phrases.json](legacy_coffee_phrases.json) includes the human-assisted heating variants and target labels.

The caller saves the rendered request beside the image and response schema in the run directory. Look for `prompt.txt`, `policy-prompt.txt`, `approach-prompt.txt`, `review-prompt.txt` or a numbered `.txt` file in the legacy demo. Keep these records local when they contain station data. Run `./prometheus test test_prompts.py` from the repository root to check rendering offline.
