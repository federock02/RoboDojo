# Custom RoboDojo tasks

This repository branch contains the project-specific task definitions and runtime support used alongside the standard RoboDojo tasks. The standard task definitions remain registered and unchanged.

## Task catalog

### Basket tasks

- `basket_transport_empty`
- `basket_transport_partial`
- `basket_transport_overloaded`
- `basket_transport_heavy_cubes`
- `basket_transport_fixed_cube`
- `recessed_basket`
- `recessed_heavy_basket`
- `basket_transport_empty_high_friction`
- `basket_transport_partial_high_friction`
- `basket_transport_heavy_cubes_high_friction`

### Tool tasks

- `tool_push_cube`
- `tool_pull_cube`

Both use one rigid `l_tool` asset: a 0.40 m long arm with a crossbar at the far
end and a raised handle at the near end. In `tool_push_cube` the cube starts
near the robot and the target is beyond the arms' reach; the agent pushes the
cube with the crossbar. In `tool_pull_cube` the cube starts beyond reach and the
target is near; the long arm passes beside the cube so the crossbar hooks its
far face and the agent pulls it back. The agent may also reposition or lift
the cube by hand during either task.
The checked-in asset is `task/RoboDojo/custom_assets/l_tool/00000/`; regenerate
it with `python scripts/custom_tasks/l_tool_asset.py --output
task/RoboDojo/custom_assets/l_tool/00000`.

### Cube tasks

- `cube_transport_large`
- `cube_stack_sizes`
- `cube_transport_recessed`
- `cube_transport_recessed_deep`
- `cube_transport_recessed_fragile`
- `cube_transport_pegged`
- `cube_transport_pinned`
- `cube_transport_high_friction`

### Balance task

- `seesaw_balance`: A left-to-right spring-centered beam begins tilted by a fixed, visible counterweight. Four equal cubes are available; there are no placement marks, so the agent must infer where and how many cubes balance the beam. Three cubes on the opposite side counter the beam's fixed moment. The evaluator measures cubes actually resting on the beam and its final angle (within 1.5 degrees of level), and checks that both arms return home. Seeds 0–9 vary the starting cube arrangement without changing the balance geometry. Build the asset and layouts with `python scripts/custom_tasks/seesaw_balance.py`.

### Support-dependent and articulated mechanism tasks

- `support_dependent_transport`: one large blue block supporting a smaller orange cube through free physical contact only, with two color-matched target zones. Evaluator `custom-support-drop-v1` requires both objects stably placed in their target zones, zero unsupported drop events across sampled physics steps, and arms returned home, without enforcing a fixed manipulation order.
- `drawer_button_release`: one fixed articulated tabletop drawer (`articulated_drawer/00000`) and one separate spring-loaded push button (`press_button/00000`). The drawer starts closed and physically locked via simulator-side prismatic joint limits and drive stiffness; physically pressing the button past 8 mm permanently unlocks the drawer for the episode without teleporting it open. Evaluator `custom-drawer-lock-v1` requires the drawer unlocked, opened past 10 cm, and arms returned home; button activation alone awards only partial progress. Regenerate the checked-in assets with `python scripts/custom_tasks/drawer_button_assets.py --output-root task/RoboDojo/custom_assets`.

The matching task YAML files are in `task/RoboDojo/config/`; task implementations and shared helpers are in `task/RoboDojo/tasks/`. The `dual_x5_payload_limited` robot configuration is registered in `env_cfg/robot/`.

## Seeded scenes and assets

Task definitions use RoboDojo's normal task and layout loading paths. Seed-specific layouts and generated fixture or target assets are materialized into `Assets/` and `Assets/Eval_Layout/` by the companion project setup scripts. The checked-in `custom_variant_reference_v1/` files preserve the reference layouts those generators start from. Generated seed outputs are not source files and are not committed here. The L-tool asset is source and is checked in under `task/RoboDojo/custom_assets/`; the seed installer copies it into `Assets/Object/RoboDojo/Rigid/l_tool/00000/`.

Use the companion project's `install_seeded_variants.py` and task-specific asset setup scripts to prepare the requested tasks and seeds in a RoboDojo checkout. Keep the generated layout and asset files together with that checkout when running evaluation.

## Runtime integration

The custom tasks rely on the registered limited-payload robot configuration, task-scoped rigid-body properties, seeded layout selection, and the RoboDojo evaluation client's runtime action and benchmark evaluation interfaces. The high-friction reset stability check is included in the layout manager.

## Task catalog and evaluation

`task/RoboDojo/task_catalog.json` is the task metadata source. Each custom
entry records physical principles, acquisition status, evaluator version and
proposed physical controls. Update an acquisition status only against
evidence for the deployed task revision, seed and controller.

Custom evaluator version `custom-progress-v2` awards 100 for full native
success and uses the highest satisfied partial tier for unsuccessful episodes.
The first two tiers require the closest planar target distance to drop by 25%
or 50% of the settled start distance, with at least 1 cm of progress. Later
tiers depend on terminal placement, orientation, payload containment or
stack levels, depending on the task. A transient transport milestone can earn
credit even if the object subsequently moves away from the goal. Terminal
milestones still require the physical arrangement at evaluation.

RoboDojo samples the transported object's pose after every controlled
physics step. The fragile cube allows at most 10 degrees of top-face tilt
throughout the trajectory. Tool and pin motion summaries remain available.

The L-tool evaluator version `custom-l-tool-contact-v1` requires the cube on
target, the arms at home, and at least 1 cm of net target approach accumulated
on steps with a nonzero filtered L-tool–cube contact impulse. It records peak
cube rise for diagnosis. Hand lifts carry no penalty. An isolated hand-only
trial must keep the tool out of contact and leave the cube outside the target.
If the hands can reach the target with the cube, revise the scene and retest it
before acquisition. The contact criterion is a proxy for tool-mediated motion.

Each custom result records the milestone labels, cumulative points and which
tiers received credit, alongside the official score and success flag.

Every custom task requires both end effectors to return within RoboDojo's
default home tolerances for full credit. Each position coordinate may differ
by at most 0.15 m and orientation by at most 20 degrees. Basket and cube
evaluators with this requirement are identified as `custom-progress-home-v1`.
Intermediate milestones retain their existing conditions and point values.

## Incline transport

`incline_transport` asks the agent to move one cube uphill along an 18-degree fixed ramp into a green high-friction pad. The ramp, rails and catch barrier use low-friction materials; only the target pad is high-friction. A barrier catches a cube that slips downhill so it remains on the table and can be retried. Seeds 0–9 alternate the slope direction between left-to-right and right-to-left, and vary the cube's starting position. The independent evaluator reports target-center error, cube-to-ramp clearance, and cube tilt relative to the ramp, and requires both arms to return home for full success.


## tool_select_retrieval

A 55 mm cube with an upright steel eyelet rests inside a guarded tabletop box.
Its 82 mm front opening lets the package through, above a raised lip that
blocks sliding at floor level. A slim reaching hook can enter the roof slot
and engage the eyelet. The silicone paddle is wider than either opening when flat. The agent receives
no instruction naming the correct tool. Success requires measured package
placement within the target and recorded package movement while the hook is in
contact. The post-episode report includes target offsets and tool-contact
measurements.

Ten deterministic layouts (seeds 0-9) vary the package, candidate-tool and
target positions slightly while preserving alignment with the tray and its
access opening. The scene and evaluator are pending simulator validation.

## Visual match and place

visual_match_and_place presents a physical reference card with a four-square color arrangement and four same-size patterned blocks. The instruction asks the agent to compare the patterns, place the matching block in the green tray, leave the distractors on the table, and return both arms home. The target identity is used only by the evaluator; the prompt does not identify the matching block.

The replay layouts explicitly mark the card and tray as static geometry. Seeds 0–9 vary the reference pattern, matching block position, object positions, and reference/tray positions. All layouts use the same four distinct patterns and stable tabletop geometry. The evaluator reports measured X/Y placement offsets, resting-height error, and the count of nonmatching blocks inside the tray. Build its local-preview-material assets and seeded layouts with python scripts/custom_tasks/visual_match_and_place.py.
The CPU geometry and seed checks pass; simulator reset and rendered-scene validation are pending.
