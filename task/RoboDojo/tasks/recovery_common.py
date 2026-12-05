"""One-shot simulator interventions with observed setbacks and matched sham controls."""

import numpy as np

from .custom_task_progress import as_array


class RecoveryCommon:
    def gen_instruction(self, env_idx):
        return [self.public_goal]

    def gen_detailed_instruction(self, env_idx):
        return self.public_goal

    def run_reward(self):
        super().run_reward()
        self._recovery = {}
        lm = self.scene_manager.layout_manager
        for i in range(self.num_envs):
            layout = lm.saved_layouts[i]
            variant = layout["Table"]["task_variation"]["recovery_condition"]
            if variant not in ("disturbed", "sham"):
                raise ValueError("Unknown recovery condition")
            self._recovery[i] = dict(
                variant=variant,
                initial={},
                trigger=False,
                setback=False,
                recovered=False,
                ticks=0,
                stable_ticks=0,
                trigger_tick=None,
            )
            self._init_case(i)
        self.reward_manager.func_parser.recovery_evidence = lambda args: float(self._eligible(args["env_idx"]))
        for i in range(self.num_envs):
            final = self.reward_manager.final_check_list[i]
            # Keep the original physical goal live at termination even for
            # upstream tasks whose ordinary sequential check can latch early.
            gate = ("recovery_evidence", {})
            if final:
                final[-1] = [*final[-1], gate]
            else:
                stages = self.reward_manager.check_list[i]
                if len(stages) != 1:
                    raise ValueError("Expected one native terminal arrangement")
                final.append([*stages[0], gate])

    def reset(self, seed=None, options=None):
        self._recovery = {}
        return super().reset(seed=seed, options=options)

    def _xyz(self, i, label):
        pos, _ = self.scene_manager.layout_manager.get_instance_pose(env_idx=i, label=label)
        result = as_array(pos)
        if result.shape != (3,) or not np.isfinite(result).all():
            raise ValueError(f"Invalid recovery pose {label}")
        return result.copy()

    def _obj(self, i, label):
        lm = self.scene_manager.layout_manager
        return lm.get_scene_object(i, lm.get_instance_name(i, label))

    def _offset(self, i, label, delta):
        obj = self._obj(i, label)
        pos, _ = obj.get_world_pose()
        offset = pos.new_tensor(delta) if hasattr(pos, "new_tensor") else np.asarray(delta)
        obj.set_world_pose(position=pos + offset)

    def _init_case(self, i):
        h = self._recovery[i]
        k = self.recovery_kind
        labels = {
            "slip": ["incline_cube", "incline_rig"],
            "insertion": ["charger", "socket"],
            "payload": ["basket", "payload0", "target_zone"],
            "support": ["block0", "block1", "block2", "block5", "block6"],
            "route": ["basket", "target_zone", "route_gate"],
        }[k]
        h["initial"] = {n: self._xyz(i, n) for n in labels}
        if k == "slip":
            h["distance0"] = self._measure(i)["target_distance_m"]
        if k == "insertion":
            h["distance0"] = np.linalg.norm(h["initial"]["charger"] - h["initial"]["socket"])
        if k == "route":
            start = h["initial"]["basket"]
            end = h["initial"]["target_zone"]
            direction = end[:2] - start[:2]
            h["length"] = float(np.linalg.norm(direction))
            if h["length"] < 0.25:
                raise ValueError("Insufficient distance for two routes")
            h["direction"] = direction / h["length"]
            h["side"] = np.array([-h["direction"][1], h["direction"][0]])

    def _sample_case(self, i):
        h = self._recovery[i]
        k = self.recovery_kind
        o = h["initial"]
        if k == "slip":
            distance = self._measure(i)["target_distance_m"]
            ready = distance < h["distance0"] - 0.055
            if not h["trigger"] and ready:
                h["best"] = distance
                direction = o["incline_cube"][:2] - self._xyz(i, "incline_cube")[:2]
                norm = np.linalg.norm(direction)
                if norm < 0.025:
                    return False, False, False
                if h["variant"] == "disturbed":
                    self._obj(i, "incline_cube").set_linear_velocity(np.r_[0.65 * direction / norm, 0.0])
            return (
                ready,
                distance > h.get("best", distance) + 0.035,
                distance < h.get("best", distance) - 0.012,
            )
        if k == "insertion":
            socket = self._xyz(i, "socket")
            charger = self._xyz(i, "charger")
            distance = np.linalg.norm(socket - charger)
            ready = 0.035 < distance < 0.11 and distance < h["distance0"] - 0.04
            if ready and not h["trigger"]:
                h["near"] = distance
                direction = socket[:2] - charger[:2]
                if np.linalg.norm(direction) < 0.005:
                    direction = np.array([1.0, 0.0])
                h["delta"] = np.r_[0.07 * direction / np.linalg.norm(direction), 0.0]
                h["from"] = socket
                if h["variant"] == "disturbed":
                    self._offset(i, "socket", h["delta"])
            shifted = "from" in h and np.linalg.norm(socket - h["from"]) > 0.05
            return (
                ready,
                shifted and distance > h.get("near", distance) + 0.015,
                distance < h.get("near", 0),
            )
        if k == "payload":
            basket = self._xyz(i, "basket")
            inside = bool(
                self.reward_manager.check_once(
                    self.reward_manager.is_A_in_B(label_A="payload0", label_B="basket"),
                    i,
                )
            )
            ready = np.linalg.norm(basket[:2] - o["basket"][:2]) > 0.055 and inside
            if ready and not h["trigger"] and h["variant"] == "disturbed":
                self._obj(i, "payload0").set_linear_velocity(np.array([0.0, -0.55, 1.0]))
            return ready, not inside, inside
        if k == "support":
            base = all(self.reward_manager.check_once(c, i) for c in self._base_structure_checks())
            board = self._xyz(i, "block0")
            prev = h.get("last_board", board)
            stable = base and np.linalg.norm(board - prev) < 0.0015
            h["last_board"] = board
            h["stable_ticks"] = h["stable_ticks"] + 1 if stable else 0
            ready = h["stable_ticks"] >= 12
            if ready and not h["trigger"] and h["variant"] == "disturbed":
                supports = [(n, self._xyz(i, n)) for n in ("block1", "block2", "block5", "block6")]
                n, p = min(
                    (pair for pair in supports if pair[1][2] < board[2]),
                    key=lambda pair: np.linalg.norm(pair[1][:2] - board[:2]),
                )
                direction = p[:2] - board[:2]
                if np.linalg.norm(direction) < 0.001:
                    direction = np.array([1.0, 0.0])
                self._offset(i, n, np.r_[0.095 * direction / np.linalg.norm(direction), 0.0])
            return ready, not base, ready
        basket = self._xyz(i, "basket")
        delta = basket[:2] - o["basket"][:2]
        forward = float(delta @ h["direction"])
        side = float(delta @ h["side"])
        ready = 0.035 < forward < 0.35 * h["length"]
        if ready and not h["trigger"]:
            h["closed_side"] = 1.0 if side >= 0 else -1.0
            if h["variant"] == "disturbed":
                gate = self._xyz(i, "route_gate")
                stop = o["basket"][:2] + 0.53 * h["length"] * h["direction"] + 0.105 * h["closed_side"] * h["side"]
                h["gate_target"] = np.r_[stop, o["target_zone"][2] + 0.10]
                self._offset(i, "route_gate", h["gate_target"] - gate)
        blocked = "gate_target" in h and np.linalg.norm(self._xyz(i, "route_gate") - h["gate_target"]) < 0.012
        alternate = 0.42 * h["length"] < forward < 0.72 * h["length"] and side * h.get("closed_side", 0) < -0.105
        return ready, blocked, alternate

    def sample_custom_progress(self, env_idx_list):
        sample = getattr(super(), "sample_custom_progress", None)
        if callable(sample):
            sample(env_idx_list)
        for i in env_idx_list:
            if i not in getattr(self, "_recovery", {}):
                continue
            h = self._recovery[i]
            h["ticks"] += 1
            ready, setback, recovered = self._sample_case(i)
            if not h["trigger"] and ready:
                h["trigger"] = True
                h["trigger_tick"] = h["ticks"]
            elif h["trigger"] and not h["setback"] and setback:
                h["setback"] = h["variant"] == "disturbed"
            elif h["setback"] and recovered:
                h["recovered"] = True

    def _eligible(self, i):
        h = self._recovery[i]
        return h["trigger"] and (h["variant"] == "sham" or h["recovered"])

    def custom_episode_score(self, i, succeeded):
        h = self._recovery[i]
        if succeeded:
            return 1.0
        if h["variant"] == "disturbed" and h["recovered"]:
            return 0.75
        return 0.25 if h["trigger"] else 0.0

    def custom_progress_report(self, i, score=None):
        h = self._recovery[i]
        return {
            "recovery_condition": h["variant"],
            "intervention_trigger_tick": h["trigger_tick"],
            "setback_observed": h["setback"],
            "recovery_observed": h["recovered"],
            "credited_milestones": [
                {"label": label, "points": points, "credited": bool(ok)}
                for label, points, ok in [
                    ("Reach intervention point", 25, h["trigger"]),
                    (
                        "Recover measured lost progress",
                        75,
                        h["variant"] == "disturbed" and h["recovered"],
                    ),
                    ("Complete original task and required recovery", 100, score == 1.0),
                ]
            ],
        }
