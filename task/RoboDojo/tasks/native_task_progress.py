"""Post-episode partial credit from read-only native predicates."""


class NativeTaskProgress:
    def _progress_rows(self, env_idx, succeeded):
        rows = []
        for label, points, passed in self.progress_conditions(env_idx):
            rows.append({"label": label, "points": points, "met": bool(passed)})
        rows.append({"label": "Full native success", "points": 100, "met": succeeded})
        return rows

    def custom_episode_score(self, env_idx, succeeded):
        rows = self._progress_rows(env_idx, succeeded)
        return max((r["points"] for r in rows if r["met"]), default=0) / 100

    def custom_progress_report(self, env_idx, score):
        rows = self._progress_rows(env_idx, score == 1.0)
        return {
            "credited_milestones": [{"label": r["label"], "points": r["points"], "credited": r["met"]} for r in rows]
        }
