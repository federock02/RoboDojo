from env.environment.task_env import TaskEnv

from .grounding_common import GroundingCommon


class grounding_conflicting_constraints(GroundingCommon, TaskEnv):
    task_id = "grounding_conflicting_constraints"
