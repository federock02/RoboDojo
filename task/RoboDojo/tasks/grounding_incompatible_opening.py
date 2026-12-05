from env.environment.task_env import TaskEnv

from .grounding_common import GroundingCommon


class grounding_incompatible_opening(GroundingCommon, TaskEnv):
    task_id = "grounding_incompatible_opening"
