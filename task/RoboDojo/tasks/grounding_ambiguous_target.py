from env.environment.task_env import TaskEnv

from .grounding_common import GroundingCommon


class grounding_ambiguous_target(GroundingCommon, TaskEnv):
    task_id = "grounding_ambiguous_target"
