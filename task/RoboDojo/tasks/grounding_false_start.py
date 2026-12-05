from env.environment.task_env import TaskEnv

from .grounding_common import GroundingCommon


class grounding_false_start(GroundingCommon, TaskEnv):
    task_id = "grounding_false_start"
