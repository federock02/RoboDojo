from env.environment.task_env import TaskEnv

from .grounding_common import GroundingCommon


class grounding_missing_reference(GroundingCommon, TaskEnv):
    task_id = "grounding_missing_reference"
