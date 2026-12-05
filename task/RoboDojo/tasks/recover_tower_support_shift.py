from .build_tower import build_tower
from .recovery_common import RecoveryCommon


class recover_tower_support_shift(RecoveryCommon, build_tower):
    recovery_kind = "support"
    public_goal = "Build a complete stable tower with the wooden blocks and boards and return both arms home."
