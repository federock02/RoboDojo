from .plug_in_charger import plug_in_charger
from .recovery_common import RecoveryCommon


class recover_insertion_shift(RecoveryCommon, plug_in_charger):
    recovery_kind = "insertion"
    public_goal = "Plug the charger into the power strip and return both arms home."
