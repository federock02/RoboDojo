from .basket_transport_partial import basket_transport_partial
from .recovery_common import RecoveryCommon


class recover_payload_loss(RecoveryCommon, basket_transport_partial):
    recovery_kind = "payload"
    public_goal = "Move the basket to its target with all original payloads inside and return both arms home."
