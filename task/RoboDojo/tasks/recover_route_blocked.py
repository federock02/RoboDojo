from .basket_transport_empty import basket_transport_empty
from .recovery_common import RecoveryCommon


class recover_route_blocked(RecoveryCommon, basket_transport_empty):
    recovery_kind = "route"
    public_goal = "Transport the basket along the tabletop into the target zone, navigating around any barriers, then return both arms home."
