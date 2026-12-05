from .incline_transport import incline_transport
from .recovery_common import RecoveryCommon


class recover_incline_slip(RecoveryCommon, incline_transport):
    recovery_kind = "slip"
    public_goal = "Move the cube uphill into the green target area and return both arms home."
