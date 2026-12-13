"""Deterministic HR tools grouped by policy domain."""

from hr_assist_lg_proj.tools.expenses import (
    calculate_travel_daily_allowance,
    validate_reimbursement_claim,
)
from hr_assist_lg_proj.tools.leave import (
    calculate_earned_leave_accrual,
    validate_leave_request,
)
from hr_assist_lg_proj.tools.benefits import calculate_remote_work_allowance
from hr_assist_lg_proj.tools.payroll import (
    calculate_probation_end,
    check_payroll_deadline,
)

HR_TOOLS = [
    validate_leave_request,
    calculate_earned_leave_accrual,
    calculate_probation_end,
    check_payroll_deadline,
    validate_reimbursement_claim,
    calculate_remote_work_allowance,
    calculate_travel_daily_allowance,
]

__all__ = ["HR_TOOLS"]
