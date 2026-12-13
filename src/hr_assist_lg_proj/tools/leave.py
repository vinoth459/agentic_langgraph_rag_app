"""Leave-policy validation and Earned Leave calculations."""

from langchain_core.tools import tool


@tool
def validate_leave_request(
    leave_type: str,
    days: int,
    is_on_probation: bool,
    advance_days: int,
    has_medical_certificate: bool | None = None,
    has_fitness_certificate: bool | None = None,
) -> dict:
    """Check whether a specific leave request is allowed or needs more information.

    Use for a particular request, such as "Can I take 4 days of casual leave
    in a row?" or "Can I take 5 days of EL during probation?". Do not use for
    general leave-policy questions.

    leave_type: EL (Earned), CL (Casual), or SL (Sick).
    days: Number of leave days requested.
    is_on_probation: Whether the employee is still on probation.
    advance_days: Notice given; 1-3 day EL requests use working days, while
        requests of 4 or more EL days use calendar days.
    has_medical_certificate: Whether a registered practitioner's certificate
        is available for sick leave of 3 or more consecutive days.
    has_fitness_certificate: Whether a fitness certificate is available after
        sick leave of 7 or more consecutive days.
    """
    leave_type = leave_type.upper().strip()

    if days <= 0:
        return {
            "valid": False,
            "reason": "Leave days must be greater than 0.",
            "policy_reference": "Chapter 7",
        }

    if leave_type not in {"EL", "CL", "SL"}:
        return {
            "valid": False,
            "reason": "Unsupported leave type. Use EL, CL or SL.",
            "policy_reference": "Chapter 7.1",
        }

    if leave_type == "EL":
        if is_on_probation:
            return {
                "valid": False,
                "reason": "Earned Leave accrues during probation but cannot be taken until confirmation.",
                "policy_reference": "Chapter 4.5 / Chapter 7.2",
            }
        if days <= 3 and advance_days < 7:
            return {
                "valid": False,
                "reason": "Earned Leave of 1-3 days needs at least 7 working days notice.",
                "policy_reference": "Chapter 7.2",
            }
        if days >= 4 and advance_days < 21:
            return {
                "valid": False,
                "reason": "Earned Leave of 4 or more days needs at least 21 days notice.",
                "policy_reference": "Chapter 7.2",
            }

    if leave_type == "CL" and days > 3:
        return {
            "valid": False,
            "reason": "Casual Leave cannot exceed 3 consecutive days.",
            "policy_reference": "Chapter 7.3",
        }

    if leave_type == "SL" and days >= 3 and has_medical_certificate is not True:
        return {
            "valid": None,
            "reason": "Sick Leave of 3 or more consecutive days requires a medical certificate from a registered practitioner.",
            "next_step": "Attach the medical certificate or confirm whether you have one.",
            "policy_reference": "Chapter 7.4",
        }

    if leave_type == "SL" and days >= 7 and has_fitness_certificate is not True:
        return {
            "valid": None,
            "reason": "A fitness certificate is required before returning after 7 or more days of Sick Leave.",
            "next_step": "Provide the fitness certificate before returning to work.",
            "policy_reference": "Chapter 7.4",
        }

    return {
        "valid": True,
        "reason": f"{leave_type} request for {days} day(s) is valid.",
        "policy_reference": "Chapter 7",
    }


@tool
def calculate_earned_leave_accrual(completed_months: int) -> dict:
    """Calculate Earned Leave accrued for completed months of service.

    Use for questions like "How much EL will I accrue after 6 months?" The
    handbook rate is 1.5 days per completed month.
    """
    if completed_months < 0:
        return {
            "valid": False,
            "reason": "Completed months cannot be negative.",
            "policy_reference": "Chapter 7.2",
        }

    accrual_rate = 1.5
    return {
        "valid": True,
        "completed_months": completed_months,
        "accrual_rate_per_month": accrual_rate,
        "earned_leave_days": completed_months * accrual_rate,
        "policy_reference": "Chapter 7.2",
    }
