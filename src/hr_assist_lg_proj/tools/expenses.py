"""Travel reimbursement and daily allowance tools."""

from langchain_core.tools import tool


@tool
def validate_reimbursement_claim(
    days_since_return: int,
    amount: float,
    has_approved_travel_request: bool,
    has_required_documents: bool,
) -> dict:
    """Check a specific travel reimbursement claim against Chapter 17.4.

    The employee must have an approved travel request. Claims should be filed
    within 15 days; claims older than 45 days need Finance Head approval and
    may be declined. Bills above Rs.500 require legible scans. Manager
    approval normally takes 3 working days; claims above Rs.50,000 are settled
    within 10 working days.
    """
    if amount <= 0:
        return {
            "valid": False,
            "reason": "Claim amount must be greater than 0.",
            "next_step": "Enter the actual claim amount.",
            "policy_reference": "Chapter 17.4",
        }

    if days_since_return < 0:
        return {
            "valid": False,
            "reason": "Days since return cannot be negative.",
            "next_step": "Enter the actual number of days since returning from travel.",
            "policy_reference": "Chapter 17.4",
        }

    if not has_approved_travel_request:
        return {
            "valid": False,
            "reason": "An approved travel request is required before claiming.",
            "next_step": "Raise a travel request in the HRMS and get manager approval first.",
            "policy_reference": "Chapter 17.1 / 17.4",
        }

    if amount > 500 and not has_required_documents:
        return {
            "valid": False,
            "reason": "Bills above Rs.500 require legible scans.",
            "next_step": "Attach legible scans of every bill above Rs.500, plus the approved travel request.",
            "policy_reference": "Chapter 17.4",
        }

    if days_since_return > 45:
        return {
            "valid": None,
            "reason": "Claims older than 45 days need Finance Head approval and may be declined.",
            "next_step": "Request Finance Head approval before submitting the claim.",
            "policy_reference": "Chapter 17.4",
        }

    if days_since_return > 15:
        return {
            "valid": None,
            "reason": (
                "The handbook does not explicitly define the approval status for a claim "
                "submitted 16-45 days after returning. It only states that claims should be "
                "submitted within 15 days and claims older than 45 days need Finance Head approval."
            ),
            "next_step": "Please confirm with HR/Finance.",
            "policy_reference": "Chapter 17.4",
        }

    settlement = (
        "Finance settles within 10 working days (claim above Rs.50,000)."
        if amount > 50000
        else "Finance settles with the next payroll cycle."
    )
    return {
        "valid": True,
        "reason": "Claim is within the 15-day window and has the required approvals.",
        "next_step": "Manager approves within 3 working days. " + settlement,
        "policy_reference": "Chapter 17.4",
    }


@tool
def calculate_travel_daily_allowance(location_type: str, grade: int) -> dict:
    """Calculate the Chapter 17.3 daily travel allowance.

    location_type: metro, other_india, asia_middle_east, or europe_americas.
    grade: Employee grade from 1 to 5.
    """
    location = location_type.lower().strip()
    rates = {
        "metro": {"1-2": (1200, "INR"), "3": (1600, "INR"), "4-5": (2200, "INR")},
        "other_india": {"1-2": (900, "INR"), "3": (1200, "INR"), "4-5": (1600, "INR")},
        "asia_middle_east": {"1-2": (45, "USD"), "3": (60, "USD"), "4-5": (80, "USD")},
        "europe_americas": {"1-2": (65, "USD"), "3": (85, "USD"), "4-5": (110, "USD")},
    }

    if location not in rates:
        return {
            "valid": False,
            "reason": "Unsupported location. Use metro, other_india, "
            "asia_middle_east or europe_americas.",
            "policy_reference": "Chapter 17.3",
        }
    if grade not in (1, 2, 3, 4, 5):
        return {
            "valid": False,
            "reason": "Grade must be between 1 and 5.",
            "policy_reference": "Chapter 17.3",
        }

    band = "1-2" if grade in (1, 2) else "3" if grade == 3 else "4-5"
    amount, currency = rates[location][band]
    return {
        "valid": True,
        "location_type": location,
        "grade": grade,
        "daily_allowance": amount,
        "currency": currency,
        "policy_reference": "Chapter 17.3",
    }
