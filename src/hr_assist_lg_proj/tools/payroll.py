"""Probation and payroll-calendar tools."""

from datetime import datetime, timedelta

from langchain_core.tools import tool


@tool
def calculate_probation_end(joining_date: str, probation_days: int = 90) -> dict:
    """Calculate probation end from a joining date (YYYY-MM-DD).

    Standard probation is 90 calendar days; Manager and above roles have 180
    days. Use the appointment letter if it specifies another duration.

    probation_days: 90 for standard roles or 180 for Manager and above.
    """
    try:
        start = datetime.strptime(joining_date.strip(), "%Y-%m-%d")
    except ValueError:
        return {
            "valid": False,
            "reason": "joining_date must be in YYYY-MM-DD format.",
            "policy_reference": "Chapter 4.5",
        }

    if probation_days not in {90, 180}:
        return {
            "valid": False,
            "reason": "probation_days must be 90 or 180 based on the appointment terms.",
            "policy_reference": "Chapter 4.5",
        }

    end = start + timedelta(days=probation_days)
    note = (
        "Leadership roles (Manager and above) have 180 calendar days. "
        "The appointment letter governs if it specifies another duration."
        if probation_days == 180
        else "Standard probation is 90 calendar days. Manager and above roles "
        "have 180 days; check your appointment letter for the applicable term."
    )
    return {
        "valid": True,
        "joining_date": start.strftime("%Y-%m-%d"),
        "probation_days": probation_days,
        "probation_end_date": end.strftime("%Y-%m-%d"),
        "note": note,
        "policy_reference": "Chapter 4.5",
    }


@tool
def check_payroll_deadline(date: str) -> dict:
    """Report payroll dates for a reference date (YYYY-MM-DD).

    Handbook cycle: attendance runs from the 21st through the 20th, payroll
    inputs close on the 20th, salary is credited on the month's last working
    day before 6 PM IST, and payslips are published by the 1st.
    """
    try:
        payroll_date = datetime.strptime(date.strip(), "%Y-%m-%d")
    except ValueError:
        return {
            "valid": False,
            "reason": "date must be in YYYY-MM-DD format.",
            "policy_reference": "Chapter 8.1",
        }

    if payroll_date.month == 12:
        first_next_month = datetime(payroll_date.year + 1, 1, 1)
    else:
        first_next_month = datetime(payroll_date.year, payroll_date.month + 1, 1)
    last_calendar_day = first_next_month - timedelta(days=1)

    return {
        "valid": True,
        "date": payroll_date.strftime("%Y-%m-%d"),
        "attendance_period": "21st to 20th",
        "payroll_cutoff": payroll_date.replace(day=20).strftime("%Y-%m-%d"),
        "payroll_inputs_status": (
            "Open — inputs accepted until the 20th."
            if payroll_date.day <= 20
            else "Closed — the 20th cut-off has passed; inputs move to the next cycle."
        ),
        "salary_credit_date": last_calendar_day.strftime("%Y-%m-%d")
        + " (last working day before 6 PM IST; preceding working day if it is a bank holiday)",
        "payslip_by": first_next_month.strftime("%Y-%m-%d"),
        "policy_reference": "Chapter 8.1",
    }
