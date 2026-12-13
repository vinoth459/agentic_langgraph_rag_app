"""Employee benefit calculation tools."""

from langchain_core.tools import tool


@tool
def calculate_remote_work_allowance(work_model: str) -> dict:
    """Return the monthly internet allowance for a specific work model.

    Use for questions like "Calculate my remote-first allowance" or "What
    allowance do I get on hybrid?". The handbook rates are Rs.1,500/month for
    hybrid and Rs.2,500/month for remote-first.
    """
    model = work_model.lower().strip().replace("_", "-").replace(" ", "-")
    allowances = {"hybrid": 1500, "remote-first": 2500}

    if model not in allowances:
        return {
            "valid": False,
            "reason": "Unsupported work model. Supported models: hybrid, remote-first.",
            "policy_reference": "Chapter 18.3",
        }

    return {
        "valid": True,
        "work_model": model,
        "internet_allowance_per_month": allowances[model],
        "currency": "INR",
        "policy_reference": "Chapter 18.3",
    }
