"""Demo account authentication for the FastAPI interface."""

import hmac
from dataclasses import dataclass
from typing import Literal

from hr_assist_lg_proj.config.settings import (
    ADMIN_PASSWORD,
    ADMIN_USERNAME,
    USER_PASSWORD,
    USER_USERNAME,
)

Role = Literal["admin", "user"]


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    role: Role


_ACCOUNTS: tuple[tuple[str, str, Role], ...] = (
    (ADMIN_USERNAME, ADMIN_PASSWORD, "admin"),
    (USER_USERNAME, USER_PASSWORD, "user"),
)


def validate_account_configuration() -> None:
    """Reject missing credentials or usernames that make roles ambiguous."""
    if not ADMIN_USERNAME or not ADMIN_PASSWORD or not USER_USERNAME or not USER_PASSWORD:
        raise ValueError("Admin and user usernames/passwords must be non-empty.")
    if ADMIN_USERNAME == USER_USERNAME:
        raise ValueError("ADMIN_USERNAME and USER_USERNAME must be different.")


def authenticate(username: str, password: str) -> AuthenticatedUser | None:
    """Return the matching demo account without exposing which field failed."""
    username_bytes = username.encode("utf-8")
    password_bytes = password.encode("utf-8")
    for expected_username, expected_password, role in _ACCOUNTS:
        username_matches = hmac.compare_digest(
            username_bytes,
            expected_username.encode("utf-8"),
        )
        password_matches = hmac.compare_digest(
            password_bytes,
            expected_password.encode("utf-8"),
        )
        if username_matches & password_matches:
            return AuthenticatedUser(username=expected_username, role=role)
    return None
