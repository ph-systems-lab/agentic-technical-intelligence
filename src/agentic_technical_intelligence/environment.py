"""The kind of environment the application runs in, read from the environment."""

import os
from enum import StrEnum
from functools import cache

APP_ENVIRONMENT_ENV_VAR = "APP_ENVIRONMENT"


class AppEnvironment(StrEnum):
    """Where the application runs.

    ``development`` covers local development and local demos. Everything else is
    ``production``, which is also the default, so features restricted to
    development stay off unless an environment opts in explicitly.
    """

    DEVELOPMENT = "development"
    PRODUCTION = "production"


@cache
def get_app_environment() -> AppEnvironment:
    """Return the environment configured in ``APP_ENVIRONMENT``.

    Returns:
        The configured environment, or ``production`` if it is unset or empty.

    Raises:
        ValueError: If ``APP_ENVIRONMENT`` is set to an unknown value.
    """
    raw = os.environ.get(APP_ENVIRONMENT_ENV_VAR, "")
    if not raw.strip():
        return AppEnvironment.PRODUCTION
    try:
        return AppEnvironment(raw.strip().lower())
    except ValueError:
        allowed = ", ".join(environment.value for environment in AppEnvironment)
        raise ValueError(
            f"{APP_ENVIRONMENT_ENV_VAR} must be one of {allowed}, got {raw!r}."
        ) from None
