"""Demo Mode configuration read from the environment.

Demo Mode is disabled unless ``DEMO_MODE_ENABLED`` is true, and it can be enabled
only while ``APP_ENVIRONMENT`` is ``development``. ``APP_ENVIRONMENT`` defaults to
``production``, so a deployment cannot enable Demo Mode by setting the flag alone.
"""

import logging
import os
from dataclasses import dataclass
from functools import cache

from agentic_technical_intelligence.environment import (
    APP_ENVIRONMENT_ENV_VAR,
    AppEnvironment,
    get_app_environment,
)

logger = logging.getLogger(__name__)

DEMO_MODE_ENABLED_ENV_VAR = "DEMO_MODE_ENABLED"

_TRUE_VALUES = {"true", "1", "yes"}
_FALSE_VALUES = {"false", "0", "no"}


@dataclass(frozen=True)
class DemoSettings:
    """Demo Mode settings.

    Attributes:
        enabled: Whether demo operators may use Demo Mode.
    """

    enabled: bool = False


def _parse_enabled(raw: str) -> bool:
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{DEMO_MODE_ENABLED_ENV_VAR} must be true or false, got {raw!r}.")


@cache
def get_demo_settings() -> DemoSettings:
    """Return the Demo Mode settings configured in the environment.

    ``DEMO_MODE_ENABLED`` defaults to false.

    Returns:
        The Demo Mode settings.

    Raises:
        ValueError: If ``DEMO_MODE_ENABLED`` is not a boolean, or is true while
            ``APP_ENVIRONMENT`` is not ``development``, including when it is unset
            or invalid.
    """
    raw = os.environ.get(DEMO_MODE_ENABLED_ENV_VAR, "")
    if not raw.strip() or not _parse_enabled(raw):
        return DemoSettings(enabled=False)
    environment = get_app_environment()
    if environment is not AppEnvironment.DEVELOPMENT:
        raise ValueError(
            f"{DEMO_MODE_ENABLED_ENV_VAR} is for local development and demos only and requires "
            f"{APP_ENVIRONMENT_ENV_VAR}=development, got {environment.value}."
        )
    logger.warning(
        "Demo Mode is enabled: demo operators can run demonstrations. This is for local demos "
        "only; never enable it in production."
    )
    return DemoSettings(enabled=True)
