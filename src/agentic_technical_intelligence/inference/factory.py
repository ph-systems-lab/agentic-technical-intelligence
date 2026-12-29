"""Creation of the deployment's configured inference provider."""

from agentic_technical_intelligence.inference.config import InferenceSettings, ProviderName
from agentic_technical_intelligence.inference.openai_compatible import OpenAICompatibleProvider
from agentic_technical_intelligence.inference.provider import InferenceProvider


def create_inference_provider(settings: InferenceSettings) -> InferenceProvider:
    """Return the inference provider the settings configure.

    Every supported provider currently serves an OpenAI-compatible API, so all
    use the same adapter; callers depend only on ``InferenceProvider``, so a
    provider with another API can be added here without changing them.

    Args:
        settings: The deployment's inference settings, usually from
            ``get_inference_settings``.

    Returns:
        The configured provider.
    """
    return OpenAICompatibleProvider(settings)


def configured_inference(provider: InferenceProvider) -> tuple[ProviderName, str] | None:
    """Return the provider name and model a provider was configured with.

    This is the configured model, which the provider is asked for; the model
    a provider actually serves is reported with each result.

    Args:
        provider: A provider, usually from ``create_inference_provider``.

    Returns:
        The configured provider name and model, or ``None`` if the provider
        was not created from inference settings, such as a test double.
    """
    if isinstance(provider, OpenAICompatibleProvider):
        return provider.settings.provider, provider.settings.model
    return None
