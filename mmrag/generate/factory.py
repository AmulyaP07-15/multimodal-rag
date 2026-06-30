"""One place to construct a generator by provider name, so every script picks
between Groq (text, free), Gemini (vision, free tier), and Anthropic (vision)
the same way. Adding a provider is one branch here, nothing else changes.
"""
from ..obs.trace import NoopTracer


def make_generator(provider="groq", model=None, tracer=None):
    tracer = tracer or NoopTracer()
    if provider == "groq":
        from .groq_llm import GroqGenerator
        return GroqGenerator(model=model or "llama-3.3-70b-versatile", tracer=tracer)
    if provider == "gemini":
        from .gemini_vlm import GeminiVLM
        return GeminiVLM(model=model or "gemini-2.0-flash", tracer=tracer)
    if provider == "anthropic":
        from .api_vlm import AnthropicVLM
        return AnthropicVLM(model=model or "claude-sonnet-4-6", tracer=tracer)
    raise ValueError(f"unknown provider: {provider}")
