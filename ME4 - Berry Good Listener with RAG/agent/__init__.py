"""Berry Good Listener w/ RAG (ME4) agent package (lazy exports so stdlib/GUI can import agent.ipc)."""

__all__ = ["FullDuplexVoiceAgent"]


def __getattr__(name: str):
    if name == "FullDuplexVoiceAgent":
        from .pipeline import FullDuplexVoiceAgent
        return FullDuplexVoiceAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
