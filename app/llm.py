"""Shared configuration for Gemini-backed workflow nodes."""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def get_gemini_api_key() -> str:
    """Return the configured Gemini key or raise an explicit configuration error."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY in the environment")
    return api_key


def get_gemini_chat_model() -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model using the key supplied by the environment."""
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        google_api_key=get_gemini_api_key(),
        temperature=0,
    )
