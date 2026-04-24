"""Short-term Memory: Conversation Buffer with sliding window."""

from collections import deque
from typing import Optional


class ShortTermMemory:
    """
    Short-term memory using in-memory conversation buffer.
    Stores recent conversation history with max message limit.
    Lost when process ends (as expected for short-term memory).
    """

    def __init__(self, max_messages: int = 20):
        """
        Initialize short-term memory.

        Args:
            max_messages: Maximum messages to keep in buffer (default 20)
        """
        self.max_messages = max_messages
        self._buffer: deque[dict] = deque(maxlen=max_messages)

    def add(self, role: str, content: str) -> None:
        """
        Add a message to the buffer.

        Args:
            role: 'user' or 'assistant'
            content: Message content
        """
        self._buffer.append({"role": role, "content": content})

    def get(self, k: Optional[int] = None) -> list[dict]:
        """
        Get k most recent messages.

        Args:
            k: Number of messages (default: all)

        Returns:
            List of message dicts
        """
        if k is None or k >= len(self._buffer):
            return list(self._buffer)
        return list(self._buffer)[-k:]

    def get_all(self) -> list[dict]:
        """Get all messages in buffer."""
        return list(self._buffer)

    def clear(self) -> None:
        """Clear all messages from buffer."""
        self._buffer.clear()

    def __len__(self) -> int:
        """Return number of messages in buffer."""
        return len(self._buffer)

    def to_context_string(self) -> str:
        """Convert buffer to context string for prompt injection."""
        if not self._buffer:
            return "No recent conversation history."

        lines = []
        for msg in self._buffer:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)
