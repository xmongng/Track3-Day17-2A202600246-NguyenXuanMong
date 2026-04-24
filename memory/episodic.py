"""Episodic Memory: JSON file-based episodic log storage."""

import json
import logging
import os
import uuid
from datetime import datetime
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class EpisodicMemory:
    """
    Episodic memory using JSON file storage.
    Records events/episodes with timestamps for later retrieval.
    """

    def __init__(self, filepath: str, user_id: str):
        """
        Initialize episodic memory.

        Args:
            filepath: Path to JSON file for storage
            user_id: Unique user identifier
        """
        self.filepath = filepath
        self.user_id = user_id
        self._ensure_file_exists()

    def _ensure_file_exists(self) -> None:
        """Ensure the JSON file exists with valid structure."""
        Path(self.filepath).parent.mkdir(parents=True, exist_ok=True)
        if not os.path.exists(self.filepath):
            with open(self.filepath, 'w') as f:
                json.dump([], f)

    def _read_episodes(self) -> list[dict]:
        """Read all episodes from file."""
        try:
            with open(self.filepath, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _write_episodes(self, episodes: list[dict]) -> None:
        """Write all episodes to file."""
        Path(self.filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(self.filepath, 'w') as f:
            json.dump(episodes, f, indent=2, default=str)

    def log(self, event: str, metadata: Optional[dict] = None) -> dict:
        """
        Log a new episode.

        Args:
            event: Event description
            metadata: Additional metadata dict

        Returns:
            The created episode dict
        """
        episode = {
            "id": str(uuid.uuid4()),
            "user_id": self.user_id,
            "timestamp": datetime.now().isoformat(),
            "event": event,
            "metadata": metadata or {}
        }

        episodes = self._read_episodes()
        episodes.append(episode)
        self._write_episodes(episodes)

        logger.debug(f"Logged episode: {event[:50]}...")
        return episode

    def get_recent(self, n: int = 5) -> list[dict]:
        """
        Get n most recent episodes for this user.

        Args:
            n: Number of episodes to retrieve

        Returns:
            List of episode dicts
        """
        episodes = self._read_episodes()
        user_episodes = [e for e in episodes if e.get("user_id") == self.user_id]
        user_episodes.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return user_episodes[:n]

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Search episodes by keyword matching.

        Args:
            query: Search query string
            top_k: Number of results to return

        Returns:
            List of matching episode dicts
        """
        episodes = self._read_episodes()
        user_episodes = [e for e in episodes if e.get("user_id") == self.user_id]

        query_lower = query.lower()
        scored = []

        for ep in user_episodes:
            score = 0
            event_text = ep.get("event", "").lower()
            metadata_text = json.dumps(ep.get("metadata", {})).lower()

            # Simple keyword matching
            if query_lower in event_text:
                score += 2
            if query_lower in metadata_text:
                score += 1

            # Also check for word overlap
            query_words = set(query_lower.split())
            event_words = set(event_text.split())
            overlap = len(query_words & event_words)
            score += overlap * 0.5

            if score > 0:
                scored.append((score, ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:top_k]]

    def delete_all(self, user_id: Optional[str] = None) -> bool:
        """
        Delete all episodes for a user (Right to be Forgotten).

        Args:
            user_id: User ID to delete (defaults to instance user_id)

        Returns:
            True if successful
        """
        target_user = user_id or self.user_id
        episodes = self._read_episodes()
        original_count = len(episodes)

        episodes = [e for e in episodes if e.get("user_id") != target_user]

        self._write_episodes(episodes)
        deleted_count = original_count - len(episodes)

        logger.info(f"Deleted {deleted_count} episodes for user {target_user}")
        return True

    def count(self) -> int:
        """Count total episodes for this user."""
        episodes = self._read_episodes()
        return len([e for e in episodes if e.get("user_id") == self.user_id])

    def to_context_string(self, n: int = 5) -> str:
        """
        Convert recent episodes to context string.

        Args:
            n: Number of recent episodes to include

        Returns:
            Formatted context string
        """
        recent = self.get_recent(n)
        if not recent:
            return "No past experiences recorded."

        lines = ["Past Experiences:"]
        for ep in recent:
            ts = ep.get("timestamp", "")[:19]  # ISO format without microseconds
            event = ep.get("event", "")
            lines.append(f"  [{ts}] {event}")

        return "\n".join(lines)
