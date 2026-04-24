"""Long-term Memory: Redis-based user profile storage with TTL."""

import json
import logging
import warnings
from typing import Optional
from datetime import datetime, timedelta

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    warnings.warn("Redis not installed. Using in-memory fallback.")

logger = logging.getLogger(__name__)


class LongTermMemory:
    """
    Long-term memory using Redis for persistent user profile storage.
    Stores user preferences, facts, and profile information.
    Survives across sessions with configurable TTL.
    """

    DEFAULT_TTL_DAYS = 30
    KEY_PREFIX = "user:{user_id}:pref:{key}"
    KEYS_LIST_KEY = "user:{user_id}:keys"

    def __init__(self, user_id: str, redis_url: str = "redis://localhost:6379"):
        """
        Initialize long-term memory.

        Args:
            user_id: Unique user identifier
            redis_url: Redis connection URL
        """
        self.user_id = user_id
        self.redis_url = redis_url
        self._redis: Optional[redis.Redis] = None
        self._in_memory_fallback: dict = {}
        self._keys_set: set = set()

        if REDIS_AVAILABLE:
            try:
                self._redis = redis.from_url(redis_url, decode_responses=True)
                self._redis.ping()
                logger.info(f"Connected to Redis at {redis_url}")
            except Exception as e:
                logger.warning(f"Redis connection failed: {e}. Using in-memory fallback.")
                self._redis = None
        else:
            logger.warning("Redis not available. Using in-memory fallback.")

    def _make_key(self, key: str) -> str:
        """Generate Redis6379 key for user preference."""
        return self.KEY_PREFIX.format(user_id=self.user_id, key=key)

    def _make_keys_list_key(self) -> str:
        """Generate key for the set of all keys for this user."""
        return self.KEYS_LIST_KEY.format(user_id=self.user_id)

    def set(self, key: str, value: str, ttl_days: int = DEFAULT_TTL_DAYS) -> bool:
        """
        Store a user preference/fact.

        Args:
            key: Preference key (e.g., 'language', 'allergy')
            value: Preference value
            ttl_days: Time-to-live in days (default 30)

        Returns:
            True if successful
        """
        redis_key = self._make_key(key)
        ttl_seconds = ttl_days * 24 * 60 * 60

        if self._redis:
            try:
                self._redis.set(redis_key, value, ex=ttl_seconds)
                self._redis.sadd(self._make_keys_list_key(), key)
                logger.debug(f"Stored {key}={value} with TTL {ttl_days} days")
                return True
            except Exception as e:
                logger.error(f"Redis SET error: {e}")

        # Fallback to in-memory
        self._in_memory_fallback[redis_key] = {
            "value": value,
            "expires": datetime.now() + timedelta(days=ttl_days)
        }
        self._keys_set.add(key)
        return True

    def get(self, key: str) -> Optional[str]:
        """
        Retrieve a user preference/fact.

        Args:
            key: Preference key

        Returns:
            Value or None if not found
        """
        redis_key = self._make_key(key)

        if self._redis:
            try:
                value = self._redis.get(redis_key)
                return value
            except Exception as e:
                logger.error(f"Redis GET error: {e}")

        # Fallback to in-memory
        if redis_key in self._in_memory_fallback:
            entry = self._in_memory_fallback[redis_key]
            if datetime.now() < entry["expires"]:
                return entry["value"]
            else:
                del self._in_memory_fallback[redis_key]
        return None

    def get_all(self) -> dict:
        """
        Get all user preferences.

        Returns:
            Dict of all key-value pairs
        """
        result = {}

        if self._redis:
            try:
                keys = self._redis.smembers(self._make_keys_list_key())
                for key in keys:
                    redis_key = self._make_key(key)
                    value = self._redis.get(redis_key)
                    if value:
                        result[key] = value
                return result
            except Exception as e:
                logger.error(f"Redis GET_ALL error: {e}")

        # Fallback to in-memory
        for full_key, entry in self._in_memory_fallback.items():
            if datetime.now() < entry["expires"]:
                key = full_key.split(":pref:")[1] if ":pref:" in full_key else full_key
                result[key] = entry["value"]
        return result

    def delete(self, key: str) -> bool:
        """
        Delete a specific preference.

        Args:
            key: Preference key to delete

        Returns:
            True if deleted
        """
        redis_key = self._make_key(key)
        deleted = False

        if self._redis:
            try:
                self._redis.delete(redis_key)
                self._redis.srem(self._make_keys_list_key(), key)
                deleted = True
            except Exception as e:
                logger.error(f"Redis DELETE error: {e}")

        if redis_key in self._in_memory_fallback:
            del self._in_memory_fallback[redis_key]
            self._keys_set.discard(key)
            deleted = True

        return deleted

    def delete_all(self) -> bool:
        """
        Delete all user data (Right to be Forgotten).

        Returns:
            True if successful
        """
        if self._redis:
            try:
                # Get all keys for this user
                keys = self._redis.smembers(self._make_keys_list_key())
                for key in keys:
                    redis_key = self._make_key(key)
                    self._redis.delete(redis_key)
                self._redis.delete(self._make_keys_list_key())
                logger.info(f"Deleted all data for user {self.user_id}")
            except Exception as e:
                logger.error(f"Redis DELETE_ALL error: {e}")
                return False

        # Clear in-memory fallback
        keys_to_delete = [k for k in self._in_memory_fallback.keys()
                         if f"user:{self.user_id}:" in k]
        for key in keys_to_delete:
            del self._in_memory_fallback[key]
        self._keys_set.clear()

        logger.info(f"Cleared in-memory data for user {self.user_id}")
        return True

    def update(self, key: str, value: str, ttl_days: int = DEFAULT_TTL_DAYS) -> bool:
        """
        Update a preference (alias for set with conflict handling).
        New value replaces old value completely.

        Args:
            key: Preference key
            value: New value
            ttl_days: TTL in days

        Returns:
            True if successful
        """
        return self.set(key, value, ttl_days)

    def to_context_string(self) -> str:
        """Convert preferences to context string for prompt injection."""
        prefs = self.get_all()
        if not prefs:
            return "No stored user preferences."

        lines = ["User Profile:"]
        for key, value in prefs.items():
            lines.append(f"  - {key}: {value}")
        return "\n".join(lines)
