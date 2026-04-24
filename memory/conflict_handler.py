"""Conflict Handler: Handles profile updates with conflict resolution."""

import logging
import re
from typing import Optional
from .long_term import LongTermMemory

logger = logging.getLogger(__name__)


class ConflictHandler:
    """
    Handles conflicts when updating user profile facts.

    Conflict resolution strategy:
    1. New information overrides old information
    2. Detect contradictory statements (e.g., "allergic to X" vs "allergic to Y")
    3. Track correction patterns ("nhầm", "sửa lại", "actually")
    """

    # Keywords indicating correction/clarification
    CORRECTION_PATTERNS = [
        r"\bnhầm\b",           # mistake/correction
        r"\bsửa lại\b",        # correct
        r"\bsửa thành\b",      # correct to
        r"\bthực ra\b",        # actually
        r"\bthực sự\b",        # really
        r"\bchính xác\b",      # exactly
        r"\bđúng là\b",        # exactly is
        r"\bđổi ý\b",          # change mind
        r"\bthay vì\b",        # instead of
        r"\bthay thế\b",       # replace
        r"\bchuyển sang\b",    # switch to
        r"\brather\b",
        r"\bactually\b",
        r"\bcorrection\b",
        r"\bI meant\b",
        r"\bI mean\b",
    ]

    # Allergy-related keywords (common conflict scenario)
    ALLERGY_KEYWORDS = [
        "dị ứng", "allergy", "allergic", "dị ứng với",
        "không ăn được", "không ăn", "không dùng được"
    ]

    def __init__(self, long_term_memory: LongTermMemory):
        """
        Initialize conflict handler.

        Args:
            long_term_memory: Long-term memory instance
        """
        self.long_term = long_term_memory

    def is_correction(self, text: str) -> bool:
        """
        Check if text indicates a correction/clarification.

        Args:
            text: Text to analyze

        Returns:
            True if text indicates correction
        """
        text_lower = text.lower()
        for pattern in self.CORRECTION_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return True
        return False

    def extract_correction(self, text: str) -> Optional[tuple[str, str]]:
        """
        Extract correction from text.

        Args:
            text: Text containing correction

        Returns:
            Tuple of (old_value, new_value) if found
        """
        text_lower = text.lower()

        # Pattern: "A nhầm B" (A mistake B) - Vietnamese
        pattern = r"(.+?)\s*(?:nhầm|sửa thành|thành)\s*(.+?)(?:\.|!|$|,)"
        match = re.search(pattern, text_lower, re.IGNORECASE)
        if match:
            return (match.group(1).strip(), match.group(2).strip())

        # Pattern: "actually X" / "actually X not Y"
        actually_pattern = r"actually\s+(?:it is|it's|i am|i'm)?\s*(.+?)(?:\.|!|$)"
        match = re.search(actually_pattern, text_lower, re.IGNORECASE)
        if match:
            return (None, match.group(1).strip())

        return None

    def handle_conflict(
        self,
        key: str,
        new_value: str,
        context: Optional[str] = None
    ) -> tuple[str, bool]:
        """
        Handle conflict when updating a profile fact.

        Args:
            key: Profile key (e.g., "allergy", "preference")
            new_value: New value to potentially store
            context: Optional context for the update

        Returns:
            Tuple of (final_value, was_conflict_resolved)
        """
        # Get current value
        current_value = self.long_term.get(key)

        if current_value is None:
            # No existing value, just use new value
            return (new_value, False)

        # Check if this is a correction
        if context and self.is_correction(context):
            correction = self.extract_correction(context)
            if correction:
                # This is explicitly a correction, use new value
                logger.info(f"Correction detected for {key}: {current_value} -> {new_value}")
                return (new_value, True)

        # Check if values are similar (synonym handling)
        if self._values_similar(current_value, new_value):
            # Values are similar enough, keep existing
            return (current_value, False)

        # Default: new value overrides old (user's latest statement wins)
        logger.info(f"Conflict resolution for {key}: '{current_value}' -> '{new_value}' (new wins)")
        return (new_value, True)

    def _values_similar(self, val1: str, val2: str) -> bool:
        """Check if two values are similar (case-insensitive, trimmed)."""
        return val1.lower().strip() == val2.lower().strip()

    def update_with_conflict_handling(
        self,
        key: str,
        value: str,
        context: Optional[str] = None,
        ttl_days: int = 30
    ) -> tuple[bool, bool]:
        """
        Update profile with conflict handling.

        Args:
            key: Profile key
            value: Value to set
            context: Optional context for conflict detection
            ttl_days: TTL in days

        Returns:
            Tuple of (success, was_conflict_resolved)
        """
        try:
            final_value, conflict_resolved = self.handle_conflict(key, value, context)
            self.long_term.set(key, final_value, ttl_days)
            logger.info(f"Updated {key}={final_value} (conflict: {conflict_resolved})")
            return (True, conflict_resolved)
        except Exception as e:
            logger.error(f"Failed to update {key}: {e}")
            return (False, False)

    def extract_allergy_update(self, text: str) -> Optional[str]:
        """
        Extract allergy information from text.

        Args:
            text: Text potentially containing allergy info

        Returns:
            Extracted allergy value or None
        """
        text_lower = text.lower()

        # Pattern: "dị ứng X" / "allergic to X"
        allergy_pattern = r"(?:dị ứng|allergic to|allergy to)\s+(.+?)(?:\.|!|$|,)"
        match = re.search(allergy_pattern, text_lower, re.IGNORECASE)
        if match:
            return match.group(1).strip()

        return None

    def extract_preference_update(self, text: str) -> Optional[tuple[str, str]]:
        """
        Extract preference update from text.

        Args:
            text: Text potentially containing preference

        Returns:
            Tuple of (category, value) or None
        """
        text_lower = text.lower()

        # Pattern: "thích X" / "like X"
        like_pattern = r"(?:thích|prefer|favorite|like)\s+(.+?)(?:\.|!|$|,)"
        match = re.search(like_pattern, text_lower, re.IGNORECASE)
        if match:
            return ("preference", match.group(1).strip())

        # Pattern: "không thích X" / "dislike X"
        dislike_pattern = r"(?:không thích|dislike|hate|ghét)\s+(.+?)(?:\.|!|$|,)"
        match = re.search(dislike_pattern, text_lower, re.IGNORECASE)
        if match:
            return ("dislike", match.group(1).strip())

        return None
