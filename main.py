"""Main entry point for the multi-memory agent."""

import os
import logging
from dotenv import load_dotenv

from agent import MultiMemoryAgent
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from memory.episodic import EpisodicMemory
from memory.semantic import SemanticMemory
from memory.router import MemoryRouter
from memory.manager import MemoryManager

# Load environment variables
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def delete_all_user_data(user_id: str, config: dict) -> bool:
    """
    Right to be Forgotten — GDPR compliant deletion.
    Delete all memory data for a user across all backends.

    Args:
        user_id: User ID to delete
        config: Configuration dict with paths and URLs

    Returns:
        True if all deletions successful
    """
    all_deleted = True

    # 1. Delete from Long-term memory (Redis)
    try:
        long_term = LongTermMemory(
            user_id=user_id,
            redis_url=config.get("redis_url", "redis://localhost:6379")
        )
        long_term.delete_all()
        logger.info(f"Deleted long-term memory for {user_id}")
    except Exception as e:
        logger.error(f"Failed to delete long-term memory: {e}")
        all_deleted = False

    # 2. Delete from Episodic memory (JSON)
    try:
        episodic = EpisodicMemory(
            filepath=config.get("episodic_filepath", "data/episodic_log.json"),
            user_id=user_id
        )
        episodic.delete_all()
        logger.info(f"Deleted episodic memory for {user_id}")
    except Exception as e:
        logger.error(f"Failed to delete episodic memory: {e}")
        all_deleted = False

    # 3. Delete from Semantic memory (ChromaDB)
    try:
        semantic = SemanticMemory(
            collection_name=config.get("chroma_collection", "lab17"),
            user_id=user_id,
            persist_dir=config.get("chroma_persist_dir", "./chroma_db")
        )
        semantic.delete_all()
        logger.info(f"Deleted semantic memory for {user_id}")
    except Exception as e:
        logger.error(f"Failed to delete semantic memory: {e}")
        all_deleted = False

    # 4. Short-term memory is in-memory, auto-deleted on process exit
    logger.info(f"Short-term memory for {user_id} will be auto-deleted on exit")

    if all_deleted:
        print(f"✅ Đã xóa toàn bộ data của {user_id}")
    else:
        print(f"⚠️ Có lỗi khi xóa data của {user_id}")

    return all_deleted


def interactive_chat(user_id: str = "default_user"):
    """
    Run interactive chat session.

    Args:
        user_id: User identifier
    """
    config = {
        "redis_url": os.getenv("REDIS_URL", "redis://localhost:6379"),
        "episodic_filepath": "data/episodic_log.json",
        "chroma_collection": "lab17",
        "chroma_persist_dir": "./chroma_db"
    }

    agent = MultiMemoryAgent(
        user_id=user_id,
        token_budget=2000,
        model_name=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
        episodic_filepath=config["episodic_filepath"],
        chroma_persist_dir=config["chroma_persist_dir"],
        redis_url=config["redis_url"]
    )

    print(f"🤖 Chat started with user: {user_id}")
    print("Commands: /quit, /clear, /delete-data, /help")
    print("-" * 50)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.lower() in ["/quit", "/exit"]:
            print("Goodbye!")
            break
        elif user_input.lower() == "/clear":
            agent.clear_memory()
            print("Memory cleared.")
            continue
        elif user_input.lower() == "/delete-data":
            delete_all_user_data(user_id, config)
            continue
        elif user_input.lower() == "/help":
            print("""
Commands:
  /quit or /exit  - Exit the chat
  /clear          - Clear short-term memory
  /delete-data    - Delete all user data (GDPR)
  /help           - Show this help
""")
            continue

        # Get response
        try:
            response = agent.chat(user_input)
            print(f"\nAssistant: {response}")
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multi-memory AI Agent")
    parser.add_argument(
        "--user-id",
        type=str,
        default="default_user",
        help="User ID for the session"
    )
    parser.add_argument(
        "--delete-data",
        type=str,
        help="Delete all data for a user ID (GDPR)"
    )

    args = parser.parse_args()

    if args.delete_data:
        config = {
            "redis_url": os.getenv("REDIS_URL", "redis://localhost:6379"),
            "episodic_filepath": "data/episodic_log.json",
            "chroma_collection": "lab17",
            "chroma_persist_dir": "./chroma_db"
        }
        delete_all_user_data(args.delete_data, config)
    else:
        interactive_chat(args.user_id)
