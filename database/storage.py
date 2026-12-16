import sqlite3
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from config import settings


def get_sqlite_checkpointer(db_path: str | None = None) -> tuple[SqliteSaver, sqlite3.Connection]:
    target_path = Path(db_path or settings.sqlite_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return checkpointer, conn