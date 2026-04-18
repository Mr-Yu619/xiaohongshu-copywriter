import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "chat.db")


@contextmanager
def get_connection():
    """获取数据库连接，用 with 确保异常时也能关闭"""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """初始化数据库表"""
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                msg_type TEXT NOT NULL DEFAULT 'chat' CHECK(msg_type IN ('chat', 'pipeline', 'feedback')),
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );
        """)


def create_session() -> int:
    """创建新会话，返回session_id"""
    with get_connection() as conn:
        cursor = conn.execute("INSERT INTO sessions DEFAULT VALUES")
        return cursor.lastrowid


def save_message(session_id: int, role: str, content: str, msg_type: str = "chat"):
    """保存一条消息"""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, msg_type) VALUES (?, ?, ?, ?)",
            (session_id, role, content, msg_type),
        )


def get_session_messages(session_id: int, limit: int = 50) -> list[dict]:
    """获取会话的消息历史，按时间正序"""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT role, content, msg_type FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"], "type": r["msg_type"]} for r in reversed(rows)]


def get_recent_sessions(limit: int = 10) -> list[dict]:
    """获取最近的会话列表"""
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT s.id, s.created_at,
                   COUNT(m.id) as msg_count
            FROM sessions s
            LEFT JOIN messages m ON m.session_id = s.id
            GROUP BY s.id
            ORDER BY s.id DESC
            LIMIT ?
        """, (limit,)).fetchall()
    return [{"id": r["id"], "created_at": r["created_at"], "msg_count": r["msg_count"]} for r in rows]
