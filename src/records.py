import json
import sqlite3
from contextlib import closing

from pydantic import BaseModel

from src.data import RESULTS

DATABASE = RESULTS / "workbench.sqlite3"


def initialize():
    """以轻量 SQLite 索引保存任务、上传引用和真实调用记录。"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DATABASE)) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS records (
                kind TEXT NOT NULL,
                id TEXT NOT NULL,
                payload TEXT NOT NULL,
                UNIQUE(kind, id)
            )
        """)
        db.commit()


def record(kind, record_id, payload, *, create=False):
    """首次提交使用唯一键，防止同一上传批次触发重复调用。"""
    content = payload.model_dump_json() if isinstance(payload, BaseModel) else json.dumps(payload)
    with closing(sqlite3.connect(DATABASE)) as db, db:
        if create:
            cursor = db.execute("INSERT OR IGNORE INTO records VALUES (?, ?, ?)",
                                (kind, record_id, content))
            return cursor.rowcount == 1
        db.execute("UPDATE records SET payload = ? WHERE kind = ? AND id = ?",
                   (content, kind, record_id))
        return True


def get_record(kind, record_id):
    with closing(sqlite3.connect(DATABASE)) as db:
        row = db.execute("SELECT payload FROM records WHERE kind = ? AND id = ?",
                         (kind, record_id)).fetchone()
    return json.loads(row[0]) if row else None


def recent(kind, limit=30):
    with closing(sqlite3.connect(DATABASE)) as db:
        rows = db.execute("SELECT payload FROM records WHERE kind = ? ORDER BY rowid DESC LIMIT ?",
                          (kind, limit)).fetchall()
    return [json.loads(row[0]) for row in rows]


def unfinished_tasks():
    """读取上次服务退出时尚未结束的智能分析任务。"""
    with closing(sqlite3.connect(DATABASE)) as db:
        rows = db.execute(
            "SELECT payload FROM records WHERE kind = 'task' AND json_extract(payload, '$.status') = ?",
            ("执行中",),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]

