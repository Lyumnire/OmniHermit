"""SQLAlchemy async database models and connection for OmniHermit.

Tables:
    users       — 用户认证
    sessions    — 按模态分组的对话
    messages    — 消息持久化（含多模态生成参数）
    user_config — 用户个性化配置（KV 存储）
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, relationship

logger = logging.getLogger("database")

# ------------------------------------------------------------------
# 数据库路径：项目根目录/data/omnihermit.db
# ------------------------------------------------------------------

_DB_DIR = Path(__file__).resolve().parent.parent / "data"
_DB_PATH = _DB_DIR / "omnihermit.db"
DATABASE_URL = f"sqlite+aiosqlite:///{_DB_PATH}"


# ------------------------------------------------------------------
# ORM 基类
# ------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ------------------------------------------------------------------
# 模型定义
# ------------------------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(128), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    sessions = relationship("Session", back_populates="user", cascade="all, delete-orphan")


class Session(Base):
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(256), nullable=False, default="新对话")
    modality = Column(String(32), nullable=False, index=True)  # llm / image / video / tts
    model_name = Column(String(128), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    user = relationship("User", back_populates="sessions")
    messages = relationship("Message", back_populates="session", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    role = Column(String(16), nullable=False)  # user / assistant / system
    content = Column(Text, nullable=False, default="")
    # JSON 字段：存储多模态生成参数、文件路径等
    # LLM:    {"tokens_per_second": 42.5, "completion_tokens": 128}
    # Image:  {"base64": "...", "width": 512, "height": 512, "seed": 42, ...}
    # Video:  {"video_path": "/tmp/xxx.mp4", "num_frames": 49}
    # TTS:    {"audio_path": "/tmp/xxx.wav", "sample_rate": 24000}
    metadata_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    session = relationship("Session", back_populates="messages")

    @property
    def metadata_dict(self) -> dict | None:
        """解析 metadata_json 为 dict。"""
        if self.metadata_json:
            return json.loads(self.metadata_json)
        return None


class UserConfig(Base):
    """用户个性化配置（KV 存储）。"""
    __tablename__ = "user_config"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    config_key = Column(String(64), nullable=False)
    config_value = Column(Text, nullable=False, default="")

    __table_args__ = (
        UniqueConstraint("user_id", "config_key", name="uq_user_config"),
    )


# ------------------------------------------------------------------
# 引擎 & Session 工厂
# ------------------------------------------------------------------

engine = create_async_engine(DATABASE_URL, echo=False)
async_session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


# ------------------------------------------------------------------
# 初始化数据库（创建表）
# ------------------------------------------------------------------

async def init_db() -> None:
    """创建 data/ 目录并建表（如不存在）。"""
    _DB_DIR.mkdir(parents=True, exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("[数据库] 初始化完成: %s", _DB_PATH)


# ------------------------------------------------------------------
# 依赖注入：获取 async session
# ------------------------------------------------------------------

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI Depends 用法：yield 一个 async session。"""
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ------------------------------------------------------------------
# 同步写入工具（供线程池调用，避免阻塞 async 事件循环）
# ------------------------------------------------------------------

def write_message_sync(
    session_id: int,
    role: str,
    content: str,
    metadata: dict | None = None,
) -> None:
    """在同步上下文中写入一条消息。用于 asyncio.run_in_executor。"""
    import sqlalchemy as _sa

    sync_url = DATABASE_URL.replace("+aiosqlite", "")
    sync_engine = _sa.create_engine(sync_url, echo=False)
    with sync_engine.connect() as conn:
        conn.execute(
            _sa.text(
                "INSERT INTO messages (session_id, role, content, metadata_json, created_at) "
                "VALUES (:session_id, :role, :content, :metadata_json, :created_at)"
            ),
            {
                "session_id": session_id,
                "role": role,
                "content": content,
                "metadata_json": json.dumps(metadata, ensure_ascii=False) if metadata else None,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        conn.commit()
    sync_engine.dispose()


# ------------------------------------------------------------------
# 用户配置读写工具
# ------------------------------------------------------------------

def _get_sync_engine():
    """获取同步 SQLAlchemy 引擎（复用连接配置）。"""
    import sqlalchemy as _sa
    sync_url = DATABASE_URL.replace("+aiosqlite", "")
    return _sa.create_engine(sync_url, echo=False)


def read_user_config_sync(user_id: int) -> dict[str, str]:
    """同步读取用户所有配置 KV。"""
    import sqlalchemy as _sa
    sync_engine = _get_sync_engine()
    try:
        with sync_engine.connect() as conn:
            result = conn.execute(
                _sa.text("SELECT config_key, config_value FROM user_config WHERE user_id = :uid"),
                {"uid": user_id},
            )
            return {row[0]: row[1] for row in result}
    finally:
        sync_engine.dispose()


def write_user_config_sync(user_id: int, configs: dict[str, str]) -> None:
    """同步批量 upsert 用户配置。"""
    import sqlalchemy as _sa
    sync_engine = _get_sync_engine()
    with sync_engine.connect() as conn:
        for key, value in configs.items():
            conn.execute(
                _sa.text(
                    "INSERT INTO user_config (user_id, config_key, config_value) "
                    "VALUES (:uid, :key, :val) "
                    "ON CONFLICT (user_id, config_key) DO UPDATE SET config_value = :val"
                ),
                {"uid": user_id, "key": key, "val": value},
            )
        conn.commit()
    sync_engine.dispose()


async def get_user_config(db: AsyncSession, user_id: int) -> dict[str, str]:
    """异步读取用户所有配置 KV。"""
    from sqlalchemy import select as _select
    result = await db.execute(
        _select(UserConfig).where(UserConfig.user_id == user_id)
    )
    rows = result.scalars().all()
    return {row.config_key: row.config_value for row in rows}
