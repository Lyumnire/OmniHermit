"""认证与会话历史 API 路由。

路由：
    POST /api/auth/register   — 注册
    POST /api/auth/login      — 登录（返回 JWT）
    GET  /api/sessions        — 获取会话列表（可按 modality 过滤）
    POST /api/sessions        — 新建会话
    GET  /api/sessions/{id}/messages — 获取会话消息
    DELETE /api/sessions/{id} — 删除会话（级联删除消息）
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel, Field
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

import bcrypt as _bcrypt

from core.database import User, Session, Message, UserConfig, get_db, get_user_config
from core.jwt_secret import load_jwt_secret

logger = logging.getLogger("auth_history")

# ------------------------------------------------------------------
# JWT 配置
# ------------------------------------------------------------------

SECRET_KEY = load_jwt_secret()
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = 24 * 30  # 30 天

# ------------------------------------------------------------------
# 密码哈希（直接使用 bcrypt，避免 passlib 兼容性问题）
# ------------------------------------------------------------------

def hash_password(password: str) -> str:
    """对明文密码进行 bcrypt 哈希。"""
    return _bcrypt.hashpw(password.encode("utf-8"), _bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """验证密码与哈希是否匹配。"""
    return _bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))

# ------------------------------------------------------------------
# HTTP Bearer 提取器
# ------------------------------------------------------------------

_bearer = HTTPBearer(auto_error=False)


# ------------------------------------------------------------------
# 请求/响应模型
# ------------------------------------------------------------------

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class LoginRequest(BaseModel):
    username: str
    password: str


class CreateSessionRequest(BaseModel):
    title: str = Field("新对话", max_length=256)
    modality: str = Field(..., description="llm / image / video / tts")
    model_name: str | None = Field(None, max_length=128)


# ------------------------------------------------------------------
# JWT 工具
# ------------------------------------------------------------------

def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: AsyncSession = Depends(get_db),
) -> User:
    """从 JWT token 解析当前用户。"""
    if credentials is None:
        logger.warning("[Auth] 未提供认证令牌")
        raise HTTPException(401, "未提供认证令牌")

    token = credentials.credentials
    try:
        payload = jwt.decode(
            token, SECRET_KEY, algorithms=[ALGORITHM],
            options={"verify_sub": False},
        )
        raw_sub = payload.get("sub")
        if raw_sub is None:
            logger.warning("[Auth] Token 中无 sub 字段: %s", payload)
            raise HTTPException(401, "无效的认证令牌")
        user_id = int(raw_sub)
    except (JWTError, ValueError) as e:
        logger.warning("[Auth] JWT 解码失败: %s", e)
        raise HTTPException(401, "认证令牌已过期或无效")

    try:
        result = await db.execute(select(User).where(User.id == int(user_id)))
        user = result.scalar_one_or_none()
    except Exception as e:
        logger.error("[Auth] 数据库查询失败: %s", e, exc_info=True)
        raise HTTPException(401, f"数据库错误: {e}")

    if user is None:
        logger.warning("[Auth] 用户不存在: id=%s", user_id)
        raise HTTPException(401, "用户不存在")
    return user


# ------------------------------------------------------------------
# 路由
# ------------------------------------------------------------------

router = APIRouter(prefix="/api", tags=["auth", "history"])


# ===== 认证 =====

@router.post("/auth/register")
async def register(req: RegisterRequest, db: AsyncSession = Depends(get_db)):
    """注册新用户。"""
    # 检查用户名是否已存在
    result = await db.execute(select(User).where(User.username == req.username))
    if result.scalar_one_or_none() is not None:
        raise HTTPException(409, "用户名已存在")

    user = User(
        username=req.username,
        password_hash=hash_password(req.password),
    )
    db.add(user)
    await db.flush()  # 获取 user.id

    token = create_access_token({"sub": str(user.id)})
    logger.info("[注册] 用户 %s (id=%d)", user.username, user.id)

    return {
        "message": "注册成功",
        "user": {"id": user.id, "username": user.username},
        "token": token,
    }


@router.post("/auth/login")
async def login(req: LoginRequest, db: AsyncSession = Depends(get_db)):
    """登录并返回 JWT token。"""
    result = await db.execute(select(User).where(User.username == req.username))
    user = result.scalar_one_or_none()

    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(401, "用户名或密码错误")

    token = create_access_token({"sub": str(user.id)})
    logger.info("[登录] 用户 %s (id=%d)", user.username, user.id)

    return {
        "user": {"id": user.id, "username": user.username},
        "token": token,
    }


# ===== 会话管理 =====

@router.get("/sessions")
async def list_sessions(
    modality: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """获取当前用户的会话列表，可按模态过滤。"""
    query = select(Session).where(Session.user_id == user.id)
    if modality:
        query = query.where(Session.modality == modality)
    query = query.order_by(Session.created_at.desc())

    result = await db.execute(query)
    sessions = result.scalars().all()

    return [
        {
            "id": s.id,
            "title": s.title,
            "modality": s.modality,
            "model_name": s.model_name,
            "created_at": s.created_at.isoformat() if s.created_at else None,
        }
        for s in sessions
    ]


@router.post("/sessions")
async def create_session(
    req: CreateSessionRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """新建一个会话。"""
    if req.modality not in ("llm", "image", "video", "tts"):
        raise HTTPException(400, f"无效的模态: {req.modality}")

    session = Session(
        user_id=user.id,
        title=req.title,
        modality=req.modality,
        model_name=req.model_name,
    )
    db.add(session)
    await db.flush()

    logger.info("[会话] 用户 %s 创建会话 #%d (%s)", user.username, session.id, req.modality)

    return {
        "id": session.id,
        "title": session.title,
        "modality": session.modality,
        "model_name": session.model_name,
        "created_at": session.created_at.isoformat() if session.created_at else None,
    }


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(
    session_id: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """获取指定会话的消息列表。"""
    # 验证会话属于当前用户
    result = await db.execute(
        select(Session).where(Session.id == session_id, Session.user_id == user.id)
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(404, "会话不存在")

    # 获取消息
    result = await db.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
    )
    messages = result.scalars().all()

    return {
        "session": {
            "id": session.id,
            "title": session.title,
            "modality": session.modality,
            "model_name": session.model_name,
        },
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "metadata": m.metadata_dict,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in messages
        ],
    }


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """删除会话及其所有消息。"""
    result = await db.execute(
        select(Session).where(Session.id == session_id, Session.user_id == user.id)
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(404, "会话不存在")

    await db.delete(session)
    logger.info("[会话] 用户 %s 删除会话 #%d", user.username, session_id)

    return {"message": "会话已删除"}


# ------------------------------------------------------------------
# 路由：用户配置
# ------------------------------------------------------------------

@router.get("/system/config")
async def get_config(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """获取当前用户的所有配置。"""
    config = await get_user_config(db, user.id)
    return {"config": config}


class SaveConfigRequest(BaseModel):
    configs: dict[str, str] = Field(..., description="要保存的配置 KV 对")


@router.post("/system/config")
async def save_config(
    req: SaveConfigRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """批量保存用户配置（upsert）。"""
    for key, value in req.configs.items():
        # 查找是否已存在
        result = await db.execute(
            select(UserConfig).where(
                UserConfig.user_id == user.id,
                UserConfig.config_key == key,
            )
        )
        existing = result.scalar_one_or_none()
        if existing:
            existing.config_value = value
        else:
            db.add(UserConfig(
                user_id=user.id,
                config_key=key,
                config_value=value,
            ))

    logger.info("[配置] 用户 %s 保存 %d 项配置", user.username, len(req.configs))
    return {"message": "配置已保存"}
