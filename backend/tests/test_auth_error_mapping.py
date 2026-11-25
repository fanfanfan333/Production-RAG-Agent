"""鉴权失败的 HTTP 语义：**过期/非法令牌必须是 401，不能是 500**。

回归背景（2026-11-24 部署后实测）：容器重建后带 admin 令牌调 `GET /agent/tasks`
返回 500「服务器内部错误」。日志显示 `decode_token` 抛的是服务层自定义
`AuthError(status_code=401)`，而 `api/deps._resolve_user` 的**本地令牌分支**
直接裸调、没有转换（Keycloak 分支却转了 `KeycloakError`），于是它以裸 Exception
穿过 ExceptionMiddleware，被 `gateway_middleware` 兜成 500。

后果不是"少一条错误提示"：令牌一过期，**所有**需要鉴权的接口都变成 5xx，
前端无法据此跳登录页，用户看到的是"系统坏了"。
"""
import asyncio
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from app.api.deps import _resolve_user
from app.config import get_settings
from app.services.auth_service import AuthError


def _token(exp_delta: timedelta, sub: str = "00000000-0000-0000-0000-000000000000") -> str:
    settings = get_settings()
    now = datetime.now(tz=timezone.utc)
    return jwt.encode(
        {"sub": sub, "username": "t@example.com", "role": "employee",
         "iat": now, "exp": now + exp_delta},
        settings.JWT_SECRET,
        algorithm=settings.JWT_ALGORITHM,
    )


def _resolve(token: str) -> None:
    asyncio.run(_resolve_user(token))


def test_expired_token_raises_401_not_raw_exception():
    with pytest.raises(HTTPException) as excinfo:
        _resolve(_token(timedelta(minutes=-1)))

    assert excinfo.value.status_code == 401
    assert "过期" in str(excinfo.value.detail)
    assert excinfo.value.headers.get("WWW-Authenticate") == "Bearer"


def test_malformed_token_raises_401():
    with pytest.raises(HTTPException) as excinfo:
        _resolve("not-a-jwt-at-all")

    assert excinfo.value.status_code == 401
    assert excinfo.value.headers.get("WWW-Authenticate") == "Bearer"


def test_missing_token_raises_401():
    with pytest.raises(HTTPException) as excinfo:
        _resolve("")

    assert excinfo.value.status_code == 401


def test_app_registers_auth_error_handler_as_safety_net():
    """依赖之外的代码路径漏了 try/except 时，也不能变成 500。"""
    from app.main import create_app

    app = create_app()
    assert AuthError in app.exception_handlers


def test_auth_error_handler_keeps_its_own_status_code():
    from app.main import create_app

    handler = create_app().exception_handlers[AuthError]
    resp = asyncio.run(handler(None, AuthError("系统已关闭自主注册", status_code=403)))
    assert isinstance(resp, JSONResponse)
    assert resp.status_code == 403
    assert "自主注册" in resp.body.decode("utf-8")
