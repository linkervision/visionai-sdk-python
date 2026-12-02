import httpx
import pytest

from tests.constants import ERROR_POSTPROCESS_RESPONSE
from visionai_sdk_python.exceptions import (
    APIError,
    AuthenticationError,
    ClientError,
    PermissionDeniedError,
    RateLimitedError,
    ServerError,
    raise_for_status,
)

VS_TIMEOUT = {
    "chat_id": "normal:id-001",
    "status": "timeout",
    "error": "scheduler_timeout",
    "message": None,
}


def _response(status_code: int, **kwargs) -> httpx.Response:
    request = httpx.Request("POST", "https://relay.example.com/ws/api/chat")
    return httpx.Response(status_code, request=request, **kwargs)


@pytest.mark.parametrize(
    "status_code,body,error_class,code,message",
    [
        (
            400,
            ERROR_POSTPROCESS_RESPONSE,
            ClientError,
            "postprocess_error",
            "[400 Bad Request] postprocess_error (message='Yes')",
        ),
        (
            408,
            VS_TIMEOUT,
            ClientError,
            "scheduler_timeout",
            "[408 Request Timeout] scheduler_timeout",
        ),
        (
            502,
            {"detail": "VS did not answer", "code": "upstream_unreachable"},
            ServerError,
            "upstream_unreachable",
            "[502 Bad Gateway] upstream_unreachable: VS did not answer",
        ),
        (
            503,
            {"detail": "no agent for this workspace"},
            ServerError,
            None,
            "[503 Service Unavailable] no agent for this workspace",
        ),
        (
            401,
            {"detail": "token expired", "code": "token_expired"},
            AuthenticationError,
            "token_expired",
            "[401 Unauthorized] token_expired: token expired",
        ),
        (
            403,
            {"detail": "not a member"},
            PermissionDeniedError,
            None,
            "[403 Forbidden] not a member",
        ),
        (
            429,
            {"detail": "slow down", "code": "throttled"},
            RateLimitedError,
            "throttled",
            "[429 Too Many Requests] throttled: slow down",
        ),
    ],
    ids=[
        "vs-postprocess",
        "vs-timeout",
        "relay-code",
        "relay-no-code",
        "401",
        "403",
        "429",
    ],
)
def test_raise_for_status_carries_the_code_and_the_body(
    status_code: int,
    body: dict,
    error_class: type[APIError],
    code: str | None,
    message: str,
) -> None:
    with pytest.raises(error_class) as exc_info:
        raise_for_status(_response(status_code, json=body))

    error = exc_info.value
    assert type(error) is error_class
    assert (error.status_code, error.code, error.body) == (status_code, code, body)
    assert str(error) == message


def test_raise_for_status_cuts_a_long_message_short() -> None:
    body = {**ERROR_POSTPROCESS_RESPONSE, "message": "x" * 500}

    with pytest.raises(ClientError) as exc_info:
        raise_for_status(_response(400, json=body))

    quoted = "x" * 200 + "..."
    assert str(exc_info.value) == (
        f"[400 Bad Request] postprocess_error (message='{quoted}')"
    )
    assert exc_info.value.body == body


def test_raise_for_status_without_a_json_object() -> None:
    with pytest.raises(ServerError) as exc_info:
        raise_for_status(_response(500, text="upstream connect error"))

    assert exc_info.value.code is None
    assert exc_info.value.body is None


def test_api_error_shows_the_number_alone_for_an_unknown_status() -> None:
    assert str(APIError(310, "Too many redirect")) == "[310] Too many redirect"
