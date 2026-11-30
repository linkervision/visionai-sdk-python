from http import HTTPStatus
from typing import Any

import httpx

# The longest `message` text an exception quotes; `APIError.body` keeps all of it.
_MESSAGE_LIMIT = 200


class VisionaiSDKError(Exception):
    """Base exception for all SDK errors."""


class APIError(VisionaiSDKError):
    """Base exception for all HTTP API errors.

    Attributes:
        status_code: The response's HTTP status.
        code: The error code in the body (e.g. ``postprocess_error``), None without one.
        body: The response's JSON object, None when it is not one.
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str | None = None,
        body: dict[str, Any] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.body = body
        super().__init__(f"[{_status_text(status_code)}] {message}")


class ClientError(APIError):
    """4xx - Client-side error."""


class AuthenticationError(ClientError):
    """401 - Invalid credentials/password."""

    def __init__(self, message: str, **kwargs: Any) -> None:
        super().__init__(401, message, **kwargs)


class PermissionDeniedError(ClientError):
    """403 - Insufficient permissions."""

    def __init__(self, message: str, **kwargs: Any) -> None:
        super().__init__(403, message, **kwargs)


class RateLimitedError(ClientError):
    """429 - Too many requests; on client-token, Platform is rate limiting mints."""

    def __init__(self, message: str, **kwargs: Any) -> None:
        super().__init__(429, message, **kwargs)


class ServerError(APIError):
    """5xx - Server-side failure, consider retry."""


class NetworkError(VisionaiSDKError):
    """Connection or timeout failure."""


class JwksDiscoveryError(VisionaiSDKError):
    """Failed to fetch or parse the OIDC discovery document or JWKS endpoint."""


def from_transport_error(error: httpx.RequestError) -> VisionaiSDKError:
    """The SDK exception for an httpx request that never got a response."""
    if isinstance(error, httpx.TimeoutException):
        return NetworkError("Request timed out")
    if isinstance(error, httpx.NetworkError):
        return NetworkError(f"Network error: {error}")
    return VisionaiSDKError(f"Request failed: {error}")


def raise_for_status(response: httpx.Response) -> httpx.Response:
    """Raise SDK-specific exceptions for non-2xx responses.

    Raises:
        AuthenticationError: If the server returns 401
        PermissionDeniedError: If the server returns 403
        ClientError: If the server returns any other 4xx
        ServerError: If the server returns 5xx
        APIError: If the server returns any other non-2xx status
    """
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        body = None
        if e.response.content:
            try:
                body = e.response.json()
            except Exception:
                pass
        code = None
        if isinstance(body, dict):
            detail: str = body.get("detail") or body.get("message") or str(e)
            # A VS chat result puts the error code in `error`, the relay in `code`.
            # An `errors` list (VS's exceptions, Platform) is not read.
            # TODO: read one shape once the services agree on an error body.
            code = next(
                (v for k in ("error", "code") if isinstance(v := body.get(k), str)),
                None,
            )
            if code:
                detail = _coded_detail(code, body)
        else:
            body = None
            detail = str(e)
        status = e.response.status_code
        if status == 401:
            raise AuthenticationError(detail, code=code, body=body) from e
        if status == 403:
            raise PermissionDeniedError(detail, code=code, body=body) from e
        if status == 429:
            raise RateLimitedError(detail, code=code, body=body) from e
        if 400 <= status < 500:
            raise ClientError(status, detail, code=code, body=body) from e
        if 500 <= status < 600:
            raise ServerError(status, detail, code=code, body=body) from e
        raise APIError(status, detail, code=code, body=body) from e
    return response


def _status_text(status_code: int) -> str:
    """The status with its standard phrase (400 Bad Request); the number alone without one."""
    try:
        return f"{status_code} {HTTPStatus(status_code).phrase}"
    except ValueError:
        return str(status_code)


def _coded_detail(code: str, body: dict[str, Any]) -> str:
    """The message of an error with a code: the code, then what the body says about it."""
    if body.get("detail"):
        return f"{code}: {body['detail']}"
    if body.get("message"):
        # VS's `message` is the model's output, not a description: quote it, cut short.
        text = str(body["message"])
        if len(text) > _MESSAGE_LIMIT:
            text = f"{text[:_MESSAGE_LIMIT]}..."
        return f"{code} (message={text!r})"
    return code
