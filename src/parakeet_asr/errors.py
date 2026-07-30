"""OpenAI-style error responses.

Errors are returned as ``{"error": {"message", "type", "code"}}`` with an appropriate
HTTP status, matching the shape OpenAI clients expect.
"""

from __future__ import annotations

from fastapi import HTTPException

# OpenAI's error "type" for client-side (4xx) problems.
INVALID_REQUEST_ERROR = "invalid_request_error"


class ApiError(HTTPException):
    """An HTTPException that renders as an OpenAI-style error envelope."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str,
        code: str | None = None,
    ) -> None:
        super().__init__(
            status_code=status_code,
            detail={"message": message, "type": error_type, "code": code},
        )
