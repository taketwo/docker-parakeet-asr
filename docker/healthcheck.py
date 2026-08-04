"""Docker healthcheck script for Parakeet ASR application."""

import http
import sys
import urllib.error
import urllib.request

HEALTH_CHECK_TIMEOUT = 3


def main() -> None:
    """Check if the application is healthy by hitting the /health endpoint."""
    try:
        with urllib.request.urlopen(
            "http://localhost:8000/health",
            timeout=HEALTH_CHECK_TIMEOUT,
        ) as response:
            if response.status != http.HTTPStatus.OK:
                sys.exit(1)
    except OSError, urllib.error.URLError:
        sys.exit(1)


if __name__ == "__main__":
    main()
