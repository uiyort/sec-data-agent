from google.genai import errors

from agent.loop import should_retry, with_retry


def test_with_retry_recovers_after_503():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:  # first call: a made-up 503
            raise errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})
        return "ok"          # second call: success

    assert with_retry(flaky) == "ok"
    assert len(calls) == 2


def test_should_retry():
    # 503, model busy: retry
    e = errors.ClientError(503, {"error": {"code": 503, "message": "description: Service Unavailable", "status": "UNAVAILABLE"}})
    assert should_retry(e) is True

    # 429, per-minute limit: retry
    e = errors.ClientError(429, {"error": {"code": 429, "message": "description: Too Many Requests", "status": "RESOURCE_EXHAUSTED"}})
    assert should_retry(e) is True

    # 429, daily quota used up: no
    e = errors.ClientError(429, {"error": {"code": 429, "message": "description: Generate content requests per day limit exceeded on Free Tier", "status": "RESOURCE_EXHAUSTED"}})
    assert should_retry(e) is False

    # 400, bad request: no
    e = errors.ClientError(400, {"error": {"code": 400, "message": "description: Bad Request", "status": "INVALID_ARGUMENT"}})
    assert should_retry(e) is False

    # 404, unknown model: no
    e = errors.ClientError(404, {"error": {"code": 404, "message": "description: Not Found", "status": "NOT_FOUND"}})
    assert should_retry(e) is False
        # 429, per-minute limit: retry
    e = errors.ClientError(429, {"error": {"code": 429, "message": "Quota exceeded: requests per minute limit exceeded", "status": "RESOURCE_EXHAUSTED"}})
    assert should_retry(e) is True


