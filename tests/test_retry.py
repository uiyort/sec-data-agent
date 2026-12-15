from google.genai import errors

from agent.loop import should_retry, with_retry


def test_with_retry_recovers_after_503():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:  # 第 1 次：抛出构造出来的 503
            raise errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})
        return "ok"          # 第 2 次：成功

    assert with_retry(flaky) == "ok"
    assert len(calls) == 2

#至少测 4 种情况：503、每天额度的 429（用上面那句原文）、400、404。

def test_should_retry():
    # 503 模型太忙Y不忙就可
    e = errors.ClientError(503, {"error": {"code": 503, "message": "description: Service Unavailable", "status": "UNAVAILABLE"}})
    assert should_retry(e) is True

    # 429 每分钟请求太多Y不多九颗
    e = errors.ClientError(429, {"error": {"code": 429, "message": "description: Too Many Requests", "status": "RESOURCE_EXHAUSTED"}})
    assert should_retry(e) is True

    # 429 每天额度用完N有额度再试
    e = errors.ClientError(429, {"error": {"code": 429, "message": "description: Generate content requests per day limit exceeded on Free Tier", "status": "RESOURCE_EXHAUSTED"}})
    assert should_retry(e) is False

    # 400 请求格式错N修改格式
    e = errors.ClientError(400, {"error": {"code": 400, "message": "description: Bad Request", "status": "INVALID_ARGUMENT"}})
    assert should_retry(e) is False

    # 404 模型名不存在N换模型
    e = errors.ClientError(404, {"error": {"code": 404, "message": "description: Not Found", "status": "NOT_FOUND"}})
    assert should_retry(e) is False
        # 429 每分钟超限：应该重试
    e = errors.ClientError(429, {"error": {"code": 429, "message": "Quota exceeded: requests per minute limit exceeded", "status": "RESOURCE_EXHAUSTED"}})
    assert should_retry(e) is True


