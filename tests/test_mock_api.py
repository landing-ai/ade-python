import httpx2
import pytest

from landingai_ade import LandingAIADE, APIConnectionError

from .mock_api import MockAPI


def _client(api: MockAPI) -> httpx2.Client:
    return httpx2.Client(transport=api.transport, base_url="http://api.test")


def test_unmatched_request_fails() -> None:
    api = MockAPI()
    api.get("http://api.test/known").mock(return_value=httpx2.Response(200))
    with _client(api) as client, pytest.raises(AssertionError, match="no mock_api route matches GET"):
        client.get("/unknown")


def test_unmatched_request_fails_even_when_the_sdk_swallows_it(monkeypatch: pytest.MonkeyPatch) -> None:
    api = MockAPI(base_url="http://api.test")
    api.install(monkeypatch)
    with LandingAIADE(apikey="k", base_url="http://api.test", max_retries=0) as client:
        with pytest.raises(APIConnectionError):
            client.get("/unknown", cast_to=httpx2.Response)
    with pytest.raises(AssertionError, match="no mock_api route matches GET"):
        api.assert_no_failures()


def test_uncalled_route_fails() -> None:
    api = MockAPI()
    api.post("http://api.test/never").mock(return_value=httpx2.Response(200))
    with pytest.raises(AssertionError, match="never called"):
        api.assert_all_called()


def test_side_effect_sequence_is_not_overrun() -> None:
    api = MockAPI(base_url="http://api.test")
    route = api.get("/job").mock(side_effect=[httpx2.Response(202), httpx2.Response(200)])
    with _client(api) as client:
        assert [client.get("/job", params={"n": i}).status_code for i in range(2)] == [202, 200]
        with pytest.raises(AssertionError, match="more times than it has responses"):
            client.get("/job")
    assert route.call_count == 3
    # Queries don't affect matching but are recorded; the overrun call is recorded without a response.
    assert route.calls[1].request.url.params["n"] == "1"
    assert route.calls.last.response is None
