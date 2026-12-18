"""Route the SDK's HTTP requests to canned responses in tests, with httpx2's own MockTransport.

`mock_api` patches httpx2's two transport classes for one test, so every client is intercepted,
including session-scoped fixtures built before the test and clients the tests construct
themselves, and `client._client._transport` stays a real HTTPTransport. As with respx, which this
replaces, a request that matches no route fails the test, and so does a route that is never
called: a test can neither reach the network nor silently stop exercising a request.
"""

from __future__ import annotations

from typing import Any, Union, Callable, Iterator, Optional, Sequence
from dataclasses import field, dataclass

import httpx2

SideEffect = Union[Callable[[httpx2.Request], httpx2.Response], Exception, Sequence[Union[httpx2.Response, Exception]]]


@dataclass(frozen=True)
class Call:
    request: httpx2.Request
    response: Optional[httpx2.Response]


class CallList(list[Call]):
    @property
    def last(self) -> Call:
        if not self:
            raise AssertionError("the route was never called")
        return self[-1]


@dataclass
class Route:
    method: str
    url: httpx2.URL
    calls: CallList = field(default_factory=CallList)
    _return_value: Optional[httpx2.Response] = None
    _side_effect: Optional[SideEffect] = None
    _sequence: Optional[Iterator[Union[httpx2.Response, Exception]]] = None

    def mock(self, return_value: Optional[httpx2.Response] = None, side_effect: Optional[SideEffect] = None) -> Route:
        if (return_value is None) == (side_effect is None):
            raise TypeError("pass exactly one of return_value or side_effect")
        self._return_value, self._side_effect = return_value, side_effect
        if side_effect is None or isinstance(side_effect, Exception) or callable(side_effect):
            self._sequence = None
        else:
            self._sequence = iter(side_effect)
        return self

    @property
    def called(self) -> bool:
        return bool(self.calls)

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def matches(self, request: httpx2.Request) -> bool:
        # Query strings are not part of the match: tests assert on them through `calls`.
        return request.method == self.method and request.url.copy_with(query=None) == self.url

    def respond(self, request: httpx2.Request) -> httpx2.Response:
        try:
            response = self._resolve(request)
        except Exception:
            self.calls.append(Call(request, None))
            raise
        self.calls.append(Call(request, response))
        return response

    def _resolve(self, request: httpx2.Request) -> httpx2.Response:
        if self._return_value is not None:
            # A fresh copy per call: a response whose body was already read cannot be served again.
            r = self._return_value
            return httpx2.Response(r.status_code, headers=r.headers, content=r.content)
        if self._sequence is not None:
            outcome = next(self._sequence, None)
            if outcome is None:
                raise AssertionError(f"{self.method} {self.url} was called more times than it has responses")
        elif isinstance(self._side_effect, Exception):
            outcome = self._side_effect
        elif callable(self._side_effect):
            outcome = self._side_effect(request)
        else:
            raise AssertionError(f"{self.method} {self.url} has no response: call .mock() on it")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class MockAPI:
    def __init__(self, base_url: Optional[str] = None) -> None:
        self._base_url = httpx2.URL(base_url) if base_url else None
        self.routes: list[Route] = []
        self.failures: list[str] = []
        self.transport = httpx2.MockTransport(self._handle)

    def get(self, url: str) -> Route:
        return self._route("GET", url)

    def post(self, url: str) -> Route:
        return self._route("POST", url)

    def put(self, url: str) -> Route:
        return self._route("PUT", url)

    def patch(self, url: str) -> Route:
        return self._route("PATCH", url)

    def delete(self, url: str) -> Route:
        return self._route("DELETE", url)

    def _route(self, method: str, url: str) -> Route:
        full = httpx2.URL(url)
        if full.is_relative_url:
            if self._base_url is None:
                raise TypeError(f"relative route {url!r} needs @pytest.mark.mock_api(base_url=...)")
            full = self._base_url.join(self._base_url.path.rstrip("/") + "/" + url.lstrip("/"))
        # Registering the same method and URL again reconfigures the existing route, as respx did.
        for route in self.routes:
            if route.method == method and route.url == full:
                return route
        route = Route(method, full)
        self.routes.append(route)
        return route

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        # The SDK catches every exception from the transport, retries, and re-raises it as
        # APIConnectionError, so an assertion raised here is also kept for assert_no_failures:
        # otherwise a test expecting a connection error would pass with the request unmocked.
        try:
            for route in self.routes:
                if route.matches(request):
                    return route.respond(request)
            raise AssertionError(f"no mock_api route matches {request.method} {request.url}")
        except AssertionError as err:
            self.failures.append(str(err))
            raise

    def assert_no_failures(self) -> None:
        assert not self.failures, f"mock_api failed requests: {self.failures}"

    def assert_all_called(self) -> None:
        uncalled = [f"{r.method} {r.url}" for r in self.routes if not r.called]
        assert not uncalled, f"mock_api routes never called: {uncalled}"

    def install(self, monkeypatch: Any) -> None:
        transport = self.transport

        def handle_request(_self: httpx2.HTTPTransport, request: httpx2.Request) -> httpx2.Response:
            return transport.handle_request(request)

        async def handle_async_request(_self: httpx2.AsyncHTTPTransport, request: httpx2.Request) -> httpx2.Response:
            return await transport.handle_async_request(request)

        monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle_request)
        monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", handle_async_request)
