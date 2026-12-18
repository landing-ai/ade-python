from __future__ import annotations

import os
import logging
from typing import TYPE_CHECKING, Iterator, AsyncIterator

import pytest
from pytest_asyncio import is_async_test

from landingai_ade import LandingAIADE, AsyncLandingAIADE

from .mock_api import MockAPI

if TYPE_CHECKING:
    from _pytest.fixtures import FixtureRequest  # pyright: ignore[reportPrivateImportUsage]

pytest.register_assert_rewrite("tests.utils")

logging.getLogger("landingai_ade").setLevel(logging.DEBUG)


# automatically add `pytest.mark.asyncio()` to all of our async tests
# so we don't have to add that boilerplate everywhere
def pytest_collection_modifyitems(items: list[pytest.Function]) -> None:
    pytest_asyncio_tests = (item for item in items if is_async_test(item))
    session_scope_marker = pytest.mark.asyncio(loop_scope="session")
    for async_test in pytest_asyncio_tests:
        async_test.add_marker(session_scope_marker, append=False)


base_url = os.environ.get("TEST_API_BASE_URL", "http://127.0.0.1:4010")

apikey = "My Apikey"


@pytest.fixture(scope="session")
def client(request: FixtureRequest) -> Iterator[LandingAIADE]:
    strict = getattr(request, "param", True)
    if not isinstance(strict, bool):
        raise TypeError(f"Unexpected fixture parameter type {type(strict)}, expected {bool}")

    with LandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=strict) as client:
        yield client


@pytest.fixture(scope="session")
async def async_client(request: FixtureRequest) -> AsyncIterator[AsyncLandingAIADE]:
    strict = getattr(request, "param", True)
    if not isinstance(strict, bool):
        raise TypeError(f"Unexpected fixture parameter type {type(strict)}, expected {bool}")

    async with AsyncLandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=strict) as client:
        yield client


@pytest.fixture
def mock_api(request: FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[MockAPI]:
    marker = request.node.get_closest_marker("mock_api")
    api = MockAPI(base_url=marker.kwargs.get("base_url") if marker else None)
    api.install(monkeypatch)
    yield api
    api.assert_no_failures()
    api.assert_all_called()
