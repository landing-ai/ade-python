from __future__ import annotations

import os
import json
import asyncio
import inspect
import dataclasses
from typing import Any, Union, TypeVar, Callable, Iterable, Iterator, Optional, Coroutine, cast
from unittest import mock
from typing_extensions import Literal, AsyncIterator, override

import httpx2
import pytest
from pydantic import ValidationError

from landingai_ade import LandingAIADE, AsyncLandingAIADE, DefaultAioHttpClient, APIResponseValidationError
from landingai_ade._types import Omit
from landingai_ade._utils import asyncify
from landingai_ade._models import BaseModel, FinalRequestOptions
from landingai_ade._exceptions import APIStatusError, APITimeoutError, LandingAiadeError, APIResponseValidationError
from landingai_ade._base_client import (
    DEFAULT_TIMEOUT,
    HTTPX_DEFAULT_TIMEOUT,
    BaseClient,
    OtherPlatform,
    DefaultHttpxClient,
    DefaultAsyncHttpxClient,
    get_platform,
    make_request_options,
)

from .utils import update_env
from .mock_api import MockAPI

T = TypeVar("T")
base_url = os.environ.get("TEST_API_BASE_URL", "http://127.0.0.1:4010")
apikey = "My Apikey"


def _get_params(client: BaseClient[Any, Any]) -> dict[str, str]:
    request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
    url = httpx2.URL(request.url)
    return dict(url.params)


def _low_retry_timeout(*_args: Any, **_kwargs: Any) -> float:
    return 0.1


def mirror_request_content(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, content=request.content)


# note: we can't use the httpx2.MockTransport class as it consumes the request
#       body itself, which means we can't test that the body is read lazily
class MockTransport(httpx2.BaseTransport, httpx2.AsyncBaseTransport):
    def __init__(
        self,
        handler: Callable[[httpx2.Request], httpx2.Response]
        | Callable[[httpx2.Request], Coroutine[Any, Any, httpx2.Response]],
    ) -> None:
        self.handler = handler

    @override
    def handle_request(
        self,
        request: httpx2.Request,
    ) -> httpx2.Response:
        assert not inspect.iscoroutinefunction(self.handler), "handler must not be a coroutine function"
        assert inspect.isfunction(self.handler), "handler must be a function"
        return self.handler(request)

    @override
    async def handle_async_request(
        self,
        request: httpx2.Request,
    ) -> httpx2.Response:
        assert inspect.iscoroutinefunction(self.handler), "handler must be a coroutine function"
        return await self.handler(request)


@dataclasses.dataclass
class Counter:
    value: int = 0


def _make_sync_iterator(iterable: Iterable[T], counter: Optional[Counter] = None) -> Iterator[T]:
    for item in iterable:
        if counter:
            counter.value += 1
        yield item


async def _make_async_iterator(iterable: Iterable[T], counter: Optional[Counter] = None) -> AsyncIterator[T]:
    for item in iterable:
        if counter:
            counter.value += 1
        yield item


def _get_open_connections(client: LandingAIADE | AsyncLandingAIADE) -> int:
    transport = client._client._transport
    assert isinstance(transport, httpx2.HTTPTransport) or isinstance(transport, httpx2.AsyncHTTPTransport)

    pool = transport._pool
    return len(pool._requests)


class TestLandingAiade:
    @pytest.mark.mock_api(base_url=base_url)
    def test_raw_response(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        mock_api.post("/foo").mock(return_value=httpx2.Response(200, json={"foo": "bar"}))

        response = client.post("/foo", cast_to=httpx2.Response)
        assert response.status_code == 200
        assert isinstance(response, httpx2.Response)
        assert response.json() == {"foo": "bar"}

    @pytest.mark.mock_api(base_url=base_url)
    def test_raw_response_for_binary(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        mock_api.post("/foo").mock(
            return_value=httpx2.Response(200, headers={"Content-Type": "application/binary"}, content='{"foo": "bar"}')
        )

        response = client.post("/foo", cast_to=httpx2.Response)
        assert response.status_code == 200
        assert isinstance(response, httpx2.Response)
        assert response.json() == {"foo": "bar"}

    def test_copy(self, client: LandingAIADE) -> None:
        copied = client.copy()
        assert id(copied) != id(client)

        copied = client.copy(apikey="another My Apikey")
        assert copied.apikey == "another My Apikey"
        assert client.apikey == "My Apikey"

    def test_copy_default_options(self, client: LandingAIADE) -> None:
        # options that have a default are overridden correctly
        copied = client.copy(max_retries=7)
        assert copied.max_retries == 7
        assert client.max_retries == 2

        copied2 = copied.copy(max_retries=6)
        assert copied2.max_retries == 6
        assert copied.max_retries == 7

        # timeout
        assert isinstance(client.timeout, httpx2.Timeout)
        copied = client.copy(timeout=None)
        assert copied.timeout is None
        assert isinstance(client.timeout, httpx2.Timeout)

    def test_copy_default_headers(self) -> None:
        client = LandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, default_headers={"X-Foo": "bar"}
        )
        assert client.default_headers["X-Foo"] == "bar"

        # does not override the already given value when not specified
        copied = client.copy()
        assert copied.default_headers["X-Foo"] == "bar"

        # merges already given headers
        copied = client.copy(default_headers={"X-Bar": "stainless"})
        assert copied.default_headers["X-Foo"] == "bar"
        assert copied.default_headers["X-Bar"] == "stainless"

        # uses new values for any already given headers
        copied = client.copy(default_headers={"X-Foo": "stainless"})
        assert copied.default_headers["X-Foo"] == "stainless"

        # set_default_headers

        # completely overrides already set values
        copied = client.copy(set_default_headers={})
        assert copied.default_headers.get("X-Foo") is None

        copied = client.copy(set_default_headers={"X-Bar": "Robert"})
        assert copied.default_headers["X-Bar"] == "Robert"

        with pytest.raises(
            ValueError,
            match="`default_headers` and `set_default_headers` arguments are mutually exclusive",
        ):
            client.copy(set_default_headers={}, default_headers={"X-Foo": "Bar"})
        client.close()

    def test_copy_default_query(self) -> None:
        client = LandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, default_query={"foo": "bar"}
        )
        assert _get_params(client)["foo"] == "bar"

        # does not override the already given value when not specified
        copied = client.copy()
        assert _get_params(copied)["foo"] == "bar"

        # merges already given params
        copied = client.copy(default_query={"bar": "stainless"})
        params = _get_params(copied)
        assert params["foo"] == "bar"
        assert params["bar"] == "stainless"

        # uses new values for any already given headers
        copied = client.copy(default_query={"foo": "stainless"})
        assert _get_params(copied)["foo"] == "stainless"

        # set_default_query

        # completely overrides already set values
        copied = client.copy(set_default_query={})
        assert _get_params(copied) == {}

        copied = client.copy(set_default_query={"bar": "Robert"})
        assert _get_params(copied)["bar"] == "Robert"

        with pytest.raises(
            ValueError,
            # TODO: update
            match="`default_query` and `set_default_query` arguments are mutually exclusive",
        ):
            client.copy(set_default_query={}, default_query={"foo": "Bar"})

        client.close()

    def test_copy_signature(self, client: LandingAIADE) -> None:
        # ensure the same parameters that can be passed to the client are defined in the `.copy()` method
        init_signature = inspect.signature(
            # mypy doesn't like that we access the `__init__` property.
            client.__init__,  # type: ignore[misc]
        )
        copy_signature = inspect.signature(client.copy)
        exclude_params = {"transport", "proxies", "_strict_response_validation"}

        for name in init_signature.parameters.keys():
            if name in exclude_params:
                continue

            copy_param = copy_signature.parameters.get(name)
            assert copy_param is not None, f"copy() signature is missing the {name} param"

    def test_request_timeout(self, client: LandingAIADE) -> None:
        request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
        timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
        assert timeout == DEFAULT_TIMEOUT

        request = client._build_request(FinalRequestOptions(method="get", url="/foo", timeout=httpx2.Timeout(100.0)))
        timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
        assert timeout == httpx2.Timeout(100.0)

    def test_client_timeout_option(self) -> None:
        client = LandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, timeout=httpx2.Timeout(0)
        )

        request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
        timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
        assert timeout == httpx2.Timeout(0)

        client.close()

    def test_http_client_timeout_option(self) -> None:
        # custom timeout given to the httpx client should be used
        with httpx2.Client(timeout=None) as http_client:
            client = LandingAIADE(
                base_url=base_url, apikey=apikey, _strict_response_validation=True, http_client=http_client
            )

            request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
            timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
            assert timeout == httpx2.Timeout(None)

            client.close()

        # no timeout given to the httpx client should not use the httpx default
        with httpx2.Client() as http_client:
            client = LandingAIADE(
                base_url=base_url, apikey=apikey, _strict_response_validation=True, http_client=http_client
            )

            request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
            timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
            assert timeout == DEFAULT_TIMEOUT

            client.close()

        # explicitly passing the default timeout currently results in it being ignored
        with httpx2.Client(timeout=HTTPX_DEFAULT_TIMEOUT) as http_client:
            client = LandingAIADE(
                base_url=base_url, apikey=apikey, _strict_response_validation=True, http_client=http_client
            )

            request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
            timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
            assert timeout == DEFAULT_TIMEOUT  # our default

            client.close()

    async def test_invalid_http_client(self) -> None:
        with pytest.raises(TypeError, match="Invalid `http_client` arg"):
            async with httpx2.AsyncClient() as http_client:
                LandingAIADE(
                    base_url=base_url,
                    apikey=apikey,
                    _strict_response_validation=True,
                    http_client=cast(Any, http_client),
                )

    def test_default_headers_option(self) -> None:
        test_client = LandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, default_headers={"X-Foo": "bar"}
        )
        request = test_client._build_request(FinalRequestOptions(method="get", url="/foo"))
        assert request.headers.get("x-foo") == "bar"
        assert request.headers.get("x-stainless-lang") == "python"

        test_client2 = LandingAIADE(
            base_url=base_url,
            apikey=apikey,
            _strict_response_validation=True,
            default_headers={
                "X-Foo": "stainless",
                "X-Stainless-Lang": "my-overriding-header",
            },
        )
        request = test_client2._build_request(FinalRequestOptions(method="get", url="/foo"))
        assert request.headers.get("x-foo") == "stainless"
        assert request.headers.get("x-stainless-lang") == "my-overriding-header"

        test_client.close()
        test_client2.close()

    def test_validate_headers(self) -> None:
        client = LandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=True)
        request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
        assert request.headers.get("Authorization") == f"Bearer {apikey}"

        with pytest.raises(LandingAiadeError):
            with update_env(**{"VISION_AGENT_API_KEY": Omit()}):
                client2 = LandingAIADE(base_url=base_url, apikey=None, _strict_response_validation=True)
            _ = client2

    def test_default_query_option(self) -> None:
        client = LandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, default_query={"query_param": "bar"}
        )
        request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
        url = httpx2.URL(request.url)
        assert dict(url.params) == {"query_param": "bar"}

        request = client._build_request(
            FinalRequestOptions(
                method="get",
                url="/foo",
                params={"foo": "baz", "query_param": "overridden"},
            )
        )
        url = httpx2.URL(request.url)
        assert dict(url.params) == {"foo": "baz", "query_param": "overridden"}

        client.close()

    def test_hardcoded_query_params_in_url(self, client: LandingAIADE) -> None:
        request = client._build_request(FinalRequestOptions(method="get", url="/foo?beta=true"))
        url = httpx2.URL(request.url)
        assert dict(url.params) == {"beta": "true"}

        request = client._build_request(
            FinalRequestOptions(
                method="get",
                url="/foo?beta=true",
                params={"limit": "10", "page": "abc"},
            )
        )
        url = httpx2.URL(request.url)
        assert dict(url.params) == {"beta": "true", "limit": "10", "page": "abc"}

        request = client._build_request(
            FinalRequestOptions(
                method="get",
                url="/files/a%2Fb?beta=true",
                params={"limit": "10"},
            )
        )
        assert request.url.raw_path == b"/files/a%2Fb?beta=true&limit=10"

    def test_request_extra_json(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                json_data={"foo": "bar"},
                extra_json={"baz": False},
            ),
        )
        data = json.loads(request.content.decode("utf-8"))
        assert data == {"foo": "bar", "baz": False}

        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                extra_json={"baz": False},
            ),
        )
        data = json.loads(request.content.decode("utf-8"))
        assert data == {"baz": False}

        # `extra_json` takes priority over `json_data` when keys clash
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                json_data={"foo": "bar", "baz": True},
                extra_json={"baz": None},
            ),
        )
        data = json.loads(request.content.decode("utf-8"))
        assert data == {"foo": "bar", "baz": None}

    def test_request_extra_headers(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(extra_headers={"X-Foo": "Foo"}),
            ),
        )
        assert request.headers.get("X-Foo") == "Foo"

        # `extra_headers` takes priority over `default_headers` when keys clash
        request = client.with_options(default_headers={"X-Bar": "true"})._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(
                    extra_headers={"X-Bar": "false"},
                ),
            ),
        )
        assert request.headers.get("X-Bar") == "false"

    def test_request_extra_query(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(
                    extra_query={"my_query_param": "Foo"},
                ),
            ),
        )
        params = dict(request.url.params)
        assert params == {"my_query_param": "Foo"}

        # if both `query` and `extra_query` are given, they are merged
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(
                    query={"bar": "1"},
                    extra_query={"foo": "2"},
                ),
            ),
        )
        params = dict(request.url.params)
        assert params == {"bar": "1", "foo": "2"}

        # `extra_query` takes priority over `query` when keys clash
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(
                    query={"foo": "1"},
                    extra_query={"foo": "2"},
                ),
            ),
        )
        params = dict(request.url.params)
        assert params == {"foo": "2"}

    def test_multipart_repeating_array(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions.construct(
                method="post",
                url="/foo",
                headers={"Content-Type": "multipart/form-data; boundary=6b7ba517decee4a450543ea6ae821c82"},
                json_data={"array": ["foo", "bar"]},
                files=[("foo.txt", b"hello world")],
            )
        )

        assert request.read().split(b"\r\n") == [
            b"--6b7ba517decee4a450543ea6ae821c82",
            b'Content-Disposition: form-data; name="array[0]"',
            b"",
            b"foo",
            b"--6b7ba517decee4a450543ea6ae821c82",
            b'Content-Disposition: form-data; name="array[1]"',
            b"",
            b"bar",
            b"--6b7ba517decee4a450543ea6ae821c82",
            b'Content-Disposition: form-data; name="foo.txt"; filename="upload"',
            b"Content-Type: application/octet-stream",
            b"",
            b"hello world",
            b"--6b7ba517decee4a450543ea6ae821c82--",
            b"",
        ]

    @pytest.mark.mock_api(base_url=base_url)
    def test_binary_content_upload(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        mock_api.post("/upload").mock(side_effect=mirror_request_content)

        file_content = b"Hello, this is a test file."

        response = client.post(
            "/upload",
            content=file_content,
            cast_to=httpx2.Response,
            options={"headers": {"Content-Type": "application/octet-stream"}},
        )

        assert response.status_code == 200
        assert response.request.headers["Content-Type"] == "application/octet-stream"
        assert response.content == file_content

    def test_binary_content_upload_with_iterator(self) -> None:
        file_content = b"Hello, this is a test file."
        counter = Counter()
        iterator = _make_sync_iterator([file_content], counter=counter)

        def mock_handler(request: httpx2.Request) -> httpx2.Response:
            assert counter.value == 0, "the request body should not have been read"
            return httpx2.Response(200, content=request.read())

        with LandingAIADE(
            base_url=base_url,
            apikey=apikey,
            _strict_response_validation=True,
            http_client=httpx2.Client(transport=MockTransport(handler=mock_handler)),
        ) as client:
            response = client.post(
                "/upload",
                content=iterator,
                cast_to=httpx2.Response,
                options={"headers": {"Content-Type": "application/octet-stream"}},
            )

            assert response.status_code == 200
            assert response.request.headers["Content-Type"] == "application/octet-stream"
            assert response.content == file_content
            assert counter.value == 1

    @pytest.mark.mock_api(base_url=base_url)
    def test_binary_content_upload_with_body_is_deprecated(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        mock_api.post("/upload").mock(side_effect=mirror_request_content)

        file_content = b"Hello, this is a test file."

        with pytest.deprecated_call(
            match="Passing raw bytes as `body` is deprecated and will be removed in a future version. Please pass raw bytes via the `content` parameter instead."
        ):
            response = client.post(
                "/upload",
                body=file_content,
                cast_to=httpx2.Response,
                options={"headers": {"Content-Type": "application/octet-stream"}},
            )

        assert response.status_code == 200
        assert response.request.headers["Content-Type"] == "application/octet-stream"
        assert response.content == file_content

    @pytest.mark.mock_api(base_url=base_url)
    def test_basic_union_response(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        class Model1(BaseModel):
            name: str

        class Model2(BaseModel):
            foo: str

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, json={"foo": "bar"}))

        response = client.get("/foo", cast_to=cast(Any, Union[Model1, Model2]))
        assert isinstance(response, Model2)
        assert response.foo == "bar"

    @pytest.mark.mock_api(base_url=base_url)
    def test_union_response_different_types(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        """Union of objects with the same field name using a different type"""

        class Model1(BaseModel):
            foo: int

        class Model2(BaseModel):
            foo: str

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, json={"foo": "bar"}))

        response = client.get("/foo", cast_to=cast(Any, Union[Model1, Model2]))
        assert isinstance(response, Model2)
        assert response.foo == "bar"

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, json={"foo": 1}))

        response = client.get("/foo", cast_to=cast(Any, Union[Model1, Model2]))
        assert isinstance(response, Model1)
        assert response.foo == 1

    @pytest.mark.mock_api(base_url=base_url)
    def test_non_application_json_content_type_for_json_data(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        """
        Response that sets Content-Type to something other than application/json but returns json data
        """

        class Model(BaseModel):
            foo: int

        mock_api.get("/foo").mock(
            return_value=httpx2.Response(
                200,
                content=json.dumps({"foo": 2}),
                headers={"Content-Type": "application/text"},
            )
        )

        response = client.get("/foo", cast_to=Model)
        assert isinstance(response, Model)
        assert response.foo == 2

    def test_base_url_setter(self) -> None:
        client = LandingAIADE(base_url="https://example.com/from_init", apikey=apikey, _strict_response_validation=True)
        assert client.base_url == "https://example.com/from_init/"

        client.base_url = "https://example.com/from_setter"  # type: ignore[assignment]

        assert client.base_url == "https://example.com/from_setter/"

        client.close()

    def test_base_url_env(self) -> None:
        with update_env(LANDINGAI_ADE_BASE_URL="http://localhost:5000/from/env"):
            client = LandingAIADE(apikey=apikey, _strict_response_validation=True)
            assert client.base_url == "http://localhost:5000/from/env/"

        # explicit environment arg requires explicitness
        with update_env(LANDINGAI_ADE_BASE_URL="http://localhost:5000/from/env"):
            with pytest.raises(ValueError, match=r"you must pass base_url=None"):
                LandingAIADE(apikey=apikey, _strict_response_validation=True, environment="production")

            client = LandingAIADE(
                base_url=None, apikey=apikey, _strict_response_validation=True, environment="production"
            )
            assert str(client.base_url).startswith("https://api.va.landing.ai")

            client.close()

    @pytest.mark.parametrize(
        "client",
        [
            LandingAIADE(
                base_url="http://localhost:5000/custom/path/", apikey=apikey, _strict_response_validation=True
            ),
            LandingAIADE(
                base_url="http://localhost:5000/custom/path/",
                apikey=apikey,
                _strict_response_validation=True,
                http_client=httpx2.Client(),
            ),
        ],
        ids=["standard", "custom http client"],
    )
    def test_base_url_trailing_slash(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                json_data={"foo": "bar"},
            ),
        )
        assert request.url == "http://localhost:5000/custom/path/foo"
        client.close()

    @pytest.mark.parametrize(
        "client",
        [
            LandingAIADE(
                base_url="http://localhost:5000/custom/path/", apikey=apikey, _strict_response_validation=True
            ),
            LandingAIADE(
                base_url="http://localhost:5000/custom/path/",
                apikey=apikey,
                _strict_response_validation=True,
                http_client=httpx2.Client(),
            ),
        ],
        ids=["standard", "custom http client"],
    )
    def test_base_url_no_trailing_slash(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                json_data={"foo": "bar"},
            ),
        )
        assert request.url == "http://localhost:5000/custom/path/foo"
        client.close()

    @pytest.mark.parametrize(
        "client",
        [
            LandingAIADE(
                base_url="http://localhost:5000/custom/path/", apikey=apikey, _strict_response_validation=True
            ),
            LandingAIADE(
                base_url="http://localhost:5000/custom/path/",
                apikey=apikey,
                _strict_response_validation=True,
                http_client=httpx2.Client(),
            ),
        ],
        ids=["standard", "custom http client"],
    )
    def test_absolute_request_url(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="https://myapi.com/foo",
                json_data={"foo": "bar"},
            ),
        )
        assert request.url == "https://myapi.com/foo"
        client.close()

    def test_copied_client_does_not_close_http(self) -> None:
        test_client = LandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=True)
        assert not test_client.is_closed()

        copied = test_client.copy()
        assert copied is not test_client

        del copied

        assert not test_client.is_closed()

    def test_client_context_manager(self) -> None:
        test_client = LandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=True)
        with test_client as c2:
            assert c2 is test_client
            assert not c2.is_closed()
            assert not test_client.is_closed()
        assert test_client.is_closed()

    @pytest.mark.mock_api(base_url=base_url)
    def test_client_response_validation_error(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        class Model(BaseModel):
            foo: str

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, json={"foo": {"invalid": True}}))

        with pytest.raises(APIResponseValidationError) as exc:
            client.get("/foo", cast_to=Model)

        assert isinstance(exc.value.__cause__, ValidationError)

    def test_client_max_retries_validation(self) -> None:
        with pytest.raises(TypeError, match=r"max_retries cannot be None"):
            LandingAIADE(
                base_url=base_url, apikey=apikey, _strict_response_validation=True, max_retries=cast(Any, None)
            )

    @pytest.mark.mock_api(base_url=base_url)
    def test_received_text_for_expected_json(self, mock_api: MockAPI) -> None:
        class Model(BaseModel):
            name: str

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, text="my-custom-format"))

        strict_client = LandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=True)

        with pytest.raises(APIResponseValidationError):
            strict_client.get("/foo", cast_to=Model)

        non_strict_client = LandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=False)

        response = non_strict_client.get("/foo", cast_to=Model)
        assert isinstance(response, str)  # type: ignore[unreachable]

        strict_client.close()
        non_strict_client.close()

    @pytest.mark.parametrize(
        "remaining_retries,retry_after,timeout",
        [
            [3, "20", 20],
            [3, "0", 0.5],
            [3, "-10", 0.5],
            [3, "60", 60],
            [3, "61", 0.5],
            [3, "Fri, 29 Sep 2023 16:26:57 GMT", 20],
            [3, "Fri, 29 Sep 2023 16:26:37 GMT", 0.5],
            [3, "Fri, 29 Sep 2023 16:26:27 GMT", 0.5],
            [3, "Fri, 29 Sep 2023 16:27:37 GMT", 60],
            [3, "Fri, 29 Sep 2023 16:27:38 GMT", 0.5],
            [3, "99999999999999999999999999999999999", 0.5],
            [3, "Zun, 29 Sep 2023 16:26:27 GMT", 0.5],
            [3, "", 0.5],
            [2, "", 0.5 * 2.0],
            [1, "", 0.5 * 4.0],
            [-1100, "", 8],  # test large number potentially overflowing
        ],
    )
    @mock.patch("time.time", mock.MagicMock(return_value=1696004797))
    def test_parse_retry_after_header(
        self, remaining_retries: int, retry_after: str, timeout: float, client: LandingAIADE
    ) -> None:
        headers = httpx2.Headers({"retry-after": retry_after})
        options = FinalRequestOptions(method="get", url="/foo", max_retries=3)
        calculated = client._calculate_retry_timeout(remaining_retries, options, headers)
        assert calculated == pytest.approx(timeout, 0.5 * 0.875)  # pyright: ignore[reportUnknownMemberType]

    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    def test_retrying_timeout_errors_doesnt_leak(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        mock_api.post("/v1/ade/parse").mock(side_effect=httpx2.TimeoutException("Test timeout error"))

        with pytest.raises(APITimeoutError):
            client.with_streaming_response.parse().__enter__()

        assert _get_open_connections(client) == 0

    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    def test_retrying_status_errors_doesnt_leak(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        mock_api.post("/v1/ade/parse").mock(return_value=httpx2.Response(500))

        with pytest.raises(APIStatusError):
            client.with_streaming_response.parse().__enter__()
        assert _get_open_connections(client) == 0

    @pytest.mark.parametrize("failures_before_success", [0, 2, 4])
    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    @pytest.mark.parametrize("failure_mode", ["status", "exception"])
    def test_retries_taken(
        self,
        client: LandingAIADE,
        failures_before_success: int,
        failure_mode: Literal["status", "exception"],
        mock_api: MockAPI,
    ) -> None:
        client = client.with_options(max_retries=4)

        nb_retries = 0

        def retry_handler(_request: httpx2.Request) -> httpx2.Response:
            nonlocal nb_retries
            if nb_retries < failures_before_success:
                nb_retries += 1
                if failure_mode == "exception":
                    raise RuntimeError("oops")
                return httpx2.Response(500)
            return httpx2.Response(200)

        mock_api.post("/v1/ade/parse").mock(side_effect=retry_handler)

        response = client.with_raw_response.parse()

        assert response.retries_taken == failures_before_success
        assert int(response.http_request.headers["x-stainless-retry-count"]) == failures_before_success

    @pytest.mark.parametrize("failures_before_success", [0, 2, 4])
    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    def test_omit_retry_count_header(
        self, client: LandingAIADE, failures_before_success: int, mock_api: MockAPI
    ) -> None:
        client = client.with_options(max_retries=4)

        nb_retries = 0

        def retry_handler(_request: httpx2.Request) -> httpx2.Response:
            nonlocal nb_retries
            if nb_retries < failures_before_success:
                nb_retries += 1
                return httpx2.Response(500)
            return httpx2.Response(200)

        mock_api.post("/v1/ade/parse").mock(side_effect=retry_handler)

        response = client.with_raw_response.parse(extra_headers={"x-stainless-retry-count": Omit()})

        assert len(response.http_request.headers.get_list("x-stainless-retry-count")) == 0

    @pytest.mark.parametrize("failures_before_success", [0, 2, 4])
    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    def test_overwrite_retry_count_header(
        self, client: LandingAIADE, failures_before_success: int, mock_api: MockAPI
    ) -> None:
        client = client.with_options(max_retries=4)

        nb_retries = 0

        def retry_handler(_request: httpx2.Request) -> httpx2.Response:
            nonlocal nb_retries
            if nb_retries < failures_before_success:
                nb_retries += 1
                return httpx2.Response(500)
            return httpx2.Response(200)

        mock_api.post("/v1/ade/parse").mock(side_effect=retry_handler)

        response = client.with_raw_response.parse(extra_headers={"x-stainless-retry-count": "42"})

        assert response.http_request.headers.get("x-stainless-retry-count") == "42"

    def test_proxy_environment_variables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Test that the proxy environment variables are set correctly
        monkeypatch.setenv("HTTPS_PROXY", "https://example.org")
        # Delete in case our environment has any proxy env vars set
        monkeypatch.delenv("HTTP_PROXY", raising=False)
        monkeypatch.delenv("ALL_PROXY", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("http_proxy", raising=False)
        monkeypatch.delenv("https_proxy", raising=False)
        monkeypatch.delenv("all_proxy", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)

        client = DefaultHttpxClient()

        mounts = tuple(client._mounts.items())
        assert len(mounts) == 1
        assert mounts[0][0].pattern == "https://"

    @pytest.mark.filterwarnings("ignore:.*deprecated.*:DeprecationWarning")
    def test_default_client_creation(self) -> None:
        # Ensure that the client can be initialized without any exceptions
        DefaultHttpxClient(
            verify=True,
            cert=None,
            trust_env=True,
            http1=True,
            http2=False,
            limits=httpx2.Limits(max_connections=100, max_keepalive_connections=20),
        )

    @pytest.mark.mock_api(base_url=base_url)
    def test_follow_redirects(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        # Test that the default follow_redirects=True allows following redirects
        mock_api.post("/redirect").mock(
            return_value=httpx2.Response(302, headers={"Location": f"{base_url}/redirected"})
        )
        mock_api.get("/redirected").mock(return_value=httpx2.Response(200, json={"status": "ok"}))

        response = client.post("/redirect", body={"key": "value"}, cast_to=httpx2.Response)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    @pytest.mark.mock_api(base_url=base_url)
    def test_follow_redirects_disabled(self, mock_api: MockAPI, client: LandingAIADE) -> None:
        # Test that follow_redirects=False prevents following redirects
        mock_api.post("/redirect").mock(
            return_value=httpx2.Response(302, headers={"Location": f"{base_url}/redirected"})
        )

        with pytest.raises(APIStatusError) as exc_info:
            client.post(
                "/redirect", body={"key": "value"}, options={"follow_redirects": False}, cast_to=httpx2.Response
            )

        assert exc_info.value.response.status_code == 302
        assert exc_info.value.response.headers["Location"] == f"{base_url}/redirected"


class TestAsyncLandingAiade:
    @pytest.mark.mock_api(base_url=base_url)
    async def test_raw_response(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        mock_api.post("/foo").mock(return_value=httpx2.Response(200, json={"foo": "bar"}))

        response = await async_client.post("/foo", cast_to=httpx2.Response)
        assert response.status_code == 200
        assert isinstance(response, httpx2.Response)
        assert response.json() == {"foo": "bar"}

    @pytest.mark.mock_api(base_url=base_url)
    async def test_raw_response_for_binary(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        mock_api.post("/foo").mock(
            return_value=httpx2.Response(200, headers={"Content-Type": "application/binary"}, content='{"foo": "bar"}')
        )

        response = await async_client.post("/foo", cast_to=httpx2.Response)
        assert response.status_code == 200
        assert isinstance(response, httpx2.Response)
        assert response.json() == {"foo": "bar"}

    def test_copy(self, async_client: AsyncLandingAIADE) -> None:
        copied = async_client.copy()
        assert id(copied) != id(async_client)

        copied = async_client.copy(apikey="another My Apikey")
        assert copied.apikey == "another My Apikey"
        assert async_client.apikey == "My Apikey"

    def test_copy_default_options(self, async_client: AsyncLandingAIADE) -> None:
        # options that have a default are overridden correctly
        copied = async_client.copy(max_retries=7)
        assert copied.max_retries == 7
        assert async_client.max_retries == 2

        copied2 = copied.copy(max_retries=6)
        assert copied2.max_retries == 6
        assert copied.max_retries == 7

        # timeout
        assert isinstance(async_client.timeout, httpx2.Timeout)
        copied = async_client.copy(timeout=None)
        assert copied.timeout is None
        assert isinstance(async_client.timeout, httpx2.Timeout)

    async def test_copy_default_headers(self) -> None:
        client = AsyncLandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, default_headers={"X-Foo": "bar"}
        )
        assert client.default_headers["X-Foo"] == "bar"

        # does not override the already given value when not specified
        copied = client.copy()
        assert copied.default_headers["X-Foo"] == "bar"

        # merges already given headers
        copied = client.copy(default_headers={"X-Bar": "stainless"})
        assert copied.default_headers["X-Foo"] == "bar"
        assert copied.default_headers["X-Bar"] == "stainless"

        # uses new values for any already given headers
        copied = client.copy(default_headers={"X-Foo": "stainless"})
        assert copied.default_headers["X-Foo"] == "stainless"

        # set_default_headers

        # completely overrides already set values
        copied = client.copy(set_default_headers={})
        assert copied.default_headers.get("X-Foo") is None

        copied = client.copy(set_default_headers={"X-Bar": "Robert"})
        assert copied.default_headers["X-Bar"] == "Robert"

        with pytest.raises(
            ValueError,
            match="`default_headers` and `set_default_headers` arguments are mutually exclusive",
        ):
            client.copy(set_default_headers={}, default_headers={"X-Foo": "Bar"})
        await client.close()

    async def test_copy_default_query(self) -> None:
        client = AsyncLandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, default_query={"foo": "bar"}
        )
        assert _get_params(client)["foo"] == "bar"

        # does not override the already given value when not specified
        copied = client.copy()
        assert _get_params(copied)["foo"] == "bar"

        # merges already given params
        copied = client.copy(default_query={"bar": "stainless"})
        params = _get_params(copied)
        assert params["foo"] == "bar"
        assert params["bar"] == "stainless"

        # uses new values for any already given headers
        copied = client.copy(default_query={"foo": "stainless"})
        assert _get_params(copied)["foo"] == "stainless"

        # set_default_query

        # completely overrides already set values
        copied = client.copy(set_default_query={})
        assert _get_params(copied) == {}

        copied = client.copy(set_default_query={"bar": "Robert"})
        assert _get_params(copied)["bar"] == "Robert"

        with pytest.raises(
            ValueError,
            # TODO: update
            match="`default_query` and `set_default_query` arguments are mutually exclusive",
        ):
            client.copy(set_default_query={}, default_query={"foo": "Bar"})

        await client.close()

    def test_copy_signature(self, async_client: AsyncLandingAIADE) -> None:
        # ensure the same parameters that can be passed to the client are defined in the `.copy()` method
        init_signature = inspect.signature(
            # mypy doesn't like that we access the `__init__` property.
            async_client.__init__,  # type: ignore[misc]
        )
        copy_signature = inspect.signature(async_client.copy)
        exclude_params = {"transport", "proxies", "_strict_response_validation"}

        for name in init_signature.parameters.keys():
            if name in exclude_params:
                continue

            copy_param = copy_signature.parameters.get(name)
            assert copy_param is not None, f"copy() signature is missing the {name} param"

    async def test_request_timeout(self, async_client: AsyncLandingAIADE) -> None:
        request = async_client._build_request(FinalRequestOptions(method="get", url="/foo"))
        timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
        assert timeout == DEFAULT_TIMEOUT

        request = async_client._build_request(
            FinalRequestOptions(method="get", url="/foo", timeout=httpx2.Timeout(100.0))
        )
        timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
        assert timeout == httpx2.Timeout(100.0)

    async def test_client_timeout_option(self) -> None:
        client = AsyncLandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, timeout=httpx2.Timeout(0)
        )

        request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
        timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
        assert timeout == httpx2.Timeout(0)

        await client.close()

    async def test_http_client_timeout_option(self) -> None:
        # custom timeout given to the httpx client should be used
        async with httpx2.AsyncClient(timeout=None) as http_client:
            client = AsyncLandingAIADE(
                base_url=base_url, apikey=apikey, _strict_response_validation=True, http_client=http_client
            )

            request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
            timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
            assert timeout == httpx2.Timeout(None)

            await client.close()

        # no timeout given to the httpx client should not use the httpx default
        async with httpx2.AsyncClient() as http_client:
            client = AsyncLandingAIADE(
                base_url=base_url, apikey=apikey, _strict_response_validation=True, http_client=http_client
            )

            request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
            timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
            assert timeout == DEFAULT_TIMEOUT

            await client.close()

        # explicitly passing the default timeout currently results in it being ignored
        async with httpx2.AsyncClient(timeout=HTTPX_DEFAULT_TIMEOUT) as http_client:
            client = AsyncLandingAIADE(
                base_url=base_url, apikey=apikey, _strict_response_validation=True, http_client=http_client
            )

            request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
            timeout = httpx2.Timeout(**request.extensions["timeout"])  # type: ignore
            assert timeout == DEFAULT_TIMEOUT  # our default

            await client.close()

    def test_invalid_http_client(self) -> None:
        with pytest.raises(TypeError, match="Invalid `http_client` arg"):
            with httpx2.Client() as http_client:
                AsyncLandingAIADE(
                    base_url=base_url,
                    apikey=apikey,
                    _strict_response_validation=True,
                    http_client=cast(Any, http_client),
                )

    async def test_default_headers_option(self) -> None:
        test_client = AsyncLandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, default_headers={"X-Foo": "bar"}
        )
        request = test_client._build_request(FinalRequestOptions(method="get", url="/foo"))
        assert request.headers.get("x-foo") == "bar"
        assert request.headers.get("x-stainless-lang") == "python"

        test_client2 = AsyncLandingAIADE(
            base_url=base_url,
            apikey=apikey,
            _strict_response_validation=True,
            default_headers={
                "X-Foo": "stainless",
                "X-Stainless-Lang": "my-overriding-header",
            },
        )
        request = test_client2._build_request(FinalRequestOptions(method="get", url="/foo"))
        assert request.headers.get("x-foo") == "stainless"
        assert request.headers.get("x-stainless-lang") == "my-overriding-header"

        await test_client.close()
        await test_client2.close()

    def test_validate_headers(self) -> None:
        client = AsyncLandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=True)
        request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
        assert request.headers.get("Authorization") == f"Bearer {apikey}"

        with pytest.raises(LandingAiadeError):
            with update_env(**{"VISION_AGENT_API_KEY": Omit()}):
                client2 = AsyncLandingAIADE(base_url=base_url, apikey=None, _strict_response_validation=True)
            _ = client2

    async def test_default_query_option(self) -> None:
        client = AsyncLandingAIADE(
            base_url=base_url, apikey=apikey, _strict_response_validation=True, default_query={"query_param": "bar"}
        )
        request = client._build_request(FinalRequestOptions(method="get", url="/foo"))
        url = httpx2.URL(request.url)
        assert dict(url.params) == {"query_param": "bar"}

        request = client._build_request(
            FinalRequestOptions(
                method="get",
                url="/foo",
                params={"foo": "baz", "query_param": "overridden"},
            )
        )
        url = httpx2.URL(request.url)
        assert dict(url.params) == {"foo": "baz", "query_param": "overridden"}

        await client.close()

    async def test_hardcoded_query_params_in_url(self, async_client: AsyncLandingAIADE) -> None:
        request = async_client._build_request(FinalRequestOptions(method="get", url="/foo?beta=true"))
        url = httpx2.URL(request.url)
        assert dict(url.params) == {"beta": "true"}

        request = async_client._build_request(
            FinalRequestOptions(
                method="get",
                url="/foo?beta=true",
                params={"limit": "10", "page": "abc"},
            )
        )
        url = httpx2.URL(request.url)
        assert dict(url.params) == {"beta": "true", "limit": "10", "page": "abc"}

        request = async_client._build_request(
            FinalRequestOptions(
                method="get",
                url="/files/a%2Fb?beta=true",
                params={"limit": "10"},
            )
        )
        assert request.url.raw_path == b"/files/a%2Fb?beta=true&limit=10"

    def test_request_extra_json(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                json_data={"foo": "bar"},
                extra_json={"baz": False},
            ),
        )
        data = json.loads(request.content.decode("utf-8"))
        assert data == {"foo": "bar", "baz": False}

        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                extra_json={"baz": False},
            ),
        )
        data = json.loads(request.content.decode("utf-8"))
        assert data == {"baz": False}

        # `extra_json` takes priority over `json_data` when keys clash
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                json_data={"foo": "bar", "baz": True},
                extra_json={"baz": None},
            ),
        )
        data = json.loads(request.content.decode("utf-8"))
        assert data == {"foo": "bar", "baz": None}

    def test_request_extra_headers(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(extra_headers={"X-Foo": "Foo"}),
            ),
        )
        assert request.headers.get("X-Foo") == "Foo"

        # `extra_headers` takes priority over `default_headers` when keys clash
        request = client.with_options(default_headers={"X-Bar": "true"})._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(
                    extra_headers={"X-Bar": "false"},
                ),
            ),
        )
        assert request.headers.get("X-Bar") == "false"

    def test_request_extra_query(self, client: LandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(
                    extra_query={"my_query_param": "Foo"},
                ),
            ),
        )
        params = dict(request.url.params)
        assert params == {"my_query_param": "Foo"}

        # if both `query` and `extra_query` are given, they are merged
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(
                    query={"bar": "1"},
                    extra_query={"foo": "2"},
                ),
            ),
        )
        params = dict(request.url.params)
        assert params == {"bar": "1", "foo": "2"}

        # `extra_query` takes priority over `query` when keys clash
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                **make_request_options(
                    query={"foo": "1"},
                    extra_query={"foo": "2"},
                ),
            ),
        )
        params = dict(request.url.params)
        assert params == {"foo": "2"}

    def test_multipart_repeating_array(self, async_client: AsyncLandingAIADE) -> None:
        request = async_client._build_request(
            FinalRequestOptions.construct(
                method="post",
                url="/foo",
                headers={"Content-Type": "multipart/form-data; boundary=6b7ba517decee4a450543ea6ae821c82"},
                json_data={"array": ["foo", "bar"]},
                files=[("foo.txt", b"hello world")],
            )
        )

        assert request.read().split(b"\r\n") == [
            b"--6b7ba517decee4a450543ea6ae821c82",
            b'Content-Disposition: form-data; name="array[0]"',
            b"",
            b"foo",
            b"--6b7ba517decee4a450543ea6ae821c82",
            b'Content-Disposition: form-data; name="array[1]"',
            b"",
            b"bar",
            b"--6b7ba517decee4a450543ea6ae821c82",
            b'Content-Disposition: form-data; name="foo.txt"; filename="upload"',
            b"Content-Type: application/octet-stream",
            b"",
            b"hello world",
            b"--6b7ba517decee4a450543ea6ae821c82--",
            b"",
        ]

    @pytest.mark.mock_api(base_url=base_url)
    async def test_binary_content_upload(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        mock_api.post("/upload").mock(side_effect=mirror_request_content)

        file_content = b"Hello, this is a test file."

        response = await async_client.post(
            "/upload",
            content=file_content,
            cast_to=httpx2.Response,
            options={"headers": {"Content-Type": "application/octet-stream"}},
        )

        assert response.status_code == 200
        assert response.request.headers["Content-Type"] == "application/octet-stream"
        assert response.content == file_content

    async def test_binary_content_upload_with_asynciterator(self) -> None:
        file_content = b"Hello, this is a test file."
        counter = Counter()
        iterator = _make_async_iterator([file_content], counter=counter)

        async def mock_handler(request: httpx2.Request) -> httpx2.Response:
            assert counter.value == 0, "the request body should not have been read"
            return httpx2.Response(200, content=await request.aread())

        async with AsyncLandingAIADE(
            base_url=base_url,
            apikey=apikey,
            _strict_response_validation=True,
            http_client=httpx2.AsyncClient(transport=MockTransport(handler=mock_handler)),
        ) as client:
            response = await client.post(
                "/upload",
                content=iterator,
                cast_to=httpx2.Response,
                options={"headers": {"Content-Type": "application/octet-stream"}},
            )

            assert response.status_code == 200
            assert response.request.headers["Content-Type"] == "application/octet-stream"
            assert response.content == file_content
            assert counter.value == 1

    @pytest.mark.mock_api(base_url=base_url)
    async def test_binary_content_upload_with_body_is_deprecated(
        self, mock_api: MockAPI, async_client: AsyncLandingAIADE
    ) -> None:
        mock_api.post("/upload").mock(side_effect=mirror_request_content)

        file_content = b"Hello, this is a test file."

        with pytest.deprecated_call(
            match="Passing raw bytes as `body` is deprecated and will be removed in a future version. Please pass raw bytes via the `content` parameter instead."
        ):
            response = await async_client.post(
                "/upload",
                body=file_content,
                cast_to=httpx2.Response,
                options={"headers": {"Content-Type": "application/octet-stream"}},
            )

        assert response.status_code == 200
        assert response.request.headers["Content-Type"] == "application/octet-stream"
        assert response.content == file_content

    @pytest.mark.mock_api(base_url=base_url)
    async def test_basic_union_response(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        class Model1(BaseModel):
            name: str

        class Model2(BaseModel):
            foo: str

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, json={"foo": "bar"}))

        response = await async_client.get("/foo", cast_to=cast(Any, Union[Model1, Model2]))
        assert isinstance(response, Model2)
        assert response.foo == "bar"

    @pytest.mark.mock_api(base_url=base_url)
    async def test_union_response_different_types(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        """Union of objects with the same field name using a different type"""

        class Model1(BaseModel):
            foo: int

        class Model2(BaseModel):
            foo: str

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, json={"foo": "bar"}))

        response = await async_client.get("/foo", cast_to=cast(Any, Union[Model1, Model2]))
        assert isinstance(response, Model2)
        assert response.foo == "bar"

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, json={"foo": 1}))

        response = await async_client.get("/foo", cast_to=cast(Any, Union[Model1, Model2]))
        assert isinstance(response, Model1)
        assert response.foo == 1

    @pytest.mark.mock_api(base_url=base_url)
    async def test_non_application_json_content_type_for_json_data(
        self, mock_api: MockAPI, async_client: AsyncLandingAIADE
    ) -> None:
        """
        Response that sets Content-Type to something other than application/json but returns json data
        """

        class Model(BaseModel):
            foo: int

        mock_api.get("/foo").mock(
            return_value=httpx2.Response(
                200,
                content=json.dumps({"foo": 2}),
                headers={"Content-Type": "application/text"},
            )
        )

        response = await async_client.get("/foo", cast_to=Model)
        assert isinstance(response, Model)
        assert response.foo == 2

    async def test_base_url_setter(self) -> None:
        client = AsyncLandingAIADE(
            base_url="https://example.com/from_init", apikey=apikey, _strict_response_validation=True
        )
        assert client.base_url == "https://example.com/from_init/"

        client.base_url = "https://example.com/from_setter"  # type: ignore[assignment]

        assert client.base_url == "https://example.com/from_setter/"

        await client.close()

    async def test_base_url_env(self) -> None:
        with update_env(LANDINGAI_ADE_BASE_URL="http://localhost:5000/from/env"):
            client = AsyncLandingAIADE(apikey=apikey, _strict_response_validation=True)
            assert client.base_url == "http://localhost:5000/from/env/"

        # explicit environment arg requires explicitness
        with update_env(LANDINGAI_ADE_BASE_URL="http://localhost:5000/from/env"):
            with pytest.raises(ValueError, match=r"you must pass base_url=None"):
                AsyncLandingAIADE(apikey=apikey, _strict_response_validation=True, environment="production")

            client = AsyncLandingAIADE(
                base_url=None, apikey=apikey, _strict_response_validation=True, environment="production"
            )
            assert str(client.base_url).startswith("https://api.va.landing.ai")

            await client.close()

    @pytest.mark.parametrize(
        "client",
        [
            AsyncLandingAIADE(
                base_url="http://localhost:5000/custom/path/", apikey=apikey, _strict_response_validation=True
            ),
            AsyncLandingAIADE(
                base_url="http://localhost:5000/custom/path/",
                apikey=apikey,
                _strict_response_validation=True,
                http_client=httpx2.AsyncClient(),
            ),
        ],
        ids=["standard", "custom http client"],
    )
    async def test_base_url_trailing_slash(self, client: AsyncLandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                json_data={"foo": "bar"},
            ),
        )
        assert request.url == "http://localhost:5000/custom/path/foo"
        await client.close()

    @pytest.mark.parametrize(
        "client",
        [
            AsyncLandingAIADE(
                base_url="http://localhost:5000/custom/path/", apikey=apikey, _strict_response_validation=True
            ),
            AsyncLandingAIADE(
                base_url="http://localhost:5000/custom/path/",
                apikey=apikey,
                _strict_response_validation=True,
                http_client=httpx2.AsyncClient(),
            ),
        ],
        ids=["standard", "custom http client"],
    )
    async def test_base_url_no_trailing_slash(self, client: AsyncLandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="/foo",
                json_data={"foo": "bar"},
            ),
        )
        assert request.url == "http://localhost:5000/custom/path/foo"
        await client.close()

    @pytest.mark.parametrize(
        "client",
        [
            AsyncLandingAIADE(
                base_url="http://localhost:5000/custom/path/", apikey=apikey, _strict_response_validation=True
            ),
            AsyncLandingAIADE(
                base_url="http://localhost:5000/custom/path/",
                apikey=apikey,
                _strict_response_validation=True,
                http_client=httpx2.AsyncClient(),
            ),
        ],
        ids=["standard", "custom http client"],
    )
    async def test_absolute_request_url(self, client: AsyncLandingAIADE) -> None:
        request = client._build_request(
            FinalRequestOptions(
                method="post",
                url="https://myapi.com/foo",
                json_data={"foo": "bar"},
            ),
        )
        assert request.url == "https://myapi.com/foo"
        await client.close()

    async def test_copied_client_does_not_close_http(self) -> None:
        test_client = AsyncLandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=True)
        assert not test_client.is_closed()

        copied = test_client.copy()
        assert copied is not test_client

        del copied

        await asyncio.sleep(0.2)
        assert not test_client.is_closed()

    async def test_client_context_manager(self) -> None:
        test_client = AsyncLandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=True)
        async with test_client as c2:
            assert c2 is test_client
            assert not c2.is_closed()
            assert not test_client.is_closed()
        assert test_client.is_closed()

    @pytest.mark.mock_api(base_url=base_url)
    async def test_client_response_validation_error(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        class Model(BaseModel):
            foo: str

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, json={"foo": {"invalid": True}}))

        with pytest.raises(APIResponseValidationError) as exc:
            await async_client.get("/foo", cast_to=Model)

        assert isinstance(exc.value.__cause__, ValidationError)

    async def test_client_max_retries_validation(self) -> None:
        with pytest.raises(TypeError, match=r"max_retries cannot be None"):
            AsyncLandingAIADE(
                base_url=base_url, apikey=apikey, _strict_response_validation=True, max_retries=cast(Any, None)
            )

    @pytest.mark.mock_api(base_url=base_url)
    async def test_received_text_for_expected_json(self, mock_api: MockAPI) -> None:
        class Model(BaseModel):
            name: str

        mock_api.get("/foo").mock(return_value=httpx2.Response(200, text="my-custom-format"))

        strict_client = AsyncLandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=True)

        with pytest.raises(APIResponseValidationError):
            await strict_client.get("/foo", cast_to=Model)

        non_strict_client = AsyncLandingAIADE(base_url=base_url, apikey=apikey, _strict_response_validation=False)

        response = await non_strict_client.get("/foo", cast_to=Model)
        assert isinstance(response, str)  # type: ignore[unreachable]

        await strict_client.close()
        await non_strict_client.close()

    @pytest.mark.parametrize(
        "remaining_retries,retry_after,timeout",
        [
            [3, "20", 20],
            [3, "0", 0.5],
            [3, "-10", 0.5],
            [3, "60", 60],
            [3, "61", 0.5],
            [3, "Fri, 29 Sep 2023 16:26:57 GMT", 20],
            [3, "Fri, 29 Sep 2023 16:26:37 GMT", 0.5],
            [3, "Fri, 29 Sep 2023 16:26:27 GMT", 0.5],
            [3, "Fri, 29 Sep 2023 16:27:37 GMT", 60],
            [3, "Fri, 29 Sep 2023 16:27:38 GMT", 0.5],
            [3, "99999999999999999999999999999999999", 0.5],
            [3, "Zun, 29 Sep 2023 16:26:27 GMT", 0.5],
            [3, "", 0.5],
            [2, "", 0.5 * 2.0],
            [1, "", 0.5 * 4.0],
            [-1100, "", 8],  # test large number potentially overflowing
        ],
    )
    @mock.patch("time.time", mock.MagicMock(return_value=1696004797))
    async def test_parse_retry_after_header(
        self, remaining_retries: int, retry_after: str, timeout: float, async_client: AsyncLandingAIADE
    ) -> None:
        headers = httpx2.Headers({"retry-after": retry_after})
        options = FinalRequestOptions(method="get", url="/foo", max_retries=3)
        calculated = async_client._calculate_retry_timeout(remaining_retries, options, headers)
        assert calculated == pytest.approx(timeout, 0.5 * 0.875)  # pyright: ignore[reportUnknownMemberType]

    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    async def test_retrying_timeout_errors_doesnt_leak(
        self, mock_api: MockAPI, async_client: AsyncLandingAIADE
    ) -> None:
        mock_api.post("/v1/ade/parse").mock(side_effect=httpx2.TimeoutException("Test timeout error"))

        with pytest.raises(APITimeoutError):
            await async_client.with_streaming_response.parse().__aenter__()

        assert _get_open_connections(async_client) == 0

    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    async def test_retrying_status_errors_doesnt_leak(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        mock_api.post("/v1/ade/parse").mock(return_value=httpx2.Response(500))

        with pytest.raises(APIStatusError):
            await async_client.with_streaming_response.parse().__aenter__()
        assert _get_open_connections(async_client) == 0

    @pytest.mark.parametrize("failures_before_success", [0, 2, 4])
    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    @pytest.mark.parametrize("failure_mode", ["status", "exception"])
    async def test_retries_taken(
        self,
        async_client: AsyncLandingAIADE,
        failures_before_success: int,
        failure_mode: Literal["status", "exception"],
        mock_api: MockAPI,
    ) -> None:
        client = async_client.with_options(max_retries=4)

        nb_retries = 0

        def retry_handler(_request: httpx2.Request) -> httpx2.Response:
            nonlocal nb_retries
            if nb_retries < failures_before_success:
                nb_retries += 1
                if failure_mode == "exception":
                    raise RuntimeError("oops")
                return httpx2.Response(500)
            return httpx2.Response(200)

        mock_api.post("/v1/ade/parse").mock(side_effect=retry_handler)

        response = await client.with_raw_response.parse()

        assert response.retries_taken == failures_before_success
        assert int(response.http_request.headers["x-stainless-retry-count"]) == failures_before_success

    @pytest.mark.parametrize("failures_before_success", [0, 2, 4])
    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    async def test_omit_retry_count_header(
        self, async_client: AsyncLandingAIADE, failures_before_success: int, mock_api: MockAPI
    ) -> None:
        client = async_client.with_options(max_retries=4)

        nb_retries = 0

        def retry_handler(_request: httpx2.Request) -> httpx2.Response:
            nonlocal nb_retries
            if nb_retries < failures_before_success:
                nb_retries += 1
                return httpx2.Response(500)
            return httpx2.Response(200)

        mock_api.post("/v1/ade/parse").mock(side_effect=retry_handler)

        response = await client.with_raw_response.parse(extra_headers={"x-stainless-retry-count": Omit()})

        assert len(response.http_request.headers.get_list("x-stainless-retry-count")) == 0

    @pytest.mark.parametrize("failures_before_success", [0, 2, 4])
    @mock.patch("landingai_ade._base_client.BaseClient._calculate_retry_timeout", _low_retry_timeout)
    @pytest.mark.mock_api(base_url=base_url)
    async def test_overwrite_retry_count_header(
        self, async_client: AsyncLandingAIADE, failures_before_success: int, mock_api: MockAPI
    ) -> None:
        client = async_client.with_options(max_retries=4)

        nb_retries = 0

        def retry_handler(_request: httpx2.Request) -> httpx2.Response:
            nonlocal nb_retries
            if nb_retries < failures_before_success:
                nb_retries += 1
                return httpx2.Response(500)
            return httpx2.Response(200)

        mock_api.post("/v1/ade/parse").mock(side_effect=retry_handler)

        response = await client.with_raw_response.parse(extra_headers={"x-stainless-retry-count": "42"})

        assert response.http_request.headers.get("x-stainless-retry-count") == "42"

    async def test_get_platform(self) -> None:
        platform = await asyncify(get_platform)()
        assert isinstance(platform, (str, OtherPlatform))

    async def test_proxy_environment_variables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Test that the proxy environment variables are set correctly
        monkeypatch.setenv("HTTPS_PROXY", "https://example.org")
        # Delete in case our environment has any proxy env vars set
        monkeypatch.delenv("HTTP_PROXY", raising=False)
        monkeypatch.delenv("ALL_PROXY", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("http_proxy", raising=False)
        monkeypatch.delenv("https_proxy", raising=False)
        monkeypatch.delenv("all_proxy", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)

        client = DefaultAsyncHttpxClient()

        mounts = tuple(client._mounts.items())
        assert len(mounts) == 1
        assert mounts[0][0].pattern == "https://"

    @pytest.mark.filterwarnings("ignore:.*deprecated.*:DeprecationWarning")
    async def test_default_client_creation(self) -> None:
        # Ensure that the client can be initialized without any exceptions
        DefaultAsyncHttpxClient(
            verify=True,
            cert=None,
            trust_env=True,
            http1=True,
            http2=False,
            limits=httpx2.Limits(max_connections=100, max_keepalive_connections=20),
        )

    async def test_deprecated_aiohttp_client_is_the_default_async_client(self) -> None:
        # Code written for the removed aiohttp backend must keep working, with a warning.
        with pytest.warns(DeprecationWarning, match="DefaultAioHttpClient"):
            http_client = DefaultAioHttpClient(http2=False)
        assert isinstance(http_client, httpx2.AsyncClient)
        assert http_client.timeout == DEFAULT_TIMEOUT
        assert http_client.follow_redirects is True

        async with AsyncLandingAIADE(base_url=base_url, apikey=apikey, http_client=http_client) as client:
            assert client._client is http_client

    @pytest.mark.mock_api(base_url=base_url)
    async def test_follow_redirects(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        # Test that the default follow_redirects=True allows following redirects
        mock_api.post("/redirect").mock(
            return_value=httpx2.Response(302, headers={"Location": f"{base_url}/redirected"})
        )
        mock_api.get("/redirected").mock(return_value=httpx2.Response(200, json={"status": "ok"}))

        response = await async_client.post("/redirect", body={"key": "value"}, cast_to=httpx2.Response)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    @pytest.mark.mock_api(base_url=base_url)
    async def test_follow_redirects_disabled(self, mock_api: MockAPI, async_client: AsyncLandingAIADE) -> None:
        # Test that follow_redirects=False prevents following redirects
        mock_api.post("/redirect").mock(
            return_value=httpx2.Response(302, headers={"Location": f"{base_url}/redirected"})
        )

        with pytest.raises(APIStatusError) as exc_info:
            await async_client.post(
                "/redirect", body={"key": "value"}, options={"follow_redirects": False}, cast_to=httpx2.Response
            )

        assert exc_info.value.response.status_code == 302
        assert exc_info.value.response.headers["Location"] == f"{base_url}/redirected"
