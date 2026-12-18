# Regression tests for https://github.com/landing-ai/ade-python/issues/76: list parameters of the
# V1 multipart endpoints must reach the wire as one JSON-string form field, not as flattened
# name[0][key]-style fields, which the API rejects with a 422.
from __future__ import annotations

import json
from typing import Any, Dict, List

import httpx2
import pytest

from landingai_ade import LandingAIADE, AsyncLandingAIADE

from .mock_api import MockAPI

base_url = "http://127.0.0.1:4010"

SPLIT_CLASS: List[Any] = [
    {"name": "Bank Statement", "description": "Summarizes account activity over a period."},
    {"name": "Pay Stub", "description": "Details an employee's earnings.", "identifier": "Pay Stub Date"},
]
CLASSES: List[Any] = [
    {"class": "invoice", "description": "A bill for goods or services."},
    {"class": "report"},
]

# method -> (list parameter, its items, the other arguments the call needs)
ENDPOINTS: Dict[str, Any] = {
    "split": ("split_class", SPLIT_CLASS, {"markdown": "# doc"}),
    "classify": ("classes", CLASSES, {"document_url": "https://example.com/doc.pdf"}),
}

# The README passes a pre-encoded JSON string; the typed form is a list. Both must send the same field.
CASES = pytest.mark.parametrize(
    "method, encode",
    [(method, encode) for method in ENDPOINTS for encode in (False, True)],
    ids=lambda v: {False: "list", True: "json-string"}.get(v, v),
)


def _kwargs(method: str, encode: bool) -> Dict[str, Any]:
    field, items, other = ENDPOINTS[method]
    return {field: json.dumps(items) if encode else items, **other}


def _assert_sent_as_json_string(request: httpx2.Request, method: str) -> None:
    field, items, _ = ENDPOINTS[method]
    body = request.read()
    assert f'name="{field}['.encode() not in body
    marker = f'name="{field}"\r\n\r\n'.encode()
    assert marker in body
    assert json.loads(body.split(marker, 1)[1].split(b"\r\n--", 1)[0]) == items


@CASES
@pytest.mark.mock_api(base_url=base_url)
def test_list_param_sent_as_json_string(mock_api: MockAPI, method: str, encode: bool) -> None:
    route = mock_api.post(f"/v1/ade/{method}").mock(return_value=httpx2.Response(200, json={}))
    with LandingAIADE(apikey="test-key", base_url=base_url) as client:
        getattr(client, method)(**_kwargs(method, encode))

    _assert_sent_as_json_string(route.calls.last.request, method)


@CASES
@pytest.mark.mock_api(base_url=base_url)
async def test_async_list_param_sent_as_json_string(mock_api: MockAPI, method: str, encode: bool) -> None:
    route = mock_api.post(f"/v1/ade/{method}").mock(return_value=httpx2.Response(200, json={}))
    async with AsyncLandingAIADE(apikey="test-key", base_url=base_url) as client:
        await getattr(client, method)(**_kwargs(method, encode))

    _assert_sent_as_json_string(route.calls.last.request, method)
