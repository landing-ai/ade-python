from __future__ import annotations

import io
import os
import time
from typing import Any, Dict, List, Tuple, Union, Mapping, Callable, Optional, Sequence, cast

import httpx2

from ._base import DEFAULT_WAIT_TIMEOUT, JobList, V2ResourceMixin, poll_until_terminal, apoll_until_terminal
from ..._types import Body, Omit, Query, Headers, NotGiven, FileTypes, omit, not_given
from ..._utils import is_given
from ...types.v2 import Job
from ._normalize import normalize_recipe_job
from ..._resource import SyncAPIResource, AsyncAPIResource
from ..._base_client import make_request_options

__all__ = ["RecipesJobsResource", "AsyncRecipesJobsResource"]


def _is_file_tuple(value: Tuple[object, ...]) -> bool:
    """Whether `value` has the shape of one `FileTypes` tuple."""
    if not 2 <= len(value) <= 4:
        return False
    if not isinstance(value[0], (str, type(None))):
        return False
    if not isinstance(value[1], (str, bytes, os.PathLike, io.IOBase)):
        return False
    if len(value) >= 3 and not isinstance(value[2], (str, type(None))):
        return False
    return len(value) < 4 or isinstance(value[3], Mapping)


def _document_list(documents: object) -> Optional[List[FileTypes]]:
    """Normalize `documents` to a list, or `None` when nothing was given.

    A single file input (a `str`, `bytes`, path, file object, or `(filename, content, ...)`
    tuple) is one document, not a sequence of characters/bytes/tuple items. A tuple is
    always one file, as in httpx; several documents must come as a list, because a tuple of
    documents such as `("a.pdf", Path("b.pdf"))` cannot be told apart from one named file.
    A tuple without that file shape raises `TypeError`. An empty list is treated as absent.
    """
    if not is_given(documents) or documents is None:
        return None
    if isinstance(documents, tuple):
        if not _is_file_tuple(cast(Tuple[object, ...], documents)):
            raise TypeError(
                "`documents` was given a tuple that is not one `(filename, content[, content_type[, headers]])` "
                "file; pass several documents as a list"
            )
        return [cast(FileTypes, documents)]
    if isinstance(documents, (str, bytes, os.PathLike, io.IOBase)):
        return [cast(FileTypes, documents)]
    out = list(cast(Sequence[FileTypes], documents))
    return out or None


def _prepare_recipe_request(
    recipe: FileTypes,
    documents: object,
    reference: object,
    version: object,
) -> Tuple[Dict[str, Any], Optional[List[Tuple[str, FileTypes]]]]:
    """Build the request for `POST /v2/recipes/jobs`.

    Returns `(body, files)`. `files` is `None` when the request goes as JSON: the
    operation accepts JSON only when every value is a string, so any file input
    (bytes / path / file object / tuple) for `recipe` or a `documents` entry sends
    the whole request as `multipart/form-data` instead, with `recipe` and each
    document as their own parts.
    """
    doc_list = _document_list(documents)

    body: Dict[str, Any] = {}
    if is_given(reference) and reference is not None:
        body["reference"] = reference
    if is_given(version) and version is not None:
        body["version"] = version

    use_multipart = not isinstance(recipe, str) or any(not isinstance(d, str) for d in (doc_list or []))
    if not use_multipart:
        body["recipe"] = recipe
        if doc_list is not None:
            body["documents"] = doc_list
        return body, None

    files: List[Tuple[str, FileTypes]] = [("recipe", recipe)]
    files.extend(("documents", d) for d in (doc_list or []))
    return body, files


class RecipesJobsResource(V2ResourceMixin, SyncAPIResource):
    def create(
        self,
        *,
        recipe: FileTypes,
        documents: Union[FileTypes, Sequence[FileTypes], None] | Omit = omit,
        reference: Optional[str] | Omit = omit,
        version: Optional[str] | Omit = omit,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = not_given,
    ) -> Job:
        """Run a recipe on the documents of one case, as an asynchronous job against
        `/v2/recipes/jobs`.

        Returns a normalized `Job` immediately (typically `pending`). Poll for
        completion via `.get(job_id)`, or block until the job is terminal with
        `.wait(job_id)`. A completed job's `result` is a `V2RecipeRunResult` holding
        the output, the fields a person must review, and the result of each of the
        recipe's checks.

        Args:
          recipe: The recipe folder as a zip: `SKILL.md`, `schema.json`, and optional
              `code/`, `data/`, `checks/`, `highlights/` and `records.schema.json`. Pass a
              `Path`, `bytes`, a file object, or a `(filename, content)` tuple to upload
              it. A plain `str` is sent as inline content, not read as a file path.

          documents: The case's files. Each entry is a file upload (`Path`/`bytes`/file
              object/tuple) or an inline content string; each file needs its own name.
              A single file may be passed on its own instead of in a list; a tuple is
              always one file, so pass several documents as a list.

          reference: Your own ID for the case, up to 128 characters. It is returned in
              `result.metadata.reference`.

          version: The runtime version, such as `recipe-run-20261210`. Defaults to
              `recipe-run-latest`.

          extra_headers: Send extra headers

          extra_query: Add additional query parameters to the request

          extra_body: Add additional JSON properties to the request

          timeout: Override the client-level default timeout for this request, in seconds
        """
        body, files = _prepare_recipe_request(recipe, documents, reference, version)
        if files is not None:
            # The actual Content-Type header sent to the server also carries a
            # `boundary` parameter, e.g. multipart/form-data; boundary=---abc--
            extra_headers = {"Content-Type": "multipart/form-data", **(extra_headers or {})}
        raw = self._post(
            self._v2_url("/v2/recipes/jobs"),
            body=body,
            files=files,
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=cast("type[Any]", object),
        )
        return normalize_recipe_job(cast(Mapping[str, Any], raw))

    def get(
        self,
        job_id: str,
        *,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = not_given,
    ) -> Job:
        """Get the current status of an async recipe job by `job_id`, including its
        result once the job has completed."""
        if not job_id:
            raise ValueError(f"Expected a non-empty value for `job_id` but received {job_id!r}")
        raw = self._get(
            self._v2_url(f"/v2/recipes/jobs/{job_id}"),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=cast("type[Any]", object),
        )
        return normalize_recipe_job(cast(Mapping[str, Any], raw))

    def list(
        self,
        *,
        page: int | Omit = omit,
        page_size: int | Omit = omit,
        status: Optional[str] | Omit = omit,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = not_given,
    ) -> JobList:
        """List your recipe jobs, newest first."""
        # The query parameter is spelled `pageSize`, like the other V2 list routes.
        query = {
            key: value
            for key, value in {"page": page, "pageSize": page_size, "status": status}.items()
            if is_given(value) and value is not None
        }
        raw = self._get(
            self._v2_url("/v2/recipes/jobs"),
            options=make_request_options(
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
                query=query,
            ),
            cast_to=cast("type[Any]", object),
        )
        env = cast(Mapping[str, Any], raw)
        jobs = [normalize_recipe_job(cast(Mapping[str, Any], item)) for item in env.get("jobs", [])]
        return JobList.build(
            jobs,
            has_more=env.get("has_more"),
            org_id=env.get("org_id"),
            page=env.get("page"),
            page_size=env.get("page_size"),
        )

    def wait(
        self,
        job_id: str,
        *,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
        poll_interval: Optional[float] = None,
        raise_on_failure: bool = False,
        _monotonic: Optional[Callable[[], float]] = None,
    ) -> Job:
        """Block, polling `.get(job_id)` with backoff, until the job is terminal.

        Raises `JobWaitTimeoutError` if `timeout` seconds elapse before the job
        reaches a terminal state, and `JobFailedError` if `raise_on_failure` is
        set and the job ends failed/cancelled with an error attached.

        `_monotonic` is a test seam for injecting a fake clock; production
        callers should leave it unset (defaults to `time.monotonic`).
        """
        return poll_until_terminal(
            lambda: self.get(job_id),
            monotonic=_monotonic or time.monotonic,
            sleep=self._sleep,
            timeout=timeout,
            poll_interval=poll_interval,
            raise_on_failure=raise_on_failure,
        )


class AsyncRecipesJobsResource(V2ResourceMixin, AsyncAPIResource):
    async def create(
        self,
        *,
        recipe: FileTypes,
        documents: Union[FileTypes, Sequence[FileTypes], None] | Omit = omit,
        reference: Optional[str] | Omit = omit,
        version: Optional[str] | Omit = omit,
        # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
        # The extra values given here take precedence over values defined on the client or passed to this method.
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = not_given,
    ) -> Job:
        """Async mirror of `RecipesJobsResource.create`. See there for full documentation."""
        body, files = _prepare_recipe_request(recipe, documents, reference, version)
        if files is not None:
            extra_headers = {"Content-Type": "multipart/form-data", **(extra_headers or {})}
        raw = await self._post(
            self._v2_url("/v2/recipes/jobs"),
            body=body,
            files=files,
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=cast("type[Any]", object),
        )
        return normalize_recipe_job(cast(Mapping[str, Any], raw))

    async def get(
        self,
        job_id: str,
        *,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = not_given,
    ) -> Job:
        """Async mirror of `RecipesJobsResource.get`. See there for full documentation."""
        if not job_id:
            raise ValueError(f"Expected a non-empty value for `job_id` but received {job_id!r}")
        raw = await self._get(
            self._v2_url(f"/v2/recipes/jobs/{job_id}"),
            options=make_request_options(
                extra_headers=extra_headers, extra_query=extra_query, extra_body=extra_body, timeout=timeout
            ),
            cast_to=cast("type[Any]", object),
        )
        return normalize_recipe_job(cast(Mapping[str, Any], raw))

    async def list(
        self,
        *,
        page: int | Omit = omit,
        page_size: int | Omit = omit,
        status: Optional[str] | Omit = omit,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | httpx2.Timeout | None | NotGiven = not_given,
    ) -> JobList:
        """Async mirror of `RecipesJobsResource.list`. See there for full documentation."""
        query = {
            key: value
            for key, value in {"page": page, "pageSize": page_size, "status": status}.items()
            if is_given(value) and value is not None
        }
        raw = await self._get(
            self._v2_url("/v2/recipes/jobs"),
            options=make_request_options(
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
                query=query,
            ),
            cast_to=cast("type[Any]", object),
        )
        env = cast(Mapping[str, Any], raw)
        jobs = [normalize_recipe_job(cast(Mapping[str, Any], item)) for item in env.get("jobs", [])]
        return JobList.build(
            jobs,
            has_more=env.get("has_more"),
            org_id=env.get("org_id"),
            page=env.get("page"),
            page_size=env.get("page_size"),
        )

    async def wait(
        self,
        job_id: str,
        *,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
        poll_interval: Optional[float] = None,
        raise_on_failure: bool = False,
        _monotonic: Optional[Callable[[], float]] = None,
    ) -> Job:
        """Async mirror of `RecipesJobsResource.wait`; sleeps via `anyio.sleep` instead of blocking."""
        return await apoll_until_terminal(
            lambda: self.get(job_id),
            monotonic=_monotonic or time.monotonic,
            timeout=timeout,
            poll_interval=poll_interval,
            raise_on_failure=raise_on_failure,
        )
