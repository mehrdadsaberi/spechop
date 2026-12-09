"""Free search backends. Each backend: `await backend.search(query) -> list[Document]`.

Add your own tool by implementing the same `search` coroutine (see README). `failures` counts
requests that failed after all retries (they return no documents, so the agent sees no information).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import heapq
import itertools
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; spechop/0.1; +https://github.com/mehrdadsaberi/spechop)"


# Position in the trajectory of the hop the current tool call belongs to (set by the SpecHop scheduler).
HOP_INDEX: contextvars.ContextVar[int] = contextvars.ContextVar("spechop_hop_index", default=0)


class PriorityLimiter:
    """Bounds concurrent requests, like asyncio.Semaphore, but serves earlier hops first.

    Under SpecHop, tool calls for later (speculative) hops run while an earlier hop's call is still in
    flight. With a plain FIFO limit, those later requests could queue ahead of the earlier hop's next
    request and delay the call the whole chain is waiting on. Waiters are served by `HOP_INDEX`
    (lowest first), then in arrival order; requests already running are not interrupted. In sequential
    execution there is one call at a time, so this behaves like a plain semaphore.
    """

    def __init__(self, limit: int):
        """Allow at most `limit` requests at a time."""
        self._free = limit
        self._waiters: list = []  # heap of (hop index, arrival, future)
        self._arrival = itertools.count()

    @asynccontextmanager
    async def __call__(self):
        """`async with limiter():` holds one slot for the duration of the block."""
        if self._free > 0:  # a free slot implies nobody is waiting (slots are handed over directly)
            self._free -= 1
        else:
            entry = (HOP_INDEX.get(), next(self._arrival), asyncio.get_running_loop().create_future())
            heapq.heappush(self._waiters, entry)
            try:
                await entry[2]
            except asyncio.CancelledError:
                if entry[2].cancelled():
                    if entry in self._waiters:  # may already have been skipped by _release
                        self._waiters.remove(entry)
                        heapq.heapify(self._waiters)
                else:
                    self._release()  # the slot was handed to us just as we were cancelled
                raise
        try:
            yield
        finally:
            self._release()

    def _release(self) -> None:
        """Hand the slot to the waiter with the lowest hop index, or free it if nobody waits."""
        while self._waiters:
            fut = heapq.heappop(self._waiters)[2]
            if not fut.done():  # skip waiters cancelled after they queued
                fut.set_result(None)
                return
        self._free += 1


@dataclass
class Document:
    """One search result: a title and the text the reader will see."""
    title: str
    text: str
    url: str = ""


def html_to_text(html: str) -> str:
    """Visible text of a web page, one block (paragraph, list item, ...) per line, without scripts,
    styles and navigation."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg", "form", "aside"]):
        tag.decompose()
    lines = (" ".join(line.split()) for line in soup.get_text(separator="\n").splitlines())
    return "\n".join(line for line in lines if line)


_QUERY_STOPWORDS = frozenset("""
who whom whose what which when where why how is was are were do does did the a an of in on at to for by
with from as and or be been being that this it its his her their there name named""".split())


def _keywords(text: str) -> list[str]:
    """Lowercase words of a query without question words and stopwords."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in _QUERY_STOPWORDS]


def select_relevant(text: str, query: str, max_chars: int, min_len: int = 40) -> str:
    """Shorten a document to its first paragraph plus the paragraphs that share the most words with
    the query, kept in document order, up to `max_chars`."""
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) > min_len]
    if not paras:
        return text[:max_chars]
    words = set(_keywords(query))
    scores = [len(words & set(_keywords(p))) for p in paras]
    keep, used = {0}, len(paras[0])  # always keep the first paragraph (the lead / summary)
    for i in sorted(range(1, len(paras)), key=lambda i: -scores[i]):
        if scores[i] == 0 or used + len(paras[i]) > max_chars:
            continue
        keep.add(i)
        used += len(paras[i])
    return "\n".join(paras[i] for i in sorted(keep))[:max_chars]


class WikipediaSearch:
    """Wikipedia search via the public MediaWiki API (free, no key).

    Finds the top `num_pages` articles for the question's keywords, downloads their full text
    concurrently, and keeps each article's lead paragraph plus the paragraphs that share the most
    words with the query (up to `max_chars` per article).
    """

    API = "https://en.wikipedia.org/w/api.php"

    def __init__(self, num_pages: int = 3, max_chars: int = 3000, timeout_s: float = 5.0, retries: int = 4,
                 max_concurrent_requests: int = 4):
        """`num_pages` articles per search, at most `max_chars` characters of text from each."""
        self.num_pages, self.max_chars, self.retries = num_pages, max_chars, retries
        self.failures = 0
        self.http = httpx.AsyncClient(timeout=timeout_s, headers={"User-Agent": USER_AGENT})
        # Wikimedia rate-limits bursts (HTTP 429): bound parallel requests across all searches.
        self.limit = PriorityLimiter(max_concurrent_requests)

    async def _get(self, params: dict) -> dict:
        """One MediaWiki API query with retries; returns {} after the last failure."""
        params = {"action": "query", "format": "json", "formatversion": "2", **params}
        for attempt in range(self.retries + 1):
            wait = 0.5 * 2 ** attempt
            try:
                async with self.limit():
                    r = await self.http.get(self.API, params=params)
                if r.status_code == 429:
                    wait = min(float(r.headers.get("retry-after") or wait), 2.0)  # short waits: a stalled call stalls the agent
                r.raise_for_status()
                return r.json().get("query", {})
            except Exception as e:  # network errors, rate limits
                if attempt == self.retries:
                    self.failures += 1
                    log.warning("wikipedia request failed (%s): %s", params.get("srsearch") or params.get("titles"), e)
                    return {}
                await asyncio.sleep(wait)
        return {}

    async def _titles(self, query: str) -> list[str]:
        """Titles of the top articles for the query."""
        kw = _keywords(query)
        # keywords rank better than the raw question; then retry without numbers, then the raw question
        for q in (" ".join(kw), " ".join(w for w in kw if not w.isdigit()), query):
            if q.strip():
                hits = (await self._get({"list": "search", "srsearch": q, "srlimit": self.num_pages})).get("search", [])
                if hits:
                    return [h["title"] for h in hits]
        return []

    async def _page(self, title: str, query: str) -> Document | None:
        """Download one article's plain text and keep the relevant part."""
        pages = (await self._get({"prop": "extracts", "explaintext": "1", "titles": title, "redirects": "1"})).get("pages", [])
        text = pages[0].get("extract", "") if pages else ""
        return Document(title, select_relevant(text, query, self.max_chars)) if text else None

    async def search(self, query: str) -> list[Document]:
        """Top articles for the query, fetched concurrently."""
        titles = await self._titles(query)
        docs = await asyncio.gather(*(self._page(t, query) for t in titles))
        return [d for d in docs if d is not None]

    async def drain(self) -> None:
        """Nothing to wait for: cancelled HTTP requests stop immediately."""

    async def close(self) -> None:
        """Close the HTTP connections."""
        await self.http.aclose()


class WebSearch:
    """Free web search via the `ddgs` metasearch package, then fetches result pages concurrently.

    `engines` is a comma-separated list of ddgs engines, tried one at a time in this order: the next
    engine is used only if the previous one fails, finds nothing, or has not answered within
    `engine_timeout_s` (a failing engine can otherwise hang for 10+ s before raising, while
    successful calls take a few seconds). (Given several engines in one call, ddgs shuffles and
    merges them, so results change from call to call; one engine at a time keeps them stable.)
    DuckDuckGo itself is often rate-limited, so it is not in the default list. Each result is the
    search snippet plus the most related parts of the page, or the snippet alone if the page cannot
    be fetched within `fetch_timeout_s`.

    ddgs is synchronous, so it runs in a private thread pool. A cancelled search (e.g. after a
    rejected speculation) cannot stop its thread; `drain()` waits for such leftovers.
    """

    def __init__(self, num_results: int = 5, max_chars: int = 4000, fetch_timeout_s: float = 3.0,
                 engines: str = "bing,yahoo,google", engine_timeout_s: float = 8.0, retries: int = 1):
        """`num_results` pages per search, at most `max_chars` characters of text from each."""
        from ddgs import DDGS
        self._ddgs_cls = DDGS
        self.num_results, self.max_chars, self.retries = num_results, max_chars, retries
        self.engines = [e.strip() for e in engines.split(",") if e.strip()]
        self.engine_timeout_s = engine_timeout_s
        self.failures = 0
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=16, thread_name_prefix="ddgs")
        self._pending: set[concurrent.futures.Future] = set()
        self.http = httpx.AsyncClient(timeout=fetch_timeout_s, follow_redirects=True,
                                      headers={"User-Agent": USER_AGENT})

    def _search_sync(self, query: str, engine: str) -> list[dict]:
        """One blocking ddgs call to one engine (runs in the private thread pool)."""
        return self._ddgs_cls().text(query, max_results=self.num_results, backend=engine) or []

    async def _search_engines(self, query: str) -> list[dict]:
        """Try the engines in order; the first one that returns results in time wins."""
        errors = []
        for engine in self.engines:
            fut = self._pool.submit(self._search_sync, query, engine)
            self._pending.add(fut)
            fut.add_done_callback(self._pending.discard)
            waiter = asyncio.wrap_future(fut)
            # if we stop waiting (time limit, or this search is cancelled), a late error is not needed:
            # mark it as seen so asyncio does not print "exception was never retrieved"
            waiter.add_done_callback(lambda w: w.cancelled() or w.exception())
            done, _ = await asyncio.wait({waiter}, timeout=self.engine_timeout_s)
            if not done:  # too slow: move on (the thread finishes in the background; see drain())
                errors.append(f"{engine}: no answer within {self.engine_timeout_s:g}s")
                continue
            try:
                hits = done.pop().result()
            except Exception as e:  # ddgs raises on rate limits and on empty results
                errors.append(f"{engine}: {e}")
                continue
            if hits:
                return hits
            errors.append(f"{engine}: no results")
        raise RuntimeError("; ".join(errors) or "no engines")

    async def _fetch(self, hit: dict, query: str) -> Document:
        """The search snippet plus the parts of the result page most related to the query (just the
        snippet if the page cannot be downloaded in time)."""
        url, snippet = hit.get("href", ""), hit.get("body", "")
        text = ""
        if url.startswith("http"):  # some engines return relative redirect links: snippet only
            try:
                r = await self.http.get(url)
                if r.status_code == 200 and "html" in r.headers.get("content-type", ""):
                    text = select_relevant(html_to_text(r.text), query, self.max_chars)
            except Exception:
                pass
        return Document(hit.get("title", ""), (snippet + "\n" + text).strip()[: self.max_chars], url)

    async def search(self, query: str) -> list[Document]:
        """Search results for the query, with their pages fetched concurrently."""
        hits: list[dict] = []
        for attempt in range(self.retries + 1):
            try:
                hits = await self._search_engines(query)
                break
            except Exception as e:  # every engine failed, was too slow, or found nothing
                if attempt == self.retries:
                    self.failures += 1
                    log.warning("web search failed for %r: %s", query, e)
                    return []
                await asyncio.sleep(1.0 * 2 ** attempt)
        return list(await asyncio.gather(*(self._fetch(h, query) for h in hits)))

    async def drain(self) -> None:
        """Wait for searches still running in threads after their calls were cancelled."""
        if self._pending:
            await asyncio.to_thread(concurrent.futures.wait, list(self._pending))

    async def close(self) -> None:
        """Wait for leftover searches, then release the threads and HTTP connections."""
        await self.drain()
        self._pool.shutdown(wait=False)
        await self.http.aclose()


BACKENDS = {"wikipedia": WikipediaSearch, "web": WebSearch}


def make_search(name: str, **kwargs):
    """Create a search backend by name ("wikipedia" or "web")."""
    if name not in BACKENDS:
        raise ValueError(f"unknown search backend {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name](**kwargs)
