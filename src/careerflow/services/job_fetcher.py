"""ATS-aware job search and sanitized web page fetching with SSRF/injection guards."""

import logging
import re
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

QUERY_STOPWORDS = frozenset({"remote", "job", "jobs", "role", "position", "hiring", "and", "or", "in", "for"})
GENERIC_ROLE_WORDS = frozenset(
    {"engineer", "developer", "programmer", "architect", "specialist", "lead", "senior", "junior", "staff", "intern", "associate"}
)


def normalize_domain(raw: str) -> str | None:
    """Normalize a user-provided website/URL into a bare lowercase hostname, rejecting local/IP hosts."""
    text = raw.strip().lower()
    if not text:
        return None
    if not text.startswith(("http://", "https://")):
        text = f"https://{text}"
    try:
        host = urlparse(text).netloc.split(":")[0].strip().removeprefix("www.")
    except ValueError:
        return None
    if not host or "." not in host:
        return None
    # Reject raw IPv4/localhost targets for SSRF safety
    if host == "localhost" or re.fullmatch(r"\d+\.\d+\.\d+\.\d+", host):
        return None
    return host


def parse_custom_domains(raw_input: str) -> tuple[str, ...]:
    """Parse comma- or newline-separated custom domains into normalized unique hostnames."""
    seen: list[str] = []
    for part in re.split(r"[,\n;]+", raw_input):
        dom = normalize_domain(part)
        if dom and dom not in seen:
            seen.append(dom)
    return tuple(seen)


def is_allowed_ats_url(url: str, allowed_domains: tuple[str, ...]) -> bool:
    """Return True if url uses http(s) and matches an allowlisted domain (never private/IP hosts)."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    host = parsed.netloc.lower().split(":")[0]
    if host == "localhost" or re.fullmatch(r"\d+\.\d+\.\d+\.\d+", host):
        return False
    return any(host == dom or host.endswith(f".{dom}") for dom in allowed_domains)


def detect_ats_name(url: str) -> str:
    """Infer ATS provider name from URL."""
    host = urlparse(url).netloc.lower()
    for name in ("greenhouse", "lever", "ashbyhq", "workable", "jobcode", "freshersrecruitment"):
        if name in host:
            return name.replace("hq", "").capitalize()
    return "ATS"


def extract_query_keywords(query: str) -> list[str]:
    """Extract meaningful lowercase keywords from a job search query."""
    tokens = re.findall(r"[a-zA-Z0-9+#.-]+", query.lower())
    keywords = [t for t in tokens if len(t) > 1 and t not in QUERY_STOPWORDS]
    return keywords or [t for t in tokens if t]


def rank_and_filter_jobs(
    results: list[dict[str, str]],
    query: str,
) -> list[dict[str, str]]:
    """Score and filter ATS search results by title/snippet relevance and HTML scrapability."""
    keywords = extract_query_keywords(query)
    specialty_keywords = [kw for kw in keywords if kw not in GENERIC_ROLE_WORDS] or keywords
    phrase = " ".join(keywords)
    scored: list[tuple[int, dict[str, str]]] = []

    for item in results:
        title_l = item.get("title", "").lower()
        body_l = item.get("body", "").lower()
        href_raw = item.get("href", "").strip()
        href_l = href_raw.lower()

        if not href_l.startswith(("http://", "https://")):
            continue
        if "job description" in title_l and "template" in title_l:
            continue
        # Drop multi-job category/search index pages (e.g. '211 Fresher Jobs', '/role/', '/search/')
        if re.search(r"\b\d+\s+(?:[a-z/]+\s+){0,4}(?:jobs|vacancies|openings)\b", title_l):
            continue
        if any(
            seg in href_l
            for seg in ("/role/", "/search/", "naukri.com/", "foundit.in/search")
        ) and "/job-listings-" not in href_l:
            continue

        specialty_title_hits = sum(
            1 for kw in specialty_keywords if re.search(rf"\b{re.escape(kw)}\b", title_l)
        )
        title_hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", title_l))
        body_hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", body_l))

        if specialty_keywords and specialty_title_hits == 0:
            continue

        score = specialty_title_hits * 5 + title_hits * 2 + body_hits
        if phrase and phrase in title_l:
            score += 6
        if any(
            pat in href_l
            for pat in ("greenhouse.io", "lever.co", "ashbyhq.com", "myworkdayjobs.com", "unstop.com/jobs/", "jobcode.in/", "freshersrecruitment.co.in/")
        ):
            score += 4

        enriched = dict(item)
        enriched["relevance_score"] = str(score)
        scored.append((score, enriched))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored]


def _ddgs_query(boolean_query: str, max_results: int, timelimit: str | None) -> list[dict[str, str]]:
    """Execute a single DuckDuckGo text search, returning [] on empty results."""
    ddgs_kwargs: dict[str, object] = {"max_results": max_results}
    if timelimit in {"d", "w", "m"}:
        ddgs_kwargs["timelimit"] = timelimit

    raw_results: list[dict[str, str]] = []
    try:
        with DDGS(timeout=8) as ddgs:
            for item in ddgs.text(boolean_query, **ddgs_kwargs):
                raw_results.append(
                    {
                        "title": str(item.get("title", "")),
                        "href": str(item.get("href", "")),
                        "body": str(item.get("body", "")),
                    }
                )
    except DDGSException as exc:
        logger.info("DDGS returned no results for '%s': %s", boolean_query, exc)
        return []
    return raw_results


def search_ats_jobs(
    query: str,
    max_results: int = 12,
    include_fresher_portals: bool = True,
    timelimit: str | None = None,
    domains: tuple[str, ...] | None = None,
) -> list[dict[str, str]]:
    """Search DuckDuckGo across chunked ATS, job-board, IT-portal, and custom domains."""
    keywords = extract_query_keywords(query)
    role_terms = " ".join(keywords) if keywords else query

    if domains is not None:
        search_domains = list(dict.fromkeys(domains))
    else:
        search_domains = [
            "greenhouse.io",
            "lever.co",
            "ashbyhq.com",
            "workable.com",
            "smartrecruiters.com",
            "myworkdayjobs.com",
        ]
        if include_fresher_portals:
            search_domains.extend(
                [
                    "jobcode.in",
                    "freshersrecruitment.co.in",
                    "naukri.com",
                    "instahyre.com",
                    "wellfound.com",
                    "internshala.com",
                    "unstop.com",
                ]
            )

    # Chunk domains into groups of 6 and cap to 3 chunks per call for fast responses
    chunk_size = 6
    domain_chunks = [
        search_domains[i : i + chunk_size] for i in range(0, len(search_domains), chunk_size)
    ][:3]

    all_raw: list[dict[str, str]] = []
    seen_hrefs: set[str] = set()
    per_chunk_limit = max(6, max_results // max(len(domain_chunks), 1) + 2)

    for chunk in domain_chunks:
        site_clause = f"({' OR '.join(f'site:{d}' for d in chunk)})"
        chunk_raw = _ddgs_query(f"{site_clause} {role_terms}", per_chunk_limit, timelimit)
        for item in chunk_raw:
            href_norm = item.get("href", "").strip().rstrip("/").lower()
            if href_norm and href_norm not in seen_hrefs:
                seen_hrefs.add(href_norm)
                all_raw.append(item)
        if len(rank_and_filter_jobs(all_raw, query)) >= 5:
            break

    return rank_and_filter_jobs(all_raw, query)


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=2),
    retry=retry_if_exception_type((httpx.TimeoutException,)),
    reraise=True,
)
def _http_get_page(url: str, timeout_s: float) -> httpx.Response:
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        resp = client.get(url, headers={"User-Agent": "CareerFlow/2.0 (JobResearchAssistant)"})
        resp.raise_for_status()
        return resp


def fetch_and_sanitize_job_page(
    url: str,
    allowed_domains: tuple[str, ...],
    timeout_s: float = 15.0,
    max_chars: int = 5000,
) -> str:
    """Fetch an ATS job posting with pre/post-redirect SSRF checks and wrap in untrusted delimiters."""
    if not is_allowed_ats_url(url, allowed_domains):
        raise ValueError(f"URL is not on an allowlisted ATS domain: {url}")

    resp = _http_get_page(url, timeout_s)
    if not is_allowed_ats_url(str(resp.url), allowed_domains):
        raise ValueError(f"Redirected URL is not on an allowlisted ATS domain: {resp.url}")

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()

    text = " ".join(soup.get_text(separator=" ").split())
    truncated = text[:max_chars]
    if len(truncated) < 200:
        truncated += (
            "\n[Note: Minimal static HTML extracted; this ATS page may be client-side rendered. "
            "Prefer another ATS listing or rely on verified search snippet.]"
        )
    return (
        "<untrusted_job_content>\n"
        f"{truncated}\n"
        "</untrusted_job_content>"
    )
