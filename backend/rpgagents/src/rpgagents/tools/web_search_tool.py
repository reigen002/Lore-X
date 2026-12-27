"""Dynamic web search tool for any RPG game"""
from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr
from bs4 import BeautifulSoup
import requests
import os
import logging
import re
import json
from datetime import datetime, timezone
from urllib.parse import urlparse, parse_qs, urljoin
from pathlib import Path
from rpgagents.tools.query_plan import classify_intent, normalize_query
from rpgagents.tools.search_budget import remaining, SearchDeadline
from rpgagents.tools.source_history import domain, SourceHistory

from rpgagents.tools.evidence import (
    focused_question, matches_named_subject, matches_scope, missing_questions,
    passage_windows, question_parts,
)

logger = logging.getLogger(__name__)
_catalog_path = Path(__file__).with_name("source_catalog.json")
_CATALOG = json.loads(_catalog_path.read_text(encoding="utf-8")) if _catalog_path.exists() else {}

# Trusted gaming guides and official game/publisher domains.
ENGLISH_WIKI_DOMAINS = [
    'fandom.com', 'fextralife.com', 'ign.com', 'gamespot.com',
    'gamefaqs.gamespot.com', 'polygon.com', 'eurogamer.net',
    'pcgamer.com', 'rockpapershotgun.com', 'gamesradar.com',
    'liquipedia.net', 'prosettings.net', 'thegamer.com',
    'screenrant.com', 'gamerant.com',
    'rocketleague.com', 'epicgames.com',
    'wiki.gg', 'minecraft.wiki', 'minecraft.net', 'stardewvalleywiki.com',
    'uesp.net', 'hollowknight.wiki', 'counter-strike.net', 'playvalorant.com',
]

# Domains to explicitly block (Chinese/non-English sites + social/video media with no scrapeable content)
BLOCKED_DOMAINS = [
    # Chinese sites
    'baidu.com', 'zhihu.com', 'bilibili.com', 'tieba.baidu.com',
    'jingyan.baidu.com', 'weibo.com', '163.com', 'qq.com',
    'tianya.cn', 'sohu.com', 'sina.com', 'douban.com', 'csdn.net',
    'jianshu.com', 'toutiao.com', 'youku.com', 'iqiyi.com',
    'acfun.cn', 'huya.com', 'douyu.com', 'taobao.com', 'tmall.com',
    'jd.com', 'xiaohongshu.com', 'meituan.com', 'dianping.com',
    # Social media & video platforms (no scrapeable game guide content)
    'instagram.com', 'youtube.com', 'youtu.be', 'tiktok.com',
    'twitter.com', 'x.com', 'facebook.com', 'reddit.com',
    'twitch.tv', 'discord.com', 'discord.gg', 'pinterest.com',
    'tumblr.com', 'snapchat.com', 'threads.net',
]

# Characters that indicate non-English content
NON_ENGLISH_CHARS = re.compile(r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af\u0400-\u04ff]')
SEARCH_STOPWORDS = {
    "a", "an", "and", "are", "for", "how", "is", "name", "of", "the",
    "to", "was", "what", "when", "where", "which", "who", "with",
}

TIME_SENSITIVE_TERMS = (
    "new", "latest", "current", "recent", "upcoming", "released", "release",
    "today", "this season", "this patch",
)


def normalize_search_query(query: str) -> str:
    return "\n".join(normalize_query(line) for line in query.splitlines())


def _destination(url: str) -> str:
    """Accept direct web URLs, or an explicit destination on a known search wrapper."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if host in {"duckduckgo.com", "www.duckduckgo.com", "html.duckduckgo.com"} and parsed.path == "/l/":
            url = parse_qs(parsed.query).get("uddg", [""])[0]
        elif host in {"www.google.com", "google.com"} and parsed.path == "/url":
            url = parse_qs(parsed.query).get("q", [""])[0]
        return url if domain(url) and not is_blocked_source(url) else ""
    except ValueError:
        return ""


def is_time_sensitive_query(query: str) -> bool:
    return any(re.search(rf"\b{re.escape(term)}\b", normalize_search_query(query).lower()) for term in TIME_SENSITIVE_TERMS)


def query_topic_terms(query: str) -> set[str]:
    terms = {t for t in re.findall(r"[a-z0-9]+", normalize_search_query(query).lower()) if len(t) > 2 and t not in SEARCH_STOPWORDS}
    topics = terms - set(TIME_SENSITIVE_TERMS) - {"season", "patch", "update", "news", "this"}
    return topics or terms


def is_item_discovery_query(query: str) -> bool:
    """Distinguish a new item question from an explicit mechanics question."""
    return bool(
        is_time_sensitive_query(query)
        and re.search(r"\b(what|which)\b", query, re.IGNORECASE)
        and re.search(r"\b(boosts?|skins?|cosmetics?|weapons?|items?|mounts?|pets?)\b", query, re.IGNORECASE)
        and not re.search(r"\b(amount|slider|settings?|audio|sound|timer|pads?|mechanics?|cooldown|services?|leveling)\b", query, re.IGNORECASE)
    )


def has_item_reward_evidence(text: str) -> bool:
    # ponytail: lexical intent check; explicit mechanics questions bypass it.
    return bool(re.search(
        r"\b(unlock\w*|obtain\w*|earn\w*|rewards?|cosmetics?|tier|rocket\s+pass|battle\s+pass|how\s+to\s+get)\b",
        text, re.IGNORECASE,
    ))


def is_boosting_service_title(title: str) -> bool:
    return bool(re.search(r"\b(boosting\s+services?|leveling\s+(boost|service)|boost\s+services?)\b", title, re.IGNORECASE))


def is_blocked_source(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower().rstrip(".")
    # Opaque search redirects have session-specific IDs. They are neither
    # stable source identities nor proof that the destination is allowed.
    if (host == "google.com" or host.endswith(".google.com")) and parsed.path.rstrip("/") in ("/goto", "/url"):
        return True
    return any(host == domain or host.endswith("." + domain) for domain in BLOCKED_DOMAINS)


def is_trusted_source(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return not is_blocked_source(url) and any(
        host == domain or host.endswith("." + domain) for domain in ENGLISH_WIKI_DOMAINS
    )


def is_relevant_source(url: str, game_name: str, text: str) -> bool:
    if is_blocked_source(url):
        return False
    compact_game = re.sub(r"[\s_-]+", "", game_name.lower())
    # A title or wiki identifier naming a longer, distinct edition takes precedence.
    parts = urlparse(url)
    identity = re.sub(r"[^a-z0-9]", "", f"{parts.hostname} {parts.path} {text.partition(chr(10))[0]}".lower())
    for name, info in _CATALOG.items():
        if name != compact_game and name.startswith(compact_game) and compact_game:
            if any(alias in identity for alias in (name, *info.get("aliases", []))):
                return False
    if is_trusted_source(url):
        return True
    game_terms = {t for t in re.findall(r"[a-z0-9]+", game_name.lower()) if len(t) > 2 and t not in SEARCH_STOPWORDS}
    if game_terms and all(re.search(rf"\b{re.escape(t)}\b", text.lower()) for t in game_terms):
        return True
    # Users also enter joined names such as rocketleague; publishers use spaces.
    spaced_pattern = r"\b" + r"[\s_-]*".join(re.escape(c) for c in compact_game) + r"\b"
    return len(compact_game) > 3 and bool(re.search(spaced_pattern, text, re.IGNORECASE))


def parse_source_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (ValueError, TypeError, AttributeError):
        return None


class WebSearchInput(BaseModel):
    game_name: str = Field(description="Full game name (e.g., 'Hollow Knight', 'Elden Ring')")
    query: str = Field(description="Specific query about game mechanics, items, locations, etc.")


class WebSearchTool(BaseTool):
    name: str = "Web Search for Game Information"
    description: str = (
        "Search the web for RPG game guides, wikis, and walkthroughs. "
        "Works for ANY game - no pre-indexing required. "
        "Searches official wikis (Fandom, Fextralife), IGN, GameFAQs, and community guides. "
        "Use this to find current, accurate game information."
    )
    args_schema: type[BaseModel] = WebSearchInput

    _timeout: int = PrivateAttr(default=10)
    _max_results: int = PrivateAttr(default=10)
    _history: SourceHistory | None = PrivateAttr(default=None)
    _variant: str | None = PrivateAttr(default=None)
    _max_content_length: int = PrivateAttr(default=12000)
    _discovery_failed: bool = PrivateAttr(default=False)
    _discovery_succeeded: bool = PrivateAttr(default=False)

    def configure(self, history, variant=None):
        self._history = history
        self._variant = variant

    @property
    def unavailable(self):
        return self._discovery_failed and not self._discovery_succeeded

    _FRESHNESS_EVIDENCE = (
        "patch",
        "patch notes",
        "season",
        "update",
        "released",
        "release date",
        "introduced",
        "launched",
        "added",
        "available",
        "current version",
    )

    def _is_freshness_query(self, query: str) -> bool:
        return is_time_sensitive_query(query)

    def _is_freshness_result(self, result: dict) -> bool:
        """Rank update-related candidates; this does not establish they are latest."""
        text = f"{result.get('title', '')} {result.get('body', '')} {result.get('content', '')}".lower()
        return any(evidence in text for evidence in self._FRESHNESS_EVIDENCE)

    def _relevance_score(self, result: dict, query: str) -> int:
        """Score candidates by matching meaningful query terms."""
        query_terms = {
            term for term in re.findall(r"[a-z0-9]+", normalize_search_query(query).lower())
            if len(term) > 2 and term not in SEARCH_STOPWORDS
        }
        result_text = f"{result.get('title', '')} {result.get('body', '')}".lower()
        topic_terms = query_topic_terms(query)
        score = sum(
            (3 if term in topic_terms else 1) for term in query_terms
            if re.search(rf"\b{re.escape(term)}s?\b", result_text)
        )
        # A directly named topic is stronger than a passing mention in patch notes.
        return score + sum(
            3 for term in topic_terms
            if re.search(rf"\b{re.escape(term)}s?\b", result.get("title", ""), re.IGNORECASE)
        )

    def _filter_relevant_results(
        self,
        results: list[dict],
        query: str,
        freshness_query: bool,
        game_name: str | None = None,
    ) -> list[dict]:
        """Keep only results that contain terms identifying the requested topic."""
        scored = []
        for result in results:
            href = _destination(result.get("href", ""))
            if href:
                scored.append((self._relevance_score(result, query), dict(result, href=href)))
        minimum_score = 1
        relevant = [(score, result) for score, result in scored if score >= minimum_score]
        relevant = [(score, result) for score, result in relevant if matches_scope(
            query, result.get("title", ""), result.get("href", ""), result.get("body", ""),
        )]
        if is_item_discovery_query(query):
            relevant = [(score, result) for score, result in relevant
                        if not is_boosting_service_title(result.get("title", ""))]
        if game_name:
            relevant = [
                (score, result)
                for score, result in relevant
                if is_relevant_source(
                    result.get("href", ""), game_name,
                    f"{result.get('title', '')} {result.get('body', '')}",
                )
            ]
        relevant.sort(key=lambda item: (
            -len(missing_questions(query, [item[1].get("body", "")])),
            is_item_discovery_query(query) and has_item_reward_evidence(
                item[1].get('body', '')
            ),
            is_item_discovery_query(query) and has_item_reward_evidence(
                item[1].get('title', '')
            ),
            item[0],
            self._history.scores.get(domain(item[1]["href"]), 0) if self._history else 0,
            is_trusted_source(item[1].get("href", "")),
            freshness_query and self._is_freshness_result(item[1]),
        ), reverse=True)
        return [result for _, result in relevant]

    def _is_english_site(self, url: str) -> bool:
        """Check if URL is from a trusted English gaming site"""
        return is_trusted_source(url)

    def _is_english_content(self, text: str) -> bool:
        """Check if content is primarily in English (not Chinese/Japanese/Korean/Russian)"""
        if not text:
            return False
        # Count non-English characters
        non_english_count = len(NON_ENGLISH_CHARS.findall(text))
        # If more than 10% non-English characters, skip it
        if len(text) > 0 and (non_english_count / len(text)) > 0.1:
            return False
        return True

    def _filter_english_results(self, results: list) -> list:
        """Filter results to only include English content"""
        filtered = []
        for r in results:
            url = r.get('href', '')
            title = r.get('title', '')
            body = r.get('body', '')

            # Skip blocked domains
            if is_blocked_source(url):
                continue

            # Skip if title or body contains non-English text
            if not self._is_english_content(title) or not self._is_english_content(body):
                continue

            filtered.append(r)
        return filtered

    def _search_with_serper(self, search_query: str) -> list:
        """Use Serper API for Google search results"""
        api_key = os.getenv("SERPER_API_KEY")
        if not api_key:
            return []

        try:
            response = requests.post(
                "https://google.serper.dev/search",
                headers={
                    "X-API-KEY": api_key,
                    "Content-Type": "application/json"
                },
                json={
                    "q": search_query,
                    "num": self._max_results,
                    "gl": "us",
                    "hl": "en",
                    "lr": "lang_en"  # Language restrict to English
                },
                timeout=remaining(self._timeout)
            )
            if getattr(response, "status_code", 200) != 200:
                raise RuntimeError("Search returned a non-success status")
            data = response.json()

            results = []
            for item in data.get("organic", []):
                url = _destination(item.get("link", ""))
                # Skip blocked domains
                if is_blocked_source(url):
                    continue
                results.append({
                    "title": item.get("title", ""),
                    "href": url,
                    "body": item.get("snippet", "")
                })
            self._discovery_succeeded = True
            return results[:self._max_results]
        except SearchDeadline:
            raise
        except Exception as e:
            self._discovery_failed = True
            logger.warning("Serper API failed: %s", type(e).__name__)
            return []

    def _search_with_duckduckgo(self, search_query: str) -> list:
        """Fallback to DuckDuckGo search with English-only results"""
        try:
            # Try the ddgs package first (new name)
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS

            ddgs = DDGS(timeout=remaining(self._timeout))
            results = list(ddgs.text(
                search_query,
                max_results=self._max_results,
                region='us-en',
                safesearch='moderate'
            ))

            self._discovery_succeeded = True
            if not results:
                # Try alternative: direct HTML scraping
                return self._search_duckduckgo_html(search_query)

            # Filter out blocked domains and non-English content
            filtered = []
            for r in results:
                url = r.get('href', '')
                title = r.get('title', '')
                body = r.get('body', '')

                if is_blocked_source(url):
                    continue
                if not self._is_english_content(title) or not self._is_english_content(body):
                    continue
                filtered.append(r)
            return filtered
        except SearchDeadline:
            raise
        except Exception as e:
            self._discovery_failed = True
            logger.warning("DuckDuckGo search failed: %s", type(e).__name__)
            return self._search_duckduckgo_html(search_query)

    def _search_duckduckgo_html(self, search_query: str) -> list:
        """Fallback: scrape DuckDuckGo HTML results"""
        try:
            url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(search_query)}"
            response = requests.get(url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }, timeout=remaining(self._timeout))
            if getattr(response, "status_code", 200) != 200:
                raise RuntimeError("Search returned a non-success status")
            soup = BeautifulSoup(response.text, 'html.parser')
            results = []
            for result in soup.select('.result')[:self._max_results]:
                title_el = result.select_one('.result__title a')
                snippet_el = result.select_one('.result__snippet')
                if title_el:
                    href = _destination(urljoin(url, title_el.get('href', '')))
                    if is_blocked_source(href):
                        continue
                    title = title_el.get_text(strip=True)
                    body = snippet_el.get_text(strip=True) if snippet_el else ''
                    if self._is_english_content(title):
                        results.append({'title': title, 'href': href, 'body': body})
            self._discovery_succeeded = True
            return results
        except SearchDeadline:
            raise
        except Exception as e:
            self._discovery_failed = True
            logger.warning("DuckDuckGo HTML fallback failed: %s", type(e).__name__)
            return []

    def _clean_text(self, text: str) -> str:
        """Clean extracted text"""
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        noise_patterns = [
            r'JavaScript is disabled.*?browser\.',
            r'Please enable JavaScript.*?proceed\.',
            r'A required part.*?different browser\.',
            r'Client Challenge',
            r'Loading\.\.\.',
            r'Sign in.*?account',
            r'Create.*?account',
            r'Advertisement',
            r'Skip to.*?content',
        ]
        for pattern in noise_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)
        return text.strip()

    @staticmethod
    def _extract_page_dates(soup: BeautifulSoup) -> dict[str, str]:
        """Read dates before article extraction removes structured-data scripts."""
        dates = {}

        def record(key, value):
            date = parse_source_date(value)
            if date and key not in dates:
                dates[key] = date.isoformat()

        for key, tags in (
            ("published_at", ("article:published_time", "datePublished", "pubdate")),
            ("updated_at", ("article:modified_time", "dateModified", "last-modified")),
        ):
            for tag in tags:
                node = soup.find("meta", attrs={"property": tag}) or soup.find("meta", attrs={"name": tag})
                if node:
                    record(key, node.get("content"))

        def visit(data):
            if isinstance(data, list):
                for item in data:
                    visit(item)
            elif isinstance(data, dict):
                kinds = data.get("@type", [])
                kinds = [kinds] if isinstance(kinds, str) else kinds
                if any(kind in ("Article", "NewsArticle", "BlogPosting") for kind in kinds):
                    record("published_at", data.get("datePublished"))
                    record("updated_at", data.get("dateModified"))
                if "@graph" in data:
                    visit(data["@graph"])

        for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
            try:
                visit(json.loads(script.get_text()))
            except (ValueError, TypeError):
                continue
        time_node = soup.select_one("article time[datetime], main time[datetime]")
        if time_node:
            record("published_at", time_node.get("datetime"))
        return dates

    def _extract_wiki_content(self, soup: BeautifulSoup, url: str, query: str = "") -> str:
        """Preserve article headings, short facts, lists, and labeled table rows."""
        for element in soup.select('script, style, nav, header, footer, iframe, noscript, '
                                   'aside:not(.portable-infobox), .navbox, .toc, .mbox, .mw-editsection'):
            element.decompose()
        selectors = ('.mw-parser-output', '#wiki-content-block', '#mw-content-text',
                     '.wiki-content', 'article', 'main', '.article-content', '.wiki-page',
                     '.page-content', '.guide-content', '.content', '#content', '.post-content', 'body')
        main_content = next((node for selector in selectors if (node := soup.select_one(selector))), soup)
        lines = []
        for node in main_content.find_all(['p', 'li', 'h1', 'h2', 'h3', 'h4', 'table', 'dt', 'dd', 'div']):
            if node.find_parent('table') or node.find_parent(class_='pi-data'):
                continue
            text = node.get_text(' ', strip=True)
            if node.name == 'table':
                lines.extend(self._table_rows(node))
            elif node.name == 'div' and 'pi-data' in node.get('class', []):
                label, value = node.select_one('.pi-data-label'), node.select_one('.pi-data-value')
                if label and value:
                    lines.append(f"{label.get_text(' ', strip=True)}: {value.get_text(' ', strip=True)}")
            elif node.name == 'dt':
                value = node.find_next_sibling('dd')
                if value:
                    lines.append(f"{text}: {value.get_text(' ', strip=True)}")
            elif node.name in ('p', 'li') and text:
                if not node.find_parent(['p', 'li']):
                    lines.append(text)
            elif node.name in ('h1', 'h2', 'h3', 'h4') and text:
                lines.append(f"## {text}")
        content = '\n'.join(lines)

        windows = []
        section_ids = []
        for section_id, section in enumerate(re.split(r"(?m)(?=^#{1,6}\s+)", self._clean_text(content))):
            if not section.strip():
                continue
            section_windows = passage_windows(section, preserve_headings=True)
            windows.extend(section_windows)
            section_ids.extend([section_id] * len(section_windows))
        ranked = list(enumerate(windows))
        if query:
            terms = query_topic_terms(query)
            ranked.sort(key=lambda entry: (
                matches_named_subject(query, entry[1]),
                -len(missing_questions(query, [entry[1]])),
                sum(bool(re.search(rf"\b{re.escape(term)}\w*\b", entry[1], re.I)) for term in terms),
            ), reverse=True)
        # Apply the budget after finding relevant sections, at passage boundaries.
        selected = []
        remaining = self._max_content_length
        for index, window in ranked:
            if len(window) <= remaining:
                selected.append((index, window))
                remaining -= len(window) + 2
        # Selection uses relevance; retained factual text follows its source order.
        # Repeated boundary headings added by passage_windows belong to one section.
        ordered = []
        previous_section = None
        for index, window in sorted(selected):
            first, _, body = window.partition("\n")
            heading = first if re.match(r"^#{1,6}\s+", first) else None
            ordered.append(body if heading and section_ids[index] == previous_section else window)
            previous_section = section_ids[index]
        return "\n\n".join(ordered)

    @staticmethod
    def _table_rows(table) -> list[str]:
        """Expand spans before binding each data cell to its column headers."""
        rows = [row for row in table.find_all('tr') if row.find_parent('table') is table]
        grid = {}
        header_count = 0
        for row_index, row in enumerate(rows):
            cells = row.find_all(['th', 'td'], recursive=False)
            if row_index == header_count and cells and all(c.name == 'th' and c.get('scope') != 'row' for c in cells):
                header_count += 1
            column = 0
            for cell in cells:
                while (row_index, column) in grid:
                    column += 1
                def span(attribute):
                    try:
                        return max(1, min(50, int(cell.get(attribute, 1))))
                    except (ValueError, TypeError):
                        return 1
                colspan, rowspan = span('colspan'), span('rowspan')
                for dy in range(rowspan):
                    for dx in range(colspan):
                        grid[row_index + dy, column + dx] = cell.get_text(' ', strip=True)
                column += colspan
        lines = []
        caption = table.find('caption')
        if caption:
            lines.append(f"## {caption.get_text(' ', strip=True)}")
        for row_index in range(header_count, len(rows)):
            values = []
            for column in sorted(c for r, c in grid if r == row_index):
                value = grid[row_index, column]
                headers = list(dict.fromkeys(grid.get((r, column), '') for r in range(header_count)))
                label = ' / '.join(h for h in headers if h)
                values.append(f"{label}: {value}" if label else value)
            if values:
                lines.append(' | '.join(values))
        return lines

    def _directory_guide(self, base: str, game_name: str, query: str) -> dict | None:
        """Optional direct discovery from a same-origin, link-based guide directory."""
        def read(url):
            response = requests.get(url, timeout=remaining(5), allow_redirects=False)
            if response.status_code == 200:
                return BeautifulSoup(response.content, "html.parser")
            return None

        try:
            directory = read(base)
            if not directory:
                return None
            words = " ".join(re.findall(r"[a-z0-9]+", query.lower()))
            prefix = urlparse(base).path.rstrip("/") + "/"
            paths = {a["href"] for a in directory.select("a[href]")[:500]
                     if re.fullmatch(re.escape(prefix) + r"[a-z0-9]+(?:-[a-z0-9]+)*", a["href"])}
            matches = [path for path in paths
                       if re.search(r"\b" + path.rsplit("/", 1)[1].replace("-", " ") + r"s?\b", words)]
            if len(matches) != 1:
                return None
            url = urljoin(base, matches[0])
            article = read(url)
            if not article or not article.title:
                return None
            title = article.title.get_text(" ", strip=True)
            dates = self._extract_page_dates(article)
            content = self._extract_wiki_content(article, url, query)
            if (len(content) <= 50 or not self._is_english_content(content)
                    or not is_relevant_source(url, game_name, f"{title}\n{content}")
                    or not matches_scope(query, title, url, content)):
                return None
            return {"title": title, "href": url, "content": content, "content_kind": "page",
                    "retrieved_at": datetime.now(timezone.utc).isoformat(), **dates}
        except (requests.RequestException, ValueError) as error:
            logger.info("Guide directory unavailable: %s", type(error).__name__)
            return None

    def search(self, game_name: str, query: str) -> list[dict]:
        """Search within the same bounded budget for all titles."""
        self._discovery_failed = self._discovery_succeeded = False
        try:
            query = normalize_search_query(query)
            question, _, missing = query.partition("\nSpecifically find evidence for: ")
            intent = classify_intent(question)
            freshness_query = self._is_freshness_query(question)
            hints = {}
            if os.getenv("LORE_X_SOURCE_HINTS", "1") == "1":
                hints = _CATALOG.get(re.sub(r"[\s_-]+", "", game_name.lower()), {})
            if (hints.get("directory") and not freshness_query and not missing and intent == "procedure"
                    and len(question_parts(question)) == 1):
                guide = self._directory_guide(hints["directory"], game_name, question)
                if guide:
                    self._discovery_succeeded = True
                    return [guide]

            if freshness_query:
                terms = " ".join(w for w in question.split() if w.lower() not in SEARCH_STOPWORDS)
                search_queries = [
                    f"{game_name} {terms}",
                    f"{game_name} {terms} unlock obtain" if is_item_discovery_query(question)
                    else f"{game_name} {terms} latest update season",
                    f"{game_name} {terms} wiki",
                ]
            else:
                suffix = {"procedure":"step by step tutorial", "strategy":"strategy guide",
                          "location":"location guide", "recommendation":"comparison guide",
                          "identification":"wiki", "temporal":"patch notes"}.get(intent, "guide")
                search_queries = [
                    f"{game_name} {question} {suffix}",
                    *[f"{game_name} {focused_question(question, part)}" for part in question_parts(question)[1:3]],
                    f"{game_name} {self._variant or question}",
                    f"{game_name} {question} official wiki",
                ]
                site = (self._history.preferred_domain if self._history else None) or hints.get("site")
                if site:
                    search_queries.insert(1, f"site:{site} {question}")
            if missing:
                search_queries.insert(0, f"{game_name} {missing[:240]} {question[:240]}")
            search_queries = list(dict.fromkeys(search_queries))[:4]
            query = question
            all_results = []

            # Try each search query
            for search_index, sq in enumerate(search_queries):
                remaining(self._timeout)
                if is_item_discovery_query(query) and search_index == len(search_queries) - 1:
                    explicit_season = re.search(r"\bseason\s+(\d+)\b", query, re.IGNORECASE)
                    seasons = [
                        int(number) for result in all_results if is_trusted_source(result.get("href", ""))
                        for number in re.findall(
                            r"\b(?:season\s+|s)(\d+)\b",
                            f"{result.get('title', '')} {result.get('body', '')}", re.IGNORECASE,
                        )
                    ]
                    season = int(explicit_season.group(1)) if explicit_season else max(seasons, default=0)
                    if season:
                        # This scopes the search; it does not assert the season is current.
                        topics = " ".join(sorted(query_topic_terms(query)))
                        pass_match = re.search(
                            r"\b(?:rocket|battle|season)\s+pass\b",
                            " ".join(f"{r.get('title', '')} {r.get('body', '')}" for r in all_results
                                     if is_trusted_source(r.get("href", ""))), re.IGNORECASE,
                        )
                        reward_context = f"{pass_match.group().title()} free reward" if pass_match else "unlock obtain"
                        sq = f"{game_name} season {season} {topics} {reward_context}"
                # Try Serper first (Google results)
                results = self._search_with_serper(sq)
                if results:
                    # Filter to English content only
                    filtered = [r for r in results if self._is_english_content(r.get('title', '')) and self._is_english_content(r.get('body', ''))]
                    filtered = self._filter_relevant_results(
                        filtered, query, freshness_query, game_name
                    )
                    # Prioritize trusted wikis but don't exclude others
                    trusted = [r for r in filtered if self._is_english_site(r['href'])]
                    other = [r for r in filtered if not self._is_english_site(r['href']) and not is_blocked_source(r['href'])]
                    all_results.extend(trusted)
                    all_results.extend(other[:2])  # Add a few non-wiki results too
                    if trusted:
                        # Snippet coverage does not establish article coverage:
                        # a fetch may be blocked or reveal a different subject.
                        # Pool the bounded prepared queries before selecting pages.
                        continue

                # Try DuckDuckGo as fallback
                results = self._search_with_duckduckgo(sq)
                if results:
                    # Filter to English content only
                    filtered = [r for r in results if self._is_english_content(r.get('title', '')) and self._is_english_content(r.get('body', ''))]
                    filtered = self._filter_relevant_results(
                        filtered, query, freshness_query, game_name
                    )
                    trusted = [r for r in filtered if self._is_english_site(r['href'])]
                    other = [r for r in filtered if not self._is_english_site(r['href']) and not is_blocked_source(r['href'])]
                    all_results.extend(trusted)
                    all_results.extend(other[:2])

            # If still no results, try a broader search without site restrictions
            if not all_results:
                broad_query = f"{game_name} {query} english guide"
                results = self._search_with_duckduckgo(broad_query)
                if results:
                    filtered = [r for r in results if self._is_english_content(r.get('title', '')) and self._is_english_content(r.get('body', ''))]
                    filtered = self._filter_relevant_results(
                        filtered, query, freshness_query, game_name
                    )
                    all_results.extend(filtered[:5])

            if not all_results:
                return []

            # Rank the whole pool before deduplication and the fetch budget.
            # Keep the strongest snippet when several searches return one URL.
            all_results = self._filter_relevant_results(
                all_results, query, freshness_query, game_name
            )
            seen_urls = set()
            unique_results = []
            for r in all_results:
                if r['href'] not in seen_urls:
                    seen_urls.add(r['href'])
                    unique_results.append(r)

            # Inspect content before deciding whether a candidate can answer.
            processed_results = []
            for result in unique_results[:6]:
                url = result['href']
                title = result['title']
                snippet = result['body']

                content = snippet
                content_kind = "snippet"
                dates = {}
                try:
                    response = requests.get(
                        url,
                        timeout=remaining(self._timeout),
                        allow_redirects=False,
                        headers={
                            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                            'Accept-Language': 'en-US,en;q=0.9',
                        }
                    )
                    if response.status_code == 200:
                        soup = BeautifulSoup(response.content, 'html.parser')
                        dates = self._extract_page_dates(soup)
                        extracted = self._extract_wiki_content(soup, url, query)
                        # Only use extracted content if it's in English
                        if len(extracted) > 50 and self._is_english_content(extracted):
                            content = extracted
                            content_kind = "page"
                            if len(question_parts(query)) > 1 and len(missing_questions(query, [snippet])) < len(missing_questions(query, [content])):
                                content = snippet + "\n" + content
                                content_kind = "page_and_snippet"
                        elif not self._is_english_content(extracted):
                            logger.info("Skipping unreadable page content")
                            # Keep snippet if extraction failed/rejected but snippet is okay
                            if not self._is_english_content(snippet):
                                continue
                    else:
                        logger.info("Page fetch returned HTTP %s", response.status_code)
                except SearchDeadline:
                    raise
                except Exception as e:
                    logger.warning("Page fetch failed: %s", type(e).__name__)
                if self._history and content_kind == "snippet":
                    self._history.observe(url, "failure")

                topic_present = any(
                    re.search(rf"\b{re.escape(term)}s?\b", content.lower())
                    for term in query_topic_terms(query)
                )
                if is_item_discovery_query(query) and not has_item_reward_evidence(content):
                    continue
                if not matches_scope(query, title, url, content):
                    continue
                if len(content) > 50 and self._is_english_content(content) and topic_present and is_relevant_source(
                    url, game_name, f"{title} {content}"
                ):
                    season = re.search(r"\bseason\s+(\d+)\b", f"{title} {content}", re.IGNORECASE)
                    processed_results.append({
                        "title": title,
                        "href": url,
                        "content": content,
                        "content_kind": content_kind,
                        "retrieved_at": datetime.now(timezone.utc).isoformat(),
                        **dates,
                        **({"season": season.group(1)} if season else {}),
                    })

            processed_results.sort(key=lambda r: len(missing_questions(query, [r["content"]])))
            if freshness_query:
                processed_results.sort(key=lambda r: (
                    parse_source_date(r.get("updated_at") or r.get("published_at"))
                    or datetime.min.replace(tzinfo=timezone.utc)
                ), reverse=True)
            return processed_results

        except SearchDeadline:
            raise
        except Exception as e:
            self._discovery_failed, self._discovery_succeeded = True, False
            logger.error("Web search error: %s", type(e).__name__)
            return []

    def _run(self, game_name: str, query: str) -> str:
        """Search web for game information dynamically"""
        results = self.search(game_name, query)
        if self.unavailable:
            return "Search temporarily unavailable. Please try again later."
        
        if not results:
             return f"No English results found for '{game_name} {query}'. Please try rephrasing your query or check spelling."

        formatted_results = []
        for i, result in enumerate(results, 1):
            formatted_results.append(
                f"**[Source {i}: {result['title']}]**\n"
                f"URL: {result['href']}\n"
                f"Content:\n{result['content']}\n"
            )

        return "\n\n---\n\n".join(formatted_results)
