"""The license check that admits an upstream file into a brief: its header names a license, its repository bounds it."""

import hashlib
import itertools
import re
import subprocess
import sys
import tomllib
import urllib.request
from collections.abc import Callable
from enum import StrEnum, auto
from pathlib import Path
from typing import Annotated

import cyclopts

from krn._internals.dataclass import value

TABLE = Path(__file__).with_name("sources.toml")
HEADER_LINES = 40
TIMEOUT_SECONDS = 20
SHA = re.compile(r"[0-9a-f]{40}")
BLOB = re.compile(r"https://github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+)/blob/(?P<revision>[^/]+)/(?P<path>.+)")
RAW = re.compile(
    r"https://raw\.githubusercontent\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+)/(?P<revision>[^/]+)/(?P<path>.+)"
)
SPDX = re.compile(r"SPDX-License-Identifier:\s*(\S+)")
type Fetch = Callable[[str], str]
type Resolve = Callable[[str, str], str | None]


class License(StrEnum):
    """The license a header names; only the three permissive families can be admitted by default."""

    APACHE = auto()
    MIT = auto()
    BSD = auto()
    OTHER = auto()
    UNKNOWN = auto()


SPDX_LICENSES = {
    "Apache-2.0": License.APACHE,
    "MIT": License.MIT,
    "BSD-2-Clause": License.BSD,
    "BSD-3-Clause": License.BSD,
}
PERMISSIVE = frozenset({License.APACHE, License.MIT, License.BSD})
PHRASES = (
    (re.compile(r"MAX License"), License.OTHER),
    (re.compile(r"Apache License"), License.APACHE),
    (re.compile(r"MIT License"), License.MIT),
    (re.compile(r"BSD[- ]\d-Clause|BSD License"), License.BSD),
)


class Context(StrEnum):
    """What a repository may give a brief: its file text, or only its documented public API."""

    SOURCE = auto()
    API = auto()


@value
class Source:
    """A GitHub file as its URL names it: the repository, the revision as written, and the path inside it."""

    repo: str
    revision: str
    path: str

    @classmethod
    def parse(cls, url: str) -> Source | None:
        for pattern in (BLOB, RAW):
            if match := pattern.fullmatch(url):
                return cls(repo=f"{match['owner']}/{match['repo']}", revision=match["revision"], path=match["path"])
        return None


@value
class Upstream:
    """A repository's row: its context, admitted licenses and note. Unlisted repositories are source."""

    repo: str
    context: Context = Context.SOURCE
    admit: frozenset[License] = PERMISSIVE
    note: str = ""


@value
class Table:
    """The `[[upstream]]` rows of sources.toml, keyed by repository."""

    rows: dict[str, Upstream]

    @classmethod
    def load(cls, path: Path = TABLE) -> Table:
        records = tomllib.loads(path.read_text(encoding="utf-8"))["upstream"]
        return cls(
            rows={
                row["repo"]: Upstream(
                    repo=row["repo"],
                    context=Context(row["context"]),
                    admit=frozenset(_spdx(name) for name in row["admit_licenses"]),
                    note=row["note"],
                )
                for row in records
            }
        )

    def upstream(self, repo: str) -> Upstream:
        return self.rows.get(repo, Upstream(repo=repo))


@value
class Verdict:
    """Whether one file may enter a brief: the revision read, the header's digest and, when refused, the reason."""

    url: str
    revision: str
    path: str
    license: License
    header_sha256: str
    admitted: bool
    reason: str


def _spdx(name: str) -> License:
    if (found := SPDX_LICENSES.get(name)) is None:
        raise ValueError(f"sources.toml admits {name}, which the checker does not know")
    return found


def _refused(url: str, reason: str) -> Verdict:
    return Verdict(
        url=url, revision="", path="", license=License.UNKNOWN, header_sha256="", admitted=False, reason=reason
    )


def classify(header: str) -> License:
    """The license a header names: its SPDX identifier when it has one, else the first known phrase, else UNKNOWN."""
    if match := SPDX.search(header):
        return SPDX_LICENSES.get(match[1], License.OTHER)
    for phrase, found in PHRASES:
        if phrase.search(header):
            return found
    return License.UNKNOWN


def fetch_head(url: str) -> str:
    """The first lines of the file at `url`, read through urllib within the time limit."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        return "".join(line.decode("utf-8", errors="replace") for line in itertools.islice(response, HEADER_LINES))


def resolve_revision(repo: str, revision: str) -> str | None:
    """The commit a branch or tag names now, through the GitHub API, or None when it does not resolve."""
    try:
        completed = subprocess.run(
            ["gh", "api", f"repos/{repo}/commits/{revision}", "--jq", ".sha"],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def check(
    url: str, *, fetch: Fetch = fetch_head, resolve: Resolve = resolve_revision, table: Table | None = None
) -> Verdict:
    """Whether the GitHub file at `url` may enter a brief: its header, read at the pinned revision, must be admitted."""
    if (source := Source.parse(url)) is None:
        return _refused(url, "not a github.com blob or raw.githubusercontent.com URL")
    upstream = (Table.load() if table is None else table).upstream(source.repo)
    if upstream.context is Context.API:
        return _refused(url, f"documented API only: {upstream.note}")
    revision = source.revision if SHA.fullmatch(source.revision) else resolve(source.repo, source.revision)
    if revision is None:
        return _refused(url, f"cannot resolve {source.revision} in {source.repo}")
    try:
        header = fetch(f"https://raw.githubusercontent.com/{source.repo}/{revision}/{source.path}")
    except OSError as error:
        return _refused(url, f"fetch failed: {error}")
    found = classify(header)
    if found is License.UNKNOWN:
        reason = f"no license header in the first {HEADER_LINES} lines"
    elif found not in upstream.admit:
        reason = f"{found.name} is not admitted for {source.repo}"
    else:
        reason = ""
    return Verdict(
        url=url,
        revision=revision,
        path=source.path,
        license=found,
        header_sha256=hashlib.sha256(header.encode()).hexdigest(),
        admitted=not reason,
        reason=reason,
    )


def show_verdict(
    url: Annotated[str, cyclopts.Parameter(help="github.com blob or raw.githubusercontent.com URL of one file")],
) -> None:
    """Print the license verdict of URL with the revision it was read at; exit 1 when it is not admitted."""
    verdict = check(url)
    parts = [f"license={verdict.license.name}", f"admitted={verdict.admitted}"]
    if verdict.revision:
        parts.append(f"revision={verdict.revision}")
    if not verdict.admitted:
        parts.append(f"reason={verdict.reason}")
    sys.stdout.write(" ".join(parts) + "\n")
    if not verdict.admitted:
        raise SystemExit(1)
