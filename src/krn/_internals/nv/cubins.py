import base64
import json
import logging
from dataclasses import asdict
from pathlib import Path

from ..artifacts import ArtifactStore
from .native_compiler import Build, Sass, Starved

log = logging.getLogger(__name__)
SUFFIX = ".build4"


class Cubins:
    """Builds stored under `root` by the digest of what each is built from.

    One entry holds the PTX, the cubin, any SASS and what a relink of a starved link reads of one compile, so a hit
    answers each of them."""

    def __init__(self, root: Path, max_bytes: int | None = None) -> None:
        self._store = ArtifactStore(root, suffix=SUFFIX, max_bytes=max_bytes)

    def load(self, digest: str) -> Build | None:
        """The build stored under `digest`, or None when there is none or it cannot be read."""
        try:
            if (stored := self._store.load(digest)) is None:
                return None
            entry = json.loads(stored)
            sass, starved = entry["sass"], entry["starved"]
            return Build(
                ptx=entry["ptx"],
                cubin=base64.b64decode(entry["cubin"], validate=True),
                sass=None if sass is None else Sass(tool=sass["tool"], text=sass["text"]),
                starved=None if starved is None else Starved(**starved),
            )
        except (OSError, ValueError, KeyError, TypeError) as unreadable:
            log.debug("cubin entry %s is unreadable, building again: %s", digest, unreadable)
            return None

    def save(self, digest: str, build: Build) -> None:
        sass = None if build.sass is None else {"tool": build.sass.tool, "text": build.sass.text}
        starved = None if build.starved is None else asdict(build.starved)
        entry = {"ptx": build.ptx, "cubin": base64.b64encode(build.cubin).decode(), "sass": sass, "starved": starved}
        self._store.save(digest, json.dumps(entry).encode())
