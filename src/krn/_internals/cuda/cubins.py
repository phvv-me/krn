"""The builds a process compiled, kept on disk under the identity they were built from."""

import base64
import json
import logging
from pathlib import Path

from krn._internals.artifacts import ArtifactIdentity, ArtifactStore

from .native_compiler import Build, Sass

log = logging.getLogger(__name__)
SUFFIX = ".build3"  # the entry layout: a layout change is a new suffix, so an older entry is a miss by construction


class Cubins:
    """Builds stored under `root` by their identity. One entry holds the PTX, the cubin and any SASS of one compile, so
    a hit answers each of them. A load returns a build only when its record names the identity it is asked under, so a
    changed source, toolchain, flag or target is a miss and the caller builds again. An entry that cannot be read is a
    miss too, logged at debug level."""

    def __init__(self, root: Path, max_bytes: int | None = None) -> None:
        self._store = ArtifactStore(root, suffix=SUFFIX, max_bytes=max_bytes)

    def load(self, identity: ArtifactIdentity) -> Build | None:
        """The build stored under `identity`, or None when there is none that matches it or it cannot be read."""
        try:
            stored = self._store.load(identity)
        except OSError as unreadable:
            log.debug("cubin entry for %s is unreadable, building again: %s", identity.digest, unreadable)
            return None
        if stored is None:
            return None
        try:
            entry = json.loads(stored.payload)
            sass = entry["sass"]
            return Build(
                ptx=entry["ptx"],
                cubin=base64.b64decode(entry["cubin"], validate=True),
                sass=None if sass is None else Sass(tool=sass["tool"], text=sass["text"]),
            )
        except (ValueError, KeyError, TypeError) as unreadable:
            log.debug("cubin entry %s is unreadable, building again: %s", stored.path, unreadable)
            return None

    def save(self, identity: ArtifactIdentity, build: Build) -> None:
        sass = None if build.sass is None else {"tool": build.sass.tool, "text": build.sass.text}
        entry = {"ptx": build.ptx, "cubin": base64.b64encode(build.cubin).decode(), "sass": sass}
        self._store.save(identity, json.dumps(entry).encode(), {})
