"""Locate the frozen configuration of revision tcps-r1-20260922-plan1.

The working tree keeps the frozen plan in revision/configs/, two levels above this
package. The replication package ships byte-identical copies in configs/ at its root.
Every runner resolves the files here, so a run does not depend on where the package
was unpacked.
"""

import hashlib
import json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _find(package_dir, tree_dir, name):
    looked = [PACKAGE_ROOT / package_dir]
    parents = PACKAGE_ROOT.parents
    if len(parents) > 1:
        looked.append(parents[1] / tree_dir)
    for base in looked:
        path = base / name
        if path.is_file():
            return path
    raise FileNotFoundError("%s not found in %s"
                            % (name, " or ".join(str(b) for b in looked)))


def config_path(name):
    """Return the path of a frozen configuration file, or fail naming where it looked."""
    return _find("configs", Path("revision") / "configs", name)


def freeze_manifest():
    """The record written when the plan was frozen, before any corrected result."""
    path = _find("plan", Path("revision") / "phase1", "FREEZE_MANIFEST.json")
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_hash(path):
    """SHA-256 of the JSON content with sorted keys, the plan_hash the runners record."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
