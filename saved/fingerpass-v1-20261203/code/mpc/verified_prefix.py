"""Recorded finger commands with exact state checks before each live execution."""
import json
from pathlib import Path

import numpy as np


# These measurements are derived from the actor's state for an optional planner
# feature. Older runs may omit them or compute a different geometric basis.
DERIVED = {"thumb_geometry_basis", "index_motion_basis", "index_only_drive_rad",
           "ring_motion_basis", "index_thumb_handoff", "completed_from_pair", "fp_dir", "fp_desired", "fp_target", "fp_turned"}
PHYSICAL = {"q", "qd", "pen", "targets", "ref", "net"}


def pack_prefix(source, count, destination):
    """Store dense columns for request fields and the complete original responses."""
    rows = {}
    responses = []
    for block in range(count):
        with np.load(source / f"request-{block:04d}.npz", allow_pickle=False) as request:
            if not PHYSICAL.issubset(request.files):
                raise ValueError(f"Incomplete physical state at block {block}")
            for key in request.files:
                indices, values = rows.setdefault(key, ([], []))
                indices.append(block)
                values.append(request[key])
        responses.append(json.loads((source / f"response-{block:04d}.json").read_text()))
    contents = {"version": 1, "count": count,
                "responses": np.frombuffer(json.dumps(responses, separators=(",", ":")).encode(), dtype=np.uint8)}
    for key, (indices, values) in rows.items():
        contents["index_" + key] = np.asarray(indices, dtype=np.int32)
        contents["value_" + key] = np.stack(values)
    np.savez_compressed(destination, **contents)


class VerifiedPrefix:
    def __init__(self, path, count):
        self.path = Path(path)
        self.requests = None
        if self.path.is_dir():
            return
        with np.load(self.path, allow_pickle=False) as archive:
            total = int(archive["count"])
            if int(archive["version"]) != 1 or not 1 <= count <= total:
                raise ValueError(f"Invalid prefix version or requested length in {self.path}")
            self.responses = json.loads(archive["responses"].tobytes())
            if len(self.responses) != total:
                raise ValueError("Incomplete prefix responses")
            self.requests = [{} for _ in range(total)]
            for field in archive.files:
                if not field.startswith("value_"):
                    continue
                key = field[len("value_"):]
                indices, values = archive["index_" + key], archive[field]
                if len(indices) != len(values) or np.any(indices < 0) or np.any(indices >= total) or np.any(np.diff(indices) <= 0):
                    raise ValueError(f"Invalid request indices for {key}")
                for idx, value in zip(indices, values):
                    self.requests[idx][key] = value
            if any(not PHYSICAL.issubset(row) for row in self.requests):
                raise ValueError("Incomplete physical request data")

    def response(self, block, live):
        if self.requests is None:
            with np.load(self.path / f"request-{block:04d}.npz", allow_pickle=False) as archive:
                for key, value in live.items():
                    if key in {"thumb_geometry_basis", "index_motion_basis", "index_only_drive_rad", "fp_dir", "fp_desired", "fp_target", "fp_turned"} or key.startswith("roll_"):
                        continue
                    if key not in archive or not np.array_equal(value, archive[key]):
                        raise ValueError(f"Archived prefix diverged at block {block} in {key}")
            return json.loads((self.path / f"response-{block:04d}.json").read_text())

        archive = self.requests[block]
        if not PHYSICAL.issubset(live):
            raise ValueError(f"Missing live physical state at block {block}")
        for key, value in live.items():
            # During prefix playback the actor skips geometric probes needed
            # only during planning. Compare optional fields whenever both runs
            # measured them, including roll history and the independent drive.
            if key not in archive and (key in DERIVED or key.startswith("roll_")):
                continue
            if key not in archive or not np.array_equal(value, archive[key]):
                raise ValueError(f"Packed prefix diverged at block {block} in {key}")
        return self.responses[block].copy()
