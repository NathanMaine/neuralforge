"""An in-memory stand-in for the parts of Qdrant's REST API that this project calls.

Tests that change passages in place and then search need a store that does both.
"""
import json as json_module
import math
import re
import zlib

import httpx


def vector(text: str) -> list[float]:
    """Texts that share words are close, so a search finds what a person would expect."""
    values = [0.01] * 64
    for word in re.findall(r"\w+", text.lower()):
        values[zlib.crc32(word.encode()) % 64] += 1.0
    length = math.sqrt(sum(v * v for v in values))
    return [v / length for v in values]


class MemoryQdrant:
    def __init__(self):
        self.points: dict[str, dict] = {}
        self.refuse: set[str] = set()  # operations that answer 500: "batch", "search" ...
        self.refuse_once: list[str] = []  # the same, for the next one of them
        self.calls: list[tuple[str, dict]] = []

    # ----- the HTTP side -----

    def post(self, path, json=None, params=None, **_):
        if path.endswith(("/batch", "/delete")):  # or else what is read next can be from before
            assert params == {"wait": "true"}
        return self._answer(path, json)

    def put(self, path, json=None, params=None, **_):
        assert params == {"wait": "true"}
        return self._answer(f"{path}/upsert", json)

    def _answer(self, path, body):
        body = json_module.loads(json_module.dumps(body))  # as it would arrive
        operation = path.rsplit("/", 1)[-1]
        self.calls.append((operation, body))
        status, result = 500, None
        if operation in self.refuse_once:
            self.refuse_once.remove(operation)
        elif operation not in self.refuse:
            try:
                status, result = 200, getattr(self, f"_{operation}")(body)
            except KeyError:
                status = 404
        return httpx.Response(status, json={"result": result},
                              request=httpx.Request("POST", f"http://qdrant.test{path}"))

    def _upsert(self, body):
        for point in body["points"]:
            self.points[point["id"]] = {"vector": point["vector"], "payload": point["payload"]}
        return {}

    def _points(self, body):  # read by id
        return [self._shown(i, body) for i in body["ids"] if i in self.points]

    def _delete(self, body):
        for point_id in body["points"]:
            self.points.pop(point_id, None)
        return {}

    def _count(self, body):
        return {"count": sum(self._matches(i, body.get("filter")) for i in self.points)}

    def _scroll(self, body):
        ids = sorted(i for i in self.points if self._matches(i, body.get("filter")))
        ids = [i for i in ids if i >= (body.get("offset") or "")]
        limit = body["limit"]
        return {"points": [self._shown(i, body) for i in ids[:limit]],
                "next_page_offset": ids[limit] if len(ids) > limit else None}

    def _search(self, body):
        def closeness(point_id):
            return sum(a * b for a, b in zip(self.points[point_id]["vector"], body["vector"]))
        ids = [i for i in self.points if self._matches(i, body.get("filter"))]
        ids.sort(key=lambda i: (-closeness(i), i))
        return [{**self._shown(i, body), "score": closeness(i)} for i in ids[:body["limit"]]]

    def _batch(self, body):
        for operation in body["operations"]:
            for name, change in operation.items():
                for point_id in change["points"]:
                    payload = self.points[point_id]["payload"]
                    if name == "set_payload":
                        payload.update(json_module.loads(json_module.dumps(change["payload"])))
                    elif name == "delete_payload":
                        for key in change["keys"]:
                            payload.pop(key, None)
                    else:
                        raise AssertionError(f"not known: {name}")
        return []

    def _shown(self, point_id, body):
        point, wanted = self.points[point_id], body.get("with_payload", False)
        shown: dict = {"id": point_id}
        if wanted:
            shown["payload"] = {k: v for k, v in point["payload"].items()
                                if wanted is True or k in wanted}
        if body.get("with_vector"):
            shown["vector"] = point["vector"]
        return shown

    def _matches(self, point_id, wanted) -> bool:
        if not wanted:
            return True
        if "key" in wanted:
            value, match = self.points[point_id]["payload"].get(wanted["key"]), wanted["match"]
            if "phrase" in match:
                words = re.findall(r"\w+", str(value).lower())
                phrase = re.findall(r"\w+", match["phrase"].lower())
                return any(words[i:i + len(phrase)] == phrase for i in range(len(words)))
            return value in match["any"] if "any" in match else value == match["value"]
        should = wanted.get("should")
        return (all(self._matches(point_id, w) for w in wanted.get("must", []))
                and not any(self._matches(point_id, w) for w in wanted.get("must_not", []))
                and (not should or any(self._matches(point_id, w) for w in should)))

    # ----- the test side -----

    def payloads(self, source: str) -> list[dict]:
        """What is stored with the passages of *source*, in order."""
        found = [p["payload"] for p in self.points.values() if p["payload"]["source"] == source]
        return sorted(found, key=lambda payload: (payload["ingested_at"], payload["chunk_index"]))

    def marks(self, source: str) -> list[dict]:
        own = {"text", "creator", "title", "source", "source_type", "chunk_index", "ingested_at",
               "fingerprint"}
        return [{k: v for k, v in p.items() if k not in own} for p in self.payloads(source)]

    def copy(self) -> dict:
        return json_module.loads(json_module.dumps(self.points))
