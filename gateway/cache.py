import hashlib
import json
import time
from collections import OrderedDict


def make_key(model: str, messages: list, temperature: float, tools=None) -> str:
    blob = json.dumps({"m": model, "msgs": messages, "t": temperature, "tools": tools}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


class TTLCache:
    """In-memory LRU cache with expiry. Swap for Redis later behind the same get/set interface."""

    def __init__(self, ttl: float = 300, max_items: int = 1000, clock=time.monotonic):
        self.ttl, self.max_items, self.clock = ttl, max_items, clock
        self._data: OrderedDict = OrderedDict()

    def get(self, key):
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if self.clock() > expires:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key, value) -> None:
        self._data[key] = (self.clock() + self.ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)
