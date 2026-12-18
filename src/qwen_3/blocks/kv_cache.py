# Externals
from pydantic import StrictInt


class KVCache:
    def __init__(
        self,
        n_layers: StrictInt
    ) -> None:
        self.cache = [None] * n_layers

    def get(
        self,
        layer_index: StrictInt,
    ):
        return self.cache[layer_index]

    def update(
        self,
        layer_index: StrictInt,
        value,
    ):
        self.cache[layer_index] = value

    def get_all(self):
        return self.cache

    def reset(self):
        for i in range(len(self.cache)):
            self.cache[i] = None
