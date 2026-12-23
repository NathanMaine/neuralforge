"""Errors shared across the knowledge backends."""


class BackendUnavailable(Exception):
    """A backend needed for retrieval could not be reached.

    Distinct from a successful search that matched nothing.
    """

    def __init__(self, backend: str):
        super().__init__(f"{backend} unavailable")
