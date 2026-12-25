"""Infrastructure failures, distinct from a successful empty search."""


class RetrievalUnavailableError(RuntimeError):
    def __init__(self, dependency, collection=None, *, timed_out=False):
        super().__init__(f"{dependency} retrieval unavailable")
        self.dependency = dependency
        self.collection = collection
        self.timed_out = timed_out

    @classmethod
    def from_exception(cls, exc, dependency, collection=None):
        if isinstance(exc, cls):
            return exc
        seen = set()
        current = exc
        timed_out = False
        while isinstance(current, BaseException) and id(current) not in seen:
            seen.add(id(current))
            timed_out |= isinstance(current, TimeoutError) or 'timeout' in type(current).__name__.lower()
            current = getattr(current, 'source', None) or current.__cause__
        return cls(dependency, collection, timed_out=timed_out)

    def public_details(self):
        return {'dependency': self.dependency, 'collection': self.collection,
                'stage': 'retrieval', 'retrieval_status': 'FAILED'}
