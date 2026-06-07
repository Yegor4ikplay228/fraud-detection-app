from typing import Protocol, Any


class RepositoryProtocol(Protocol):
    def add(self, entity: Any) -> Any: ...
    def get(self, entity_id: Any) -> Any: ...
    def list(self) -> list[Any]: ...
    def delete(self, entity_id: Any) -> None: ...


class InMemoryRepository:
    def __init__(self):
        self._items = {}

    def add(self, entity):
        entity_id = len(self._items) + 1
        self._items[entity_id] = entity
        return entity_id

    def get(self, entity_id):
        return self._items.get(entity_id)

    def list(self):
        return list(self._items.values())

    def delete(self, entity_id):
        self._items.pop(entity_id, None)


DatasetRepository = InMemoryRepository
ExperimentRepository = InMemoryRepository
ModelRepository = InMemoryRepository
PredictionRepository = InMemoryRepository
UserRepository = InMemoryRepository
AuditLogRepository = InMemoryRepository
