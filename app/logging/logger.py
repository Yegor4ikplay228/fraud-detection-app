import logging


class AppLogger:
    def __init__(self, name: str = "fraud_detection_app"):
        self.logger = logging.getLogger(name)

    def info(self, message: str) -> None:
        self.logger.info(message)

    def warning(self, message: str) -> None:
        self.logger.warning(message)

    def error(self, message: str) -> None:
        self.logger.error(message)


class AuditLogger:
    def log_event(self, user_id, event_type, entity_type, entity_id, message="") -> dict:
        return {
            "user_id": user_id,
            "event_type": event_type,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "message": message,
        }
