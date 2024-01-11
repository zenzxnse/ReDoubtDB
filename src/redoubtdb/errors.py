"""Database error hierarchy with stable protocol codes."""

from __future__ import annotations


class RedoubtError(Exception):
    """Base class for errors safe to return through the wire protocol."""

    code = "INTERNAL_ERROR"

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": str(self)}


class SQLSyntaxError(RedoubtError):
    code = "SYNTAX_ERROR"


class BindError(RedoubtError):
    code = "BIND_ERROR"


class CatalogError(RedoubtError):
    code = "CATALOG_ERROR"


class ConstraintViolation(RedoubtError):
    code = "CONSTRAINT_VIOLATION"


class TransactionError(RedoubtError):
    code = "TRANSACTION_ERROR"


class SerializationFailure(TransactionError):
    code = "SERIALIZATION_FAILURE"


class CommitPublicationError(TransactionError):
    code = "COMMIT_DURABLE"


class DeadlockDetected(TransactionError):
    code = "DEADLOCK_DETECTED"


class LockTimeout(TransactionError):
    code = "LOCK_TIMEOUT"


class StorageError(RedoubtError):
    code = "STORAGE_ERROR"


class CorruptionError(StorageError):
    code = "CORRUPTION"


class ProtocolError(RedoubtError):
    code = "PROTOCOL_ERROR"
