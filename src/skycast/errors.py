"""Domain exceptions raised by SkyCast."""


class SkyCastError(Exception):
    """Base class for expected SkyCast failures."""


class ConfigError(SkyCastError):
    """Configuration is missing or invalid."""


class DataSourceError(SkyCastError):
    """Source data is unavailable or invalid."""


class TemporarySourceError(DataSourceError):
    """A source failed in a way that may succeed on retry."""


class StorageError(SkyCastError):
    """A dataset could not be read or written."""


class OrchestrationError(SkyCastError):
    """The scheduler could not run a job."""


class ContractError(SkyCastError):
    """Stored data does not match the contract its readers expect."""


class EvaluationError(SkyCastError):
    """A model cannot be evaluated on the available data."""
