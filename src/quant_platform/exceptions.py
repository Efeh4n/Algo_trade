"""Domain-specific exceptions used across the platform."""


class QuantPlatformError(Exception):
    """Base exception for platform errors."""


class ConfigurationError(QuantPlatformError):
    """Raised when configuration is missing, invalid, or inconsistent."""


class DataValidationError(QuantPlatformError):
    """Raised when market or macro data fails validation."""


class ExecutionError(QuantPlatformError):
    """Raised when order execution cannot be completed safely."""


class BrokerError(QuantPlatformError):
    """Raised when an external broker request fails."""


class RiskLimitError(QuantPlatformError):
    """Raised when an action would breach a configured risk limit."""
