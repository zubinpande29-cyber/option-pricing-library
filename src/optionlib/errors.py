"""Exception types."""


class OptionValidationError(ValueError):
    """Raised when an input parameter is invalid (bad sign, type or range)."""


class NoImpliedVolError(ValueError):
    """Raised when a market price violates no-arbitrage bounds or no root exists."""
