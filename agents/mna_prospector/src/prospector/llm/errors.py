"""What can go wrong with a model call, by what the caller may do about it."""

from __future__ import annotations


class ModelCallError(RuntimeError):
    """A model call that produced no usable result."""


class InvalidAnswerError(ModelCallError):
    """The model answered, but not in a usable form, and the corrected retry failed as well."""


class ProviderRejectedError(ModelCallError):
    """The provider definitely did not run the request, so it is safe to send again."""


class ProviderSetupError(RuntimeError):
    """The key, account or model name is wrong, so every other call would fail as well.

    This is not a `ModelCallError`: steps may work around one bad call, but not around this.
    """


class ProviderAmbiguousError(ModelCallError):
    """The connection failed after the request may have been accepted and billed."""


class IndeterminateCallError(ModelCallError):
    """An earlier attempt may have been billed. An operator must allow the retry."""


class WaitingCallError(IndeterminateCallError):
    """The call was cut off earlier, and nothing was sent this time."""


class PricingError(RuntimeError):
    """A price needed for a paid run is missing or too old."""


class BudgetExceededError(RuntimeError):
    """The next call could take spending past a limit."""

    def __init__(self, budget: str) -> None:
        super().__init__(f"{budget} budget reached")
        self.budget = budget
