"""A hard spend cap.

Before each request the harness reserves its worst-case cost: an upper bound on input
tokens times the input rate plus the output ceiling times the output rate. The request
is sent only if spent plus outstanding reservations plus this reservation stays within
the cap. After the response the reservation is replaced by the cost of measured usage.
Input tokens are bounded by bytes and output tokens by the ceiling, so measured cost
should not exceed the reservation and total spend should not exceed the cap. Measured
cost is always recorded as reported; any response that exceeds its reservation is
counted in ``bound_overruns`` rather than hidden.

A timeout or dropped connection may still be billed. Those attempts are charged at the
worst case. A rate-limit rejection is charged nothing.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass


class SpendCapExceeded(RuntimeError):
    """The next request could exceed the run's spend cap. The run stops."""


@dataclass
class Reservation:
    amount: float
    open: bool = True


class SpendLedger:
    def __init__(self, cap_usd: float) -> None:
        if cap_usd < 0:
            raise ValueError("spend cap must be non-negative")
        self.cap_usd = float(cap_usd)
        self.spent_usd = 0.0
        self.uncertain_usd = 0.0
        self.reserved_usd = 0.0
        # Responses whose measured cost exceeded their reservation. Should stay zero; a
        # nonzero count means the input bound in request.py is wrong for some model.
        self.bound_overruns = 0
        self._lock = threading.Lock()

    def reserve(self, worst_case_usd: float) -> Reservation:
        with self._lock:
            if self.spent_usd + self.reserved_usd + worst_case_usd > self.cap_usd + 1e-12:
                raise SpendCapExceeded(
                    f"next request could cost up to ${worst_case_usd:.6f}; spent "
                    f"${self.spent_usd:.6f} with ${self.reserved_usd:.6f} outstanding "
                    f"against a cap of ${self.cap_usd:.2f}"
                )
            self.reserved_usd += worst_case_usd
            return Reservation(worst_case_usd)

    def settle(self, reservation: Reservation, actual_usd: float) -> float:
        """Replace a reservation with the measured cost. Returns the charge."""
        with self._lock:
            if not reservation.open:
                raise RuntimeError("reservation already settled")
            reservation.open = False
            self.reserved_usd -= reservation.amount
            charge = float(actual_usd)
            if charge > reservation.amount + 1e-12:
                self.bound_overruns += 1
            self.spent_usd += charge
            return charge

    def charge_uncertain(self, reservation: Reservation) -> float:
        """Charge the worst case for an attempt that may have been billed."""
        with self._lock:
            reservation.open = False
            self.reserved_usd -= reservation.amount
            self.spent_usd += reservation.amount
            self.uncertain_usd += reservation.amount
            return reservation.amount

    def release(self, reservation: Reservation) -> None:
        """Drop a reservation for an attempt that was not billed."""
        with self._lock:
            if reservation.open:
                reservation.open = False
                self.reserved_usd -= reservation.amount
