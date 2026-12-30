"""Domain-specific exception hierarchy for Conjugata.

All runtime errors raised across chemistry, biophysics, transport PDEs,
pharmacokinetics, PLC compilation/verification, and GMP batch integrity
inherit from :class:`ConjugataError` so callers can handle subsystem
failures cleanly without catching broad standard exceptions.
"""

from __future__ import annotations


class ConjugataError(Exception):
    """Base exception for all Conjugata domain and numerical failures."""


class SMILESParseError(ConjugataError):
    """Raised when a SMILES molecular string cannot be tokenized or closed."""


class ConservationError(ConjugataError):
    """Raised when a numerical solver violates mass, mole, or charge balance."""


class DeconvolutionError(ConjugataError):
    """Raised when an analytical spectrum or matrix inversion is ill-posed."""


class PLCCompileError(ConjugataError):
    """Raised on lexical, syntactic, or static type errors in ST programs."""


class InterlockFaultError(ConjugataError):
    """Raised when a safety-interlock static check or runtime trip fails."""


class BatchIntegrityError(ConjugataError):
    """Raised when an ALCOA+ hash chain, Merkle root, or lot balance fails."""


class CalibrationError(ConjugataError):
    """Raised when parameter estimation fails to converge or is unidentifiable."""
