from __future__ import annotations

import numpy


def is_positive_semidefinite(matrix: numpy.ndarray, tol: float = 1e-10) -> bool:
    """Check whether a matrix is positive semi-definite or not

    A symmetric matrix is positive semi-definite iff all of its eigenvalues
    are non-negative. `numpy.linalg.cholesky` is not used here as it requires
    strict positive-definiteness, rejecting a singular but genuinely positive
    semi-definite matrix (e.g. a diagonal specific-variance matrix with an
    exact zero entry for an asset with no return history yet).

    Parameters
    ----------
    matrix : numpy.ndarray
        A matrix
    tol : float, optional
        Eigenvalues within `tol` of zero are treated as zero, to absorb
        floating-point noise, by default 1e-10

    Returns
    -------
    bool
        True if the matrix is positive semidefinite, else False
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False

    if not numpy.allclose(matrix, matrix.T):
        return False

    return bool(numpy.all(numpy.linalg.eigvalsh(matrix) >= -tol))
