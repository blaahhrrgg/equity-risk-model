import numpy
import pytest

import equity_risk_model


@pytest.mark.parametrize(
    "matrix, expected",
    [
        (numpy.diag([0.1, 0.2, 0.3]), True),  # Positive eigenvalues
        (numpy.diag([0.0, 0.2, 0.3]), True),  # Singular, but still PSD
        (numpy.diag([-0.1, -0.2, -0.3]), False),  # Negative eigenvalues
        (numpy.array([[9, 7], [6, 14]]), False),  # Non-symmetric
    ],
)
def test_is_positive_semidefinite(matrix, expected):
    assert equity_risk_model.correlation.is_positive_semidefinite(matrix) == expected
