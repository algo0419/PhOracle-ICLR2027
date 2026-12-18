import numpy as np
import phoracle
from phoracle._physics.core import library as lib
from phoracle.physics.source_propagation import TwoModeSPDC


def bare_solver() -> TwoModeSPDC:
    solver = TwoModeSPDC.__new__(TwoModeSPDC)
    solver.N_s = 2
    solver.N_i = 3
    return solver


def test_first_magnus_term_block_structure() -> None:
    solver = bare_solver()
    B = np.arange(6, dtype=np.float64).reshape(2, 3) + 0.25j
    I = 0.3 - 0.7j

    coupling = B * np.conj(I)
    expected = 1j * np.block(
        [
            [np.zeros((2, 2)), coupling],
            [-lib.dagger(coupling), np.zeros((3, 3))],
        ]
    )

    np.testing.assert_allclose(solver._get_Omega_first_term(B, I), expected)


def test_second_magnus_term_block_structure() -> None:
    solver = bare_solver()
    B = np.arange(6, dtype=np.float64).reshape(2, 3) + 0.25j
    D1 = np.asarray([[1.0, 0.2j], [-0.2j, 2.0]])
    D2 = np.asarray(
        [[3.0, 0.1j, 0.0], [-0.1j, 4.0, 0.3j], [0.0, -0.3j, 5.0]]
    )
    J = -0.4 + 0.6j

    coupling = (D1 @ B + B @ np.conj(D2)) * np.conj(J)
    expected = np.block(
        [
            [np.zeros((2, 2)), coupling],
            [lib.dagger(coupling), np.zeros((3, 3))],
        ]
    )

    np.testing.assert_allclose(
        solver._get_Omega_second_term(B, D1, D2, J), expected
    )


def test_cell_generator_is_sum_of_exposed_magnus_terms() -> None:
    solver = bare_solver()
    dimension = solver.N_s + solver.N_i
    first = np.eye(dimension, dtype=np.complex128)
    second = 2j * np.eye(dimension, dtype=np.complex128)
    d1 = np.diag([1.0, 2.0]).astype(np.complex128)
    d2 = np.diag([3.0, 4.0, 5.0]).astype(np.complex128)
    solver._get_cell_generator_terms = lambda _: (
        first,
        second,
        d1,
        d2,
        0.125,
    )

    generator, actual_d1, actual_d2, dz = solver._get_cell_generator(7)

    np.testing.assert_allclose(generator, first + second)
    np.testing.assert_allclose(actual_d1, d1)
    np.testing.assert_allclose(actual_d2, d2)
    assert dz == 0.125
