import numpy as np

from lm.retrieval import compare


def test_reordered_retrieval_has_same_union_but_shifted_depth():
    a = np.array([[[0, 1]], [[2, 3]]])
    b = a[::-1].copy()
    matrix, union, shifts = compare(a, b, 4)
    np.testing.assert_array_equal(matrix, [[0, 1], [1, 0]])
    assert union == 1
    np.testing.assert_array_equal(shifts, [1, 1, -1, -1])


def test_overlap_uses_set_union_and_averages_queries():
    a = np.array([[[0, 1], [0, 1]]])
    b = np.array([[[1, 2], [0, 1]]])
    matrix, union, _ = compare(a, b, 3)
    np.testing.assert_allclose(matrix, [[(1 / 3 + 1) / 2]])
    assert np.isclose(union, (1 / 3 + 1) / 2)
