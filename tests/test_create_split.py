import numpy as np

from src.data.create_split import create_group_split


def test_group_split_is_reproducible_disjoint_and_class_complete():
    kepids = np.repeat(np.arange(100, 180), 2)
    labels = np.repeat(np.arange(80) % 2, 2)
    first = create_group_split(kepids, labels, seed=42)
    second = create_group_split(kepids, labels, seed=42)
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)
        assert set(labels[left]) == {0, 1}
    groups = [set(kepids[index]) for index in first]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
