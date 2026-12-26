"""Tests for the UnionFind data structure."""
from union_find_decoder import UnionFind


def test_starts_as_singletons():
    uf = UnionFind(5)
    assert [uf.find(i) for i in range(5)] == list(range(5))
    assert all(uf.size(i) == 1 for i in range(5))


def test_union_merges_and_reports_it():
    uf = UnionFind(4)
    assert uf.union(0, 1) is True
    assert uf.find(0) == uf.find(1)
    assert uf.size(0) == uf.size(1) == 2
    assert uf.find(2) != uf.find(0)


def test_repeated_union_is_a_no_op():
    uf = UnionFind(3)
    uf.union(0, 1)
    assert uf.union(1, 0) is False
    assert uf.size(0) == 2


def test_merging_two_trees_is_transitive():
    uf = UnionFind(6)
    for a, b in [(0, 1), (2, 3), (1, 3)]:
        uf.union(a, b)
    assert len({uf.find(i) for i in range(4)}) == 1
    assert uf.size(2) == 4
    assert uf.size(4) == 1


def test_find_compresses_paths():
    uf = UnionFind(4)
    uf.parent = [0, 0, 1, 2]  # hand-built chain 3 -> 2 -> 1 -> 0
    assert uf.find(3) == 0
    assert uf.parent == [0, 0, 0, 0]
