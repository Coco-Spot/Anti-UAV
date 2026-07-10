from anti_uav.manifest import _seeded_split


def test_hash_split_is_deterministic():
    digest = "a" * 64
    assert _seeded_split(digest, 42, 0.8) == _seeded_split(digest, 42, 0.8)


def test_duplicate_hashes_share_split():
    digest = "f" * 64
    splits = {_seeded_split(digest, 42, 0.8) for _ in range(20)}
    assert len(splits) == 1

