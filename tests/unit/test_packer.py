"""Unit tests for the VAD-region packer.

The packer is a pure function, so these need no model or audio.
"""

import itertools

from parakeet_asr.packer import pack_regions

SR = 16000
TARGET = 35 * SR
MAX = 50 * SR
JOIN_GAP = 3 * SR


def pack(regions: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Pack with the project's default sizing."""
    return pack_regions(
        regions,
        target_samples=TARGET,
        max_samples=MAX,
        join_gap_samples=JOIN_GAP,
    )


def test_empty_input_yields_no_chunks() -> None:
    assert pack([]) == []


def test_single_region_passes_through() -> None:
    assert pack([(0, 10 * SR)]) == [(0, 10 * SR)]


def test_adjacent_regions_within_gap_are_glued() -> None:
    # Two 1s regions separated by a 1s gap merge under the 3s join gap.
    assert pack([(0, SR), (2 * SR, 3 * SR)]) == [(0, 3 * SR)]


def test_regions_split_by_large_gap_stay_separate() -> None:
    # A 10s silent gap exceeds the 3s join gap, so the chunks do not merge.
    regions = [(0, SR), (11 * SR, 12 * SR)]
    assert pack(regions) == regions


def test_region_pushing_past_target_opens_new_chunk() -> None:
    # A 30s region plus a 10s region 1s later would span 41s (> 35s target) despite
    # being within the join gap, so they must not be glued.
    regions = [(0, 30 * SR), (31 * SR, 41 * SR)]
    assert pack(regions) == regions


def test_many_regions_pack_within_target_preserving_coverage() -> None:
    # Contiguous 5s regions 1s apart: gluing is bounded by target, not max, and the
    # packed chunks still span the full range of the input.
    regions = [(i * 6 * SR, i * 6 * SR + 5 * SR) for i in range(20)]
    chunks = pack(regions)
    assert all(end - start <= TARGET for start, end in chunks)
    assert chunks[0][0] == regions[0][0]
    assert chunks[-1][1] == regions[-1][1]


def test_region_over_max_is_force_split() -> None:
    # A single 120s region cannot be packed, only cut; the pieces must tile it.
    chunks = pack([(0, 120 * SR)])
    assert all(end - start <= MAX for start, end in chunks)
    assert chunks[0][0] == 0
    assert chunks[-1][1] == 120 * SR
    for (_, prev_end), (next_start, _) in itertools.pairwise(chunks):
        assert next_start == prev_end
