"""Greedy packing of raw VAD speech regions into transcription chunks.

The model's ONNX export silently returns an empty string for inputs longer than roughly
60-80 seconds, so audio must be split. Feeding it many tiny fragments makes it
hallucinate filler at fragment edges, so we pack raw speech regions into a few large
chunks instead: glue consecutive regions together while the next region is close enough
and the chunk stays under a maximum, cutting only at real silence boundaries.
"""


def pack_regions(
    regions: list[tuple[int, int]],
    *,
    target_samples: int,
    max_samples: int,
    join_gap_samples: int,
) -> list[tuple[int, int]]:
    """Pack raw speech regions into a smaller number of larger chunks.

    Parameters
    ----------
    regions : list[tuple[int, int]]
        Raw ``(start, end)`` speech regions in samples, in order.
    target_samples : int
        Preferred chunk size. A region is glued on only if the resulting chunk stays
        within this, so packed chunks land at or below target.
    max_samples : int
        Hard upper bound. Packing never exceeds it (target is the tighter bound); it
        applies to the force-split of a single region longer than the maximum on its
        own.
    join_gap_samples : int
        Two consecutive regions separated by no more than this are candidates to be
        glued into the same chunk.

    Returns
    -------
    list[tuple[int, int]]
        Packed ``(start, end)`` chunks in samples.
    """
    chunks: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None

    for start, end in regions:
        if cur is None:
            cur = (start, end)
            continue

        cur_start, cur_end = cur
        gap = start - cur_end
        would_span = end - cur_start
        # Glue onto the current chunk only while the silence gap is small enough and
        # the *result* stays within target. Testing the result rather than the
        # pre-extension size is what keeps chunks near the target instead of routinely
        # overshooting it toward max. A region that would overshoot target opens a new
        # chunk, so max is reached only by a single region too long to place (handled
        # by the force-split below).
        if gap <= join_gap_samples and would_span <= target_samples:
            cur = (cur_start, end)
        else:
            chunks.append(cur)
            cur = (start, end)

    if cur is not None:
        chunks.append(cur)

    # Force-split any chunk still longer than the maximum (a single region can exceed
    # it on its own). Splitting at the max keeps every piece under the model's length
    # cliff.
    result: list[tuple[int, int]] = []
    for start, end in chunks:
        pos = start
        while end - pos > max_samples:
            result.append((pos, pos + max_samples))
            pos += max_samples
        result.append((pos, end))

    return result
