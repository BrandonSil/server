"""Tests for playing the explicit copy of a track over an equally good clean one."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from music_assistant_models.enums import ContentType, MediaType
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import (
    AudioFormat,
    MediaItemMetadata,
    ProviderMapping,
    Radio,
    Track,
)

from music_assistant.controllers.streams.source_selection import SourceSelection
from music_assistant.controllers.streams.stream_sources import (
    DEFAULT_POLICY,
    StreamSourceMode,
    StreamSourcePolicy,
)
from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from music_assistant_models.media_items import MediaItemType

    from music_assistant.models.provider import Provider

OWN = "apple_music--own"
OTHER = "apple_music--other"
# the clean release has the lower id, so it wins the tie
CLEAN, EXPLICIT = "1445468999", "1445471060"
RATINGS: dict[str, bool | None] = {CLEAN: False, EXPLICIT: True}


def _mapping(
    item_id: str,
    instance: str = OWN,
    *,
    in_library: bool | None = True,
    content_type: ContentType = ContentType.AAC,
    bit_rate: int | None = None,
) -> ProviderMapping:
    """Build an Apple Music copy of a track."""
    audio_format = AudioFormat(content_type=content_type)
    if bit_rate is not None:
        audio_format.bit_rate = bit_rate
    return ProviderMapping(
        item_id=item_id,
        provider_domain="apple_music",
        provider_instance=instance,
        in_library=in_library,
        audio_format=audio_format,
    )


def _provider(
    instance: str = OWN,
    ratings: dict[str, bool | None] | None = None,
    *,
    is_streaming: bool = True,
) -> MagicMock:
    """Build a provider instance that rates its tracks as given and finds no others."""
    rated = RATINGS if ratings is None else ratings

    async def _get_track(item_id: str) -> Track:
        if item_id not in rated:
            raise MediaNotFoundError(item_id)
        return Track(
            item_id=item_id,
            provider=instance,
            name="Off da Zoinkys",
            provider_mappings=set(),
            metadata=MediaItemMetadata(explicit=rated[item_id]),
        )

    provider = MagicMock(spec=MusicProvider)
    provider.instance_id = instance
    provider.is_streaming_provider = is_streaming
    provider.get_track = AsyncMock(side_effect=_get_track)
    return provider


async def _order(
    candidates: list[tuple[ProviderMapping, Provider]],
    *,
    policy: StreamSourcePolicy = DEFAULT_POLICY,
    pinned: tuple[str, str] | None = None,
    media_item: MediaItemType | None = None,
) -> list[tuple[str, str]]:
    """Return the (instance, item id) of the candidates in the order they are tried."""
    selection = SourceSelection(MagicMock(), logging.getLogger("test"))
    item = media_item or Track(
        item_id="1458", provider="library", name="Off da Zoinkys", provider_mappings=set()
    )
    ordered = await selection.prefer_explicit_copy(candidates, item, policy, pinned)
    return [(provider.instance_id, mapping.item_id) for mapping, provider in ordered]


async def test_the_explicit_copy_goes_ahead_of_an_equally_good_clean_one() -> None:
    """The clean copy that won the tie on its id gives way, and stays as the fallback."""
    own, other = _provider(), _provider(OTHER)
    order = await _order(
        [
            (_mapping(CLEAN), own),
            (_mapping(EXPLICIT), own),
            (_mapping(EXPLICIT, OTHER), other),
        ]
    )
    assert order == [(OWN, EXPLICIT), (OWN, CLEAN), (OTHER, EXPLICIT)]


async def test_an_unknown_bit_rate_is_as_good_as_the_assumed_one() -> None:
    """A copy without a known bit rate ties with one of 320 kbps."""
    own = _provider()
    order = await _order(
        [(_mapping(CLEAN, bit_rate=320), own), (_mapping(EXPLICIT, bit_rate=0), own)]
    )
    assert order[0] == (OWN, EXPLICIT)


async def test_an_explicit_copy_outside_the_library_goes_ahead() -> None:
    """Being in the account's library does not make the clean copy the better one."""
    own = _provider()
    order = await _order([(_mapping(CLEAN), own), (_mapping(EXPLICIT, in_library=None), own)])
    assert order[0] == (OWN, EXPLICIT)


async def test_explicit_copies_keep_their_order() -> None:
    """Several explicit copies are tried in the order the ranking gave them."""
    own = _provider(ratings={"1": False, "2": True, "3": False, "4": True})
    order = await _order([(_mapping(item_id), own) for item_id in ("1", "2", "3", "4")])
    assert [item_id for _, item_id in order] == ["2", "4", "1", "3"]


@pytest.mark.parametrize("rating", [True, None])
async def test_a_first_copy_that_is_not_clean_stays_first(rating: bool | None) -> None:
    """An explicit or unrated first copy is kept, without looking up the others."""
    own = _provider(ratings={CLEAN: rating, EXPLICIT: True})
    order = await _order([(_mapping(CLEAN), own), (_mapping(EXPLICIT), own)])
    assert order == [(OWN, CLEAN), (OWN, EXPLICIT)]
    own.get_track.assert_awaited_once_with(CLEAN)


async def test_a_clean_copy_of_better_quality_stays_first() -> None:
    """The preference only settles ties: a better copy is not given up for an explicit one."""
    own = _provider()
    order = await _order(
        [(_mapping(CLEAN, content_type=ContentType.FLAC), own), (_mapping(EXPLICIT), own)]
    )
    assert order[0] == (OWN, CLEAN)
    own.get_track.assert_not_awaited()


async def test_a_copy_on_another_instance_does_not_go_ahead() -> None:
    """The playback user's own account is not given up for another account's explicit copy."""
    own, other = _provider(), _provider(OTHER)
    order = await _order([(_mapping(CLEAN), own), (_mapping(EXPLICIT, OTHER), other)])
    assert order[0] == (OWN, CLEAN)
    own.get_track.assert_not_awaited()


async def test_a_pinned_clean_copy_stays_first() -> None:
    """A clean album or playlist entry that was asked for plays as listed."""
    own = _provider()
    candidates: list[tuple[ProviderMapping, Provider]] = [
        (_mapping(CLEAN), own),
        (_mapping(EXPLICIT), own),
    ]
    assert (await _order(candidates, pinned=(OWN, CLEAN)))[0] == (OWN, CLEAN)
    # a policy that ranks every track on its own does not honor the pin either
    per_track = StreamSourcePolicy(mode=StreamSourceMode.BEST_QUALITY_PER_TRACK)
    order = await _order(candidates, pinned=(OWN, CLEAN), policy=per_track)
    assert order[0] == (OWN, EXPLICIT)


@pytest.mark.parametrize("missing", [CLEAN, EXPLICIT])
async def test_a_failed_lookup_keeps_the_order(missing: str) -> None:
    """A copy whose rating can not be looked up changes nothing."""
    own = _provider(ratings={k: v for k, v in RATINGS.items() if k != missing})
    order = await _order([(_mapping(CLEAN), own), (_mapping(EXPLICIT), own)])
    assert order == [(OWN, CLEAN), (OWN, EXPLICIT)]


async def test_an_unexpected_lookup_error_keeps_the_order() -> None:
    """A provider answering with something unreadable does not keep the track from playing."""
    own = _provider()
    own.get_track = AsyncMock(side_effect=KeyError("data"))
    order = await _order([(_mapping(CLEAN), own), (_mapping(EXPLICIT), own)])
    assert order == [(OWN, CLEAN), (OWN, EXPLICIT)]


async def test_a_slow_lookup_keeps_the_order() -> None:
    """A track does not wait longer than the timeout for its rating."""
    own = _provider()

    async def _never(item_id: str) -> Track:
        await asyncio.Event().wait()
        raise AssertionError(item_id)

    own.get_track = _never
    with patch(
        "music_assistant.controllers.streams.source_selection.EXPLICIT_COPY_LOOKUP_TIMEOUT", 0.01
    ):
        order = await _order([(_mapping(CLEAN), own), (_mapping(EXPLICIT), own)])
    assert order == [(OWN, CLEAN), (OWN, EXPLICIT)]


async def test_other_media_and_local_libraries_are_left_alone() -> None:
    """Only tracks of a streaming service are looked up."""
    own, local = _provider(), _provider(is_streaming=False)
    radio = Radio(item_id="1", provider="library", name="Radio", provider_mappings=set())
    assert radio.media_type == MediaType.RADIO
    await _order([(_mapping(CLEAN), own), (_mapping(EXPLICIT), own)], media_item=radio)
    await _order([(_mapping(CLEAN), local), (_mapping(EXPLICIT), local)])
    assert await _order([]) == []
    own.get_track.assert_not_awaited()
    local.get_track.assert_not_awaited()
