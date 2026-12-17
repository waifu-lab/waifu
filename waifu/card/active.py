from typing import Optional

from waifu.card.parser import NormalizedCard


class ActiveCharacter:
    """Mutable holder for the currently active character card."""

    def __init__(self, card: Optional[NormalizedCard] = None) -> None:
        self._card = card

    @property
    def card(self) -> Optional[NormalizedCard]:
        return self._card

    @property
    def name(self) -> Optional[str]:
        return self._card.name if self._card is not None else None

    def set(self, card: Optional[NormalizedCard]) -> None:
        self._card = card
