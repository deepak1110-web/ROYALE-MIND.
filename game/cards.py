"""Card deck, hand cycling, and card lookup utilities."""

from dataclasses import dataclass, field
import random
from typing import List, Optional

from config.game_config import CARD_DEFINITIONS, DEFAULT_DECK, CardDef


def get_card_def(card_id: str) -> CardDef:
    """Return the immutable CardDef for a given card_id."""
    return CARD_DEFINITIONS[card_id]


@dataclass
class PlayerDeck:
    """Manages a player's 4-card active hand and 4-card cycle queue."""

    hand: List[str] = field(default_factory=list)
    queue: List[str] = field(default_factory=list)

    @classmethod
    def from_seed(cls, rng: random.Random, deck_cards: Optional[List[str]] = None) -> "PlayerDeck":
        cards = list(deck_cards or DEFAULT_DECK)
        rng.shuffle(cards)
        return cls(hand=cards[:4], queue=cards[4:])

    @property
    def next_card(self) -> str:
        return self.queue[0]

    def can_afford(self, slot: int, elixir: float) -> bool:
        if slot < 0 or slot >= len(self.hand):
            return False
        card = CARD_DEFINITIONS[self.hand[slot]]
        return elixir >= float(card.elixir_cost)

    def play_slot(self, slot: int) -> str:
        """Consume the card at `slot`, replace it from queue, and cycle played card to back."""
        if slot < 0 or slot >= len(self.hand):
            raise IndexError(f"Invalid hand slot: {slot}")
        played = self.hand[slot]
        next_up = self.queue.pop(0)
        self.hand[slot] = next_up
        self.queue.append(played)
        return played

    def clone(self) -> "PlayerDeck":
        return PlayerDeck(hand=list(self.hand), queue=list(self.queue))
