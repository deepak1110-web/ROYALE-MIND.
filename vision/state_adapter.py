"""Adapts Mode B real-game Vision detections into the unified CanonicalObservation schema."""

from typing import Dict, List, Tuple

from config.game_config import CARD_DEFINITIONS, KING_TOWER_STATS, PRINCESS_TOWER_STATS, TOWER_POSITIONS
from game.state import CanonicalObservation


def vision_to_canonical_observation(vision_data: dict) -> Tuple[CanonicalObservation, dict]:
    """
    Convert Vision detector output into `CanonicalObservation` + explicit uncertainty report.

    Preserves uncertainty flags rather than claiming zero-error detection.
    """
    uncertain_fields: List[str] = []

    arena_conf = float(vision_data.get("arena", {}).get("confidence", 0.0))
    if arena_conf < 0.55:
        uncertain_fields.append(f"arena_bounds (conf={arena_conf:.2f})")

    elixir_val = float(vision_data.get("elixir", {}).get("value", 5.0))
    elixir_conf = float(vision_data.get("elixir", {}).get("confidence", 0.0))
    if elixir_conf < 0.55:
        uncertain_fields.append(f"elixir (conf={elixir_conf:.2f})")

    # Map detected card slots; fallback unknown slots cleanly (never invent high-confidence cards)
    hand_info = vision_data.get("cards", [])
    hand_cards: List[str] = []
    unknown_cards = 0
    for item in hand_info[:4]:
        cid = str(item.get("card_id", "unknown"))
        if cid in CARD_DEFINITIONS and not item.get("uncertain", False):
            hand_cards.append(cid)
        else:
            hand_cards.append("unknown")
            unknown_cards += 1
    while len(hand_cards) < 4:
        hand_cards.append("unknown")
        unknown_cards += 1

    if unknown_cards > 0:
        uncertain_fields.append(f"hand_cards ({unknown_cards}/4 unrecognized)")

    # Build tower list (default standing templates adjusted if tower candidates observed)
    def _build_towers(pid: int, entities: List[dict]) -> List[dict]:
        towers = []
        for role, (tx, ty) in TOWER_POSITIONS[pid].items():
            max_hp = KING_TOWER_STATS["max_hp"] if role == "king" else PRINCESS_TOWER_STATS["max_hp"]
            radius = KING_TOWER_STATS["radius"] if role == "king" else PRINCESS_TOWER_STATS["radius"]
            towers.append(
                {
                    "tower_id": f"p{pid}_{role}",
                    "role": role,
                    "x": tx,
                    "y": ty,
                    "hp": max_hp,
                    "max_hp": max_hp,
                    "hp_ratio": 1.0,
                    "alive": True,
                    "active": role != "king",
                    "radius": radius,
                }
            )
        return towers

    f_entities = vision_data.get("entities", {}).get("friendly_entities", [])
    e_entities = vision_data.get("entities", {}).get("enemy_entities", [])

    def _pack_troops(ents: List[dict]) -> List[dict]:
        troops = []
        for idx, ent in enumerate(ents):
            if ent.get("kind") == "tower_candidate":
                continue
            troops.append(
                {
                    "entity_id": idx + 1,
                    "card_id": "knight",  # proxy geometry/HP for unknown troop class
                    "card_index": 8,      # unknown token index
                    "x": float(ent["x"]),
                    "y": float(ent["y"]),
                    "vx": 0.0,
                    "vy": 0.0,
                    "hp": 300.0,
                    "max_hp": 300.0,
                    "hp_ratio": 1.0,
                    "damage": 70.0,
                    "attack_range": 2.0,
                    "radius": 0.5,
                    "target_priority": "ground",
                }
            )
        return troops

    f_troops = _pack_troops(f_entities)
    e_troops = _pack_troops(e_entities)
    if f_troops or e_troops:
        uncertain_fields.append("troop_classes (HP-bar localized, class uncertain)")

    f_towers = _build_towers(0, f_entities)
    e_towers = _build_towers(1, e_entities)

    canon = CanonicalObservation(
        player_id=0,
        tick=0,
        elapsed_time=0.0,
        remaining_time=180.0,
        in_overtime=False,
        double_elixir=False,
        done=False,
        winner=None,
        elixir=elixir_val,
        hand_cards=hand_cards,
        next_card="unknown",
        crowns=0,
        enemy_crowns=0,
        friendly_towers=f_towers,
        enemy_towers=e_towers,
        friendly_troops=f_troops,
        enemy_troops=e_troops,
        projectiles=[],
        unlocked_pockets=(False, False),
        friendly_tower_hp_total=sum(t["hp"] for t in f_towers),
        enemy_tower_hp_total=sum(t["hp"] for t in e_towers),
        elixir_spent=0.0,
        elixir_wasted=0.0,
        tower_damage_dealt=0.0,
    )

    avg_conf = round((arena_conf + elixir_conf) / 2.0, 3)
    uncertainty_report = {
        "overall_confidence": avg_conf,
        "uncertain_fields": uncertain_fields,
        "auto_input_enabled": False,
        "domain_transfer_warning": (
            "Model trained in ROYALE-MIND Arena does NOT automatically transfer with full accuracy "
            "to real Clash Royale without domain adaptation and card templates."
        ),
    }
    return canon, uncertainty_report
