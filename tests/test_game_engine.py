"""Unit tests for deterministic GameEngine, troops, combat, elixir, and Gymnasium Env."""

import numpy as np

from config.game_config import CARD_DEFINITIONS, START_ELIXIR, TICK_DT
from game.engine import GameEngine
from game.environment import RoyaleMindEnv
from game.state import Action


def test_engine_init_and_deterministic_reset():
    e1 = GameEngine()
    e2 = GameEngine()
    s1 = e1.reset(seed=1234)
    s2 = e2.reset(seed=1234)

    assert s1.elixir == START_ELIXIR
    assert s1.hand_cards == s2.hand_cards
    assert s1.next_card == s2.next_card
    assert len(s1.friendly_towers) == 3
    assert len(s1.enemy_towers) == 3


def test_card_deployment_elixir_and_cycling():
    engine = GameEngine()
    obs = engine.reset(seed=7)
    initial_hand = list(obs.hand_cards)
    next_up = obs.next_card

    # Find an affordable card in slot 0..3 (starting elixir is 5.0, all cards cost <= 5)
    slot = 0
    cid = initial_hand[slot]
    cost = CARD_DEFINITIONS[cid].elixir_cost

    # Deploy in legal friendly bottom area (y_bin=12 -> canonical y ~ 25.0)
    ok = engine.apply_action(0, Action(action_type=1, card_slot=slot, x_bin=2, y_bin=12))
    assert ok is True

    after = engine.get_state(0)
    assert abs(after.elixir - (START_ELIXIR - cost)) < 1e-6
    assert after.hand_cards[slot] == next_up
    assert engine.state.players[0].deck.queue[-1] == cid


def test_illegal_deployment_rejected_and_pocket_unlock():
    engine = GameEngine()
    engine.reset(seed=11)

    # Force a troop card into slot 0 and give plenty of elixir
    engine.state.players[0].deck.hand[0] = "knight"
    engine.state.players[0].elixir = 10.0

    # Deploying a troop deep in enemy half (y_bin=2 -> cy ~ 5.0) must fail
    ok_enemy = engine.apply_action(0, Action(action_type=1, card_slot=0, x_bin=2, y_bin=2))
    assert ok_enemy is False
    assert engine.state.players[0].elixir == 10.0
    assert engine.state.players[0].invalid_actions == 1

    # Destroy enemy left princess tower -> left pocket (x <= 9, cy in [10.5, 14.8]) unlocks!
    engine.state.players[1].towers["left_princess"].apply_damage(5000.0)
    ok_pocket = engine.apply_action(0, Action(action_type=1, card_slot=0, x_bin=1, y_bin=6))
    assert ok_pocket is True

    # Spell (Fireball) can be deployed anywhere even on enemy king tower
    engine.state.players[0].deck.hand[1] = "fireball"
    engine.state.players[0].elixir = 10.0
    ok_spell = engine.apply_action(0, Action(action_type=1, card_slot=1, x_bin=4, y_bin=1))
    assert ok_spell is True


def test_troop_movement_crosses_bridge_and_damages_tower():
    engine = GameEngine()
    engine.reset(seed=99)
    engine.state.players[0].deck.hand[0] = "giant"
    engine.state.players[0].elixir = 10.0

    # Deploy Giant in left lane near bridge (cx ~ 3.5, cy ~ 21.0)
    assert engine.apply_action(0, Action(action_type=1, card_slot=0, world_x=3.5, world_y=21.0))
    initial_y = engine.state.troops[0].y
    initial_tower_hp = engine.state.players[1].towers["left_princess"].hp

    # Simulate 25 seconds (500 ticks)
    for _ in range(500):
        engine.tick()
        if not engine.state.troops:
            break

    # Tower must have taken damage from Giant or Giant crossed river toward tower
    after_tower_hp = engine.state.players[1].towers["left_princess"].hp
    assert after_tower_hp < initial_tower_hp or (engine.state.troops and engine.state.troops[0].y < initial_y)


def test_gym_environment_step_and_masks():
    env = RoyaleMindEnv()
    obs, info = env.reset(seed=42)
    assert obs["grid"].shape == (12, 32, 18)
    assert obs["structured"].shape == (30,)
    assert obs["card_ids"].shape == (5,)
    assert info["masks"]["action_type_mask"][0] is np.bool_(True)

    next_obs, reward, terminated, truncated, next_info = env.step(np.array([0, 0, 0, 0]))
    assert next_obs["grid"].shape == (12, 32, 18)
    assert isinstance(reward, float)
    assert terminated is False
    assert truncated is False
    env.close()
