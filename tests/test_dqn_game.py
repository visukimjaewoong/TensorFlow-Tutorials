"""Unit tests for the DQN Game module (12 - DQN/game.py)."""
import sys
import os
import numpy as np

# Add the DQN module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '12 - DQN'))

# Mock matplotlib before importing Game to avoid display requirement
import unittest
from unittest.mock import patch, MagicMock

with patch.dict('sys.modules', {
    'matplotlib': MagicMock(),
    'matplotlib.pyplot': MagicMock(),
    'matplotlib.patches': MagicMock(),
}):
    from game import Game


class TestGameInit(unittest.TestCase):
    """Test Game initialization."""

    def setUp(self):
        self.game = Game(6, 10, show_game=False)

    def test_screen_dimensions(self):
        self.assertEqual(self.game.screen_width, 6)
        self.assertEqual(self.game.screen_height, 10)

    def test_road_dimensions(self):
        self.assertEqual(self.game.road_width, 3)
        self.assertEqual(self.game.road_left, 2)
        self.assertEqual(self.game.road_right, 4)

    def test_initial_car_position(self):
        self.assertEqual(self.game.car["col"], 0)
        self.assertEqual(self.game.car["row"], 2)

    def test_initial_blocks(self):
        self.assertEqual(len(self.game.block), 2)
        self.assertEqual(self.game.block[0]["speed"], 1)
        self.assertEqual(self.game.block[1]["speed"], 2)

    def test_initial_rewards(self):
        self.assertEqual(self.game.total_reward, 0.0)
        self.assertEqual(self.game.current_reward, 0.0)
        self.assertEqual(self.game.total_game, 0)


class TestGameReset(unittest.TestCase):
    """Test Game.reset() method."""

    def setUp(self):
        self.game = Game(6, 10, show_game=False)

    def test_reset_increments_total_game(self):
        self.game.reset()
        self.assertEqual(self.game.total_game, 1)
        self.game.reset()
        self.assertEqual(self.game.total_game, 2)

    def test_reset_clears_current_reward(self):
        self.game.current_reward = 50
        self.game.reset()
        self.assertEqual(self.game.current_reward, 0)

    def test_reset_centers_car(self):
        self.game.reset()
        self.assertEqual(self.game.car["col"], 3)  # screen_width / 2

    def test_reset_returns_state(self):
        state = self.game.reset()
        self.assertIsInstance(state, np.ndarray)
        self.assertEqual(state.shape, (6, 10))

    def test_reset_places_blocks_on_road(self):
        for _ in range(20):
            self.game.reset()
            for block in self.game.block:
                self.assertGreaterEqual(block["col"], self.game.road_left)
                self.assertLessEqual(block["col"], self.game.road_right)


class TestGameGetState(unittest.TestCase):
    """Test Game._get_state() method."""

    def setUp(self):
        self.game = Game(6, 10, show_game=False)

    def test_state_shape(self):
        state = self.game._get_state()
        self.assertEqual(state.shape, (6, 10))

    def test_state_contains_car(self):
        self.game.car["col"] = 3
        self.game.car["row"] = 2
        state = self.game._get_state()
        self.assertEqual(state[3, 2], 1)

    def test_state_contains_blocks_when_on_screen(self):
        self.game.block[0]["col"] = 2
        self.game.block[0]["row"] = 5
        self.game.block[1]["col"] = 4
        self.game.block[1]["row"] = 7
        state = self.game._get_state()
        self.assertEqual(state[2, 5], 1)
        self.assertEqual(state[4, 7], 1)

    def test_state_excludes_offscreen_blocks(self):
        self.game.block[0]["col"] = 2
        self.game.block[0]["row"] = 15  # off screen (> height)
        state = self.game._get_state()
        # Should not crash and block should not appear
        self.assertEqual(np.sum(state), 1 + 1)  # car + only 1 visible block


class TestGameUpdateCar(unittest.TestCase):
    """Test Game._update_car() method."""

    def setUp(self):
        self.game = Game(6, 10, show_game=False)
        self.game.car["col"] = 3  # middle of road

    def test_move_left(self):
        self.game._update_car(-1)
        self.assertEqual(self.game.car["col"], 2)

    def test_move_right(self):
        self.game._update_car(1)
        self.assertEqual(self.game.car["col"], 4)

    def test_stay(self):
        self.game._update_car(0)
        self.assertEqual(self.game.car["col"], 3)

    def test_cannot_exceed_left_boundary(self):
        self.game.car["col"] = self.game.road_left
        self.game._update_car(-1)
        self.assertEqual(self.game.car["col"], self.game.road_left)

    def test_cannot_exceed_right_boundary(self):
        self.game.car["col"] = self.game.road_right
        self.game._update_car(1)
        self.assertEqual(self.game.car["col"], self.game.road_right)


class TestGameUpdateBlock(unittest.TestCase):
    """Test Game._update_block() method."""

    def setUp(self):
        self.game = Game(6, 10, show_game=False)

    def test_block_moves_down_by_speed(self):
        self.game.block[0]["row"] = 8
        self.game.block[0]["speed"] = 1
        self.game._update_block()
        self.assertEqual(self.game.block[0]["row"], 7)

    def test_fast_block_moves_more(self):
        self.game.block[1]["row"] = 8
        self.game.block[1]["speed"] = 2
        self.game._update_block()
        self.assertEqual(self.game.block[1]["row"], 6)

    def test_block_resets_when_reaches_bottom(self):
        self.game.block[0]["row"] = 0
        reward = self.game._update_block()
        # Block should be reset to top (screen_height)
        self.assertEqual(self.game.block[0]["row"], self.game.screen_height)
        # Should get reward for dodging
        self.assertGreaterEqual(reward, 1)

    def test_reward_for_dodging_both_blocks(self):
        self.game.block[0]["row"] = 0
        self.game.block[1]["row"] = 0
        reward = self.game._update_block()
        self.assertEqual(reward, 2)


class TestGameIsGameover(unittest.TestCase):
    """Test Game._is_gameover() method."""

    def setUp(self):
        self.game = Game(6, 10, show_game=False)
        self.game.total_game = 1

    def test_no_collision(self):
        self.game.car["col"] = 3
        self.game.car["row"] = 2
        self.game.block[0]["col"] = 2
        self.game.block[0]["row"] = 5
        self.game.block[1]["col"] = 4
        self.game.block[1]["row"] = 8
        self.assertFalse(self.game._is_gameover())

    def test_collision_with_block1(self):
        self.game.car["col"] = 3
        self.game.car["row"] = 2
        self.game.block[0]["col"] = 3
        self.game.block[0]["row"] = 2
        self.assertTrue(self.game._is_gameover())

    def test_collision_with_block2(self):
        self.game.car["col"] = 3
        self.game.car["row"] = 2
        self.game.block[1]["col"] = 3
        self.game.block[1]["row"] = 2
        self.assertTrue(self.game._is_gameover())

    def test_gameover_adds_to_total_reward(self):
        self.game.current_reward = 10
        self.game.car["col"] = 3
        self.game.car["row"] = 2
        self.game.block[0]["col"] = 3
        self.game.block[0]["row"] = 2
        self.game._is_gameover()
        self.assertEqual(self.game.total_reward, 10)


class TestGameStep(unittest.TestCase):
    """Test Game.step() method."""

    def setUp(self):
        self.game = Game(6, 10, show_game=False)
        self.game.reset()

    def test_step_returns_tuple(self):
        result = self.game.step(1)  # stay
        self.assertEqual(len(result), 3)
        state, reward, terminal = result
        self.assertIsInstance(state, np.ndarray)
        self.assertIsInstance(reward, (int, float))
        self.assertIsInstance(terminal, bool)

    def test_step_stay_gives_stable_reward(self):
        # Position car and blocks so no collision
        self.game.car["col"] = 3
        self.game.car["row"] = 2
        self.game.block[0]["col"] = 2
        self.game.block[0]["row"] = 8
        self.game.block[1]["col"] = 4
        self.game.block[1]["row"] = 9
        _, reward, terminal = self.game.step(1)  # stay
        self.assertFalse(terminal)
        # stable_reward = 1/screen_height when action==1
        self.assertGreaterEqual(reward, 1.0 / self.game.screen_height)

    def test_step_collision_gives_negative_reward(self):
        self.game.car["col"] = 3
        self.game.car["row"] = 2
        # Place block right where car will be after movement
        self.game.block[0]["col"] = 3
        self.game.block[0]["row"] = 2
        self.game.block[0]["speed"] = 0  # don't move block
        _, reward, terminal = self.game.step(1)
        self.assertTrue(terminal)
        self.assertEqual(reward, -2)

    def test_step_left_action(self):
        self.game.car["col"] = 3
        self.game.block[0]["row"] = 9
        self.game.block[1]["row"] = 9
        self.game.step(0)  # left
        self.assertEqual(self.game.car["col"], 2)

    def test_step_right_action(self):
        self.game.car["col"] = 3
        self.game.block[0]["row"] = 9
        self.game.block[1]["row"] = 9
        self.game.step(2)  # right
        self.assertEqual(self.game.car["col"], 4)


if __name__ == '__main__':
    unittest.main()
