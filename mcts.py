import numpy as np
import math
from typing import Dict, List, Optional, Tuple
from game import TicTacToeGame


class MCTSNode:
    """Node in the Monte Carlo Tree Search"""

    def __init__(self, game_state: TicTacToeGame, parent=None, action=None, prior_prob=0.0):
        self.game_state = game_state.copy()
        self.parent = parent
        self.action = action  # Action that led to this node
        self.prior_prob = prior_prob

        self.children: Dict[int, MCTSNode] = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False

    def is_leaf(self) -> bool:
        """Check if this is a leaf node"""
        return not self.is_expanded

    def is_terminal(self) -> bool:
        """Check if this is a terminal node (game over)"""
        return self.game_state.game_over

    def get_ucb_score(self, c_puct: float = 1.0) -> Dict[int, float]:
        """计算所有子节点的UCB分数"""
        scores = {}

        for action, child in self.children.items():
            if child.visit_count == 0:
                q_value = 0
            else:
                # 关键修复：需要取负值，因为child.value_sum是从对手视角的价值
                q_value = -child.value_sum / child.visit_count

            # UCB公式: Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
            exploration = c_puct * child.prior_prob * math.sqrt(self.visit_count) / (1 + child.visit_count)
            scores[action] = q_value + exploration

        return scores

    def select_action(self, c_puct: float = 1.0) -> int:
        """Select action using UCB"""
        if not self.children:
            return None

        scores = self.get_ucb_score(c_puct)
        return max(scores, key=scores.get)

    def expand(self, action_probs: Dict[int, float]):
        """Expand node by adding all legal actions as children"""
        legal_actions = self.game_state.get_legal_actions()

        for action in legal_actions:
            if action not in self.children:
                # Create new game state
                new_game = self.game_state.copy()
                new_game.make_move(action)

                # Create child node
                prior_prob = action_probs.get(action, 0.0)
                child = MCTSNode(new_game, parent=self, action=action, prior_prob=prior_prob)
                self.children[action] = child

        self.is_expanded = True

    def backup(self, value: float):
        """Backup value through the tree"""
        self.visit_count += 1
        self.value_sum += value

        if self.parent is not None:
            self.parent.backup(-value)  # Flip value for opponent

    def get_action_probabilities(self, temperature: float = 1.0) -> np.ndarray:
        """Get action probabilities based on visit counts"""
        action_probs = np.zeros(9)  # 9 actions for 3x3 board

        if not self.children:
            return action_probs

        if temperature == 0:
            # Deterministic: choose most visited action
            best_action = max(self.children, key=lambda a: self.children[a].visit_count)
            action_probs[best_action] = 1.0
        else:
            # Stochastic: proportional to visit counts with temperature
            visits = np.array([self.children.get(i, MCTSNode(self.game_state)).visit_count
                               for i in range(9)])

            if temperature != 1.0:
                visits = visits ** (1.0 / temperature)

            if visits.sum() > 0:
                action_probs = visits / visits.sum()

        return action_probs


class MCTS:
    """Monte Carlo Tree Search implementation"""

    def __init__(self, neural_net, c_puct: float = 1.0, num_simulations: int = 800):
        self.neural_net = neural_net
        self.c_puct = c_puct
        self.num_simulations = num_simulations

    def search(self, game_state: TicTacToeGame, temperature: float = 1.0) -> Tuple[np.ndarray, MCTSNode]:
        """Run MCTS search and return action probabilities"""
        root = MCTSNode(game_state)

        # Run simulations
        for _ in range(self.num_simulations):
            self._simulate(root)

        # Get action probabilities
        action_probs = root.get_action_probabilities(temperature)

        return action_probs, root

    def _simulate(self, node: MCTSNode):
        """Run a single MCTS simulation"""
        path = []
        current = node

        # Selection phase: traverse tree until leaf
        while not current.is_leaf() and not current.is_terminal():
            action = current.select_action(self.c_puct)
            if action is None:
                break

            current = current.children[action]
            path.append(current)

        # Terminal node check
        if current.is_terminal():
            # Get game result from current player's perspective
            value = current.game_state.get_game_result(current.game_state.current_player)
        else:
            # Expansion and evaluation phase
            state_tensor = current.game_state.get_canonical_form(current.game_state.current_player)
            policy, value = self.neural_net.predict(state_tensor)

            # Convert policy to action probabilities for legal actions
            legal_actions = current.game_state.get_legal_actions()
            action_probs = {}

            if legal_actions:
                # Mask illegal actions
                legal_policy = np.zeros_like(policy)
                for action in legal_actions:
                    legal_policy[action] = policy[action]

                # Normalize
                if legal_policy.sum() > 0:
                    legal_policy = legal_policy / legal_policy.sum()

                for action in legal_actions:
                    action_probs[action] = legal_policy[action]

            # Expand node
            current.expand(action_probs)

        # Backup phase
        current.backup(value)

    def get_best_action(self, game_state: TicTacToeGame, temperature: float = 0.0) -> int:
        """Get best action from MCTS search"""
        action_probs, _ = self.search(game_state, temperature)

        legal_actions = game_state.get_legal_actions()
        if not legal_actions:
            return None

        # Choose action based on probabilities
        if temperature == 0.0:
            return np.argmax(action_probs)
        else:
            return np.random.choice(9, p=action_probs)


class MCTSAgent:
    """Agent that uses MCTS for decision making"""

    def __init__(self, neural_net, num_simulations: int = 800, c_puct: float = 1.0):
        self.mcts = MCTS(neural_net, c_puct, num_simulations)
        self.neural_net = neural_net

    def get_action(self, game_state: TicTacToeGame, temperature: float = 1.0) -> Tuple[int, np.ndarray]:
        """Get action and action probabilities"""
        action_probs, _ = self.mcts.search(game_state, temperature)

        legal_actions = game_state.get_legal_actions()
        if not legal_actions:
            return None, action_probs

        # Sample action based on probabilities
        action = np.random.choice(9, p=action_probs)

        # Ensure action is legal (safety check)
        if action not in legal_actions:
            action = np.random.choice(legal_actions)

        return action, action_probs

    def get_best_action(self, game_state: TicTacToeGame) -> int:
        """Get best action (deterministic)"""
        return self.mcts.get_best_action(game_state, temperature=0.0)