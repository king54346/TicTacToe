import numpy as np
from typing import List, Tuple, Optional
import copy


class TicTacToeGame:
    """3x3 Tic-Tac-Toe game implementation with symmetry transformations"""

    def __init__(self):
        self.board_size = 3
        self.reset()

    def reset(self):
        """Reset the game to initial state"""
        self.board = np.zeros((self.board_size, self.board_size), dtype=int)
        self.current_player = 1  # 1 for first player, -1 for second player
        self.last_move = None
        self.game_over = False
        self.winner = None

    def get_legal_actions(self) -> List[int]:
        """Get list of legal actions (0-8 for 3x3 board)"""
        if self.game_over:
            return []

        legal_actions = []
        for i in range(self.board_size):
            for j in range(self.board_size):
                if self.board[i, j] == 0:
                    legal_actions.append(i * self.board_size + j)
        return legal_actions

    def make_move(self, action: int) -> bool:
        """Make a move. Returns True if move is valid."""
        if self.game_over:
            return False

        row, col = action // self.board_size, action % self.board_size

        if self.board[row, col] != 0:
            return False

        self.board[row, col] = self.current_player
        self.last_move = (row, col)

        # Check for win or draw
        self._check_game_over()

        # Switch player
        self.current_player = -self.current_player

        return True

    def _check_game_over(self):
        """Check if game is over and set winner"""
        # Check rows
        for i in range(self.board_size):
            if abs(sum(self.board[i, :])) == self.board_size:
                self.game_over = True
                self.winner = self.current_player
                return

        # Check columns
        for j in range(self.board_size):
            if abs(sum(self.board[:, j])) == self.board_size:
                self.game_over = True
                self.winner = self.current_player
                return

        # Check diagonals
        if abs(sum([self.board[i, i] for i in range(self.board_size)])) == self.board_size:
            self.game_over = True
            self.winner = self.current_player
            return

        if abs(sum([self.board[i, self.board_size - 1 - i] for i in range(self.board_size)])) == self.board_size:
            self.game_over = True
            self.winner = self.current_player
            return

        # Check for draw
        if len(self.get_legal_actions()) == 0:
            self.game_over = True
            self.winner = 0  # Draw

    def get_state_tensor(self) -> np.ndarray:
        """
        Get state representation as 3x3x3 tensor:
        Channel 0: Current player pieces (1), opponent pieces (-1), empty (0)
        Channel 1: Current player indicator (all 1s if current player is 1, all 0s if -1)
        Channel 2: Latest move indicator (start=-1, end=1, others=0)
        """
        state = np.zeros((3, self.board_size, self.board_size), dtype=np.float32)

        # Channel 0: Board state from current player's perspective
        state[0] = self.board * self.current_player

        # Channel 1: Current player indicator
        state[1] = np.ones((self.board_size, self.board_size)) * (1 if self.current_player == 1 else 0)

        # Channel 2: Latest move indicator
        if self.last_move is not None:
            state[2, self.last_move[0], self.last_move[1]] = 1

        return state

    def get_canonical_form(self, player: int) -> np.ndarray:
        """Get canonical form of the state from the perspective of player"""
        state = self.get_state_tensor()
        if player == -1:
            state[0] = -state[0]  # Flip board perspective
            state[1] = 1 - state[1]  # Flip player indicator
        return state

    def get_game_result(self, player: int) -> float:
        """Get game result from the perspective of player"""
        if not self.game_over:
            return 0.0
        # 如果是平局
        if self.winner == 0:  # Draw
            return 0.0
        elif self.winner == player:
            return 1.0
        else:
            return -1.0

    # ============ 对称变换功能 ============

    @staticmethod
    def get_symmetries(state: np.ndarray, action_probs: np.ndarray = None) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        获取状态的所有对称变换
        Args:
            state: 3x3x3的状态张量
            action_probs: 9维的动作概率向量 (可选)
        Returns:
            对称变换后的(state, action_probs)对列表
        """
        symmetries = []

        # 如果没有提供action_probs，创建空的占位符
        if action_probs is None:
            action_probs = np.zeros(9)

        # 将action_probs重塑为3x3以便变换
        action_probs_2d = action_probs.reshape(3, 3)

        # 8种对称变换
        for i in range(8):
            if i == 0:
                # 原始状态
                sym_state = state.copy()
                sym_action_probs_2d = action_probs_2d.copy()
            elif i == 1:
                # 旋转90度
                sym_state = np.rot90(state, k=1, axes=(1, 2))
                sym_action_probs_2d = np.rot90(action_probs_2d, k=1)
            elif i == 2:
                # 旋转180度
                sym_state = np.rot90(state, k=2, axes=(1, 2))
                sym_action_probs_2d = np.rot90(action_probs_2d, k=2)
            elif i == 3:
                # 旋转270度
                sym_state = np.rot90(state, k=3, axes=(1, 2))
                sym_action_probs_2d = np.rot90(action_probs_2d, k=3)
            elif i == 4:
                # 水平翻转
                sym_state = np.flip(state, axis=1)
                sym_action_probs_2d = np.flip(action_probs_2d, axis=0)
            elif i == 5:
                # 垂直翻转
                sym_state = np.flip(state, axis=2)
                sym_action_probs_2d = np.flip(action_probs_2d, axis=1)
            elif i == 6:
                # 主对角线翻转 (转置)
                sym_state = np.transpose(state, (0, 2, 1))
                sym_action_probs_2d = action_probs_2d.T
            elif i == 7:
                # 副对角线翻转
                sym_state = np.flip(np.transpose(state, (0, 2, 1)), axis=(1, 2))
                sym_action_probs_2d = np.flip(action_probs_2d.T, axis=(0, 1))

            # 将action_probs_2d重新展平为9维向量
            sym_action_probs = sym_action_probs_2d.flatten()
            symmetries.append((sym_state, sym_action_probs))

        return symmetries

    def get_all_symmetries(self) -> List['TicTacToeGame']:
        """获取当前游戏状态的所有对称变换"""
        symmetries = []
        current_state = self.get_state_tensor()

        # 获取对称状态
        sym_states_and_probs = self.get_symmetries(current_state)

        for sym_state, _ in sym_states_and_probs:
            # 创建新的游戏实例
            sym_game = TicTacToeGame()

            # 从对称状态重建游戏状态
            sym_game.board = sym_state[0] * self.current_player
            sym_game.current_player = self.current_player
            sym_game.game_over = self.game_over
            sym_game.winner = self.winner

            # 找到最后一步移动的位置
            if self.last_move is not None:
                last_move_mask = sym_state[2]
                last_move_positions = np.where(last_move_mask == 1)
                if len(last_move_positions[0]) > 0:
                    sym_game.last_move = (last_move_positions[0][0], last_move_positions[1][0])

            symmetries.append(sym_game)

        return symmetries

    def get_canonical_board(self) -> np.ndarray:
        """获取棋盘的标准形式（最小字典序表示）"""
        symmetries = self.get_all_symmetries()

        # 找到字典序最小的棋盘表示
        canonical_board = min([game.board for game in symmetries],
                              key=lambda x: tuple(x.flatten()))

        return canonical_board

    @staticmethod
    def transform_action(action: int, transformation: int) -> int:
        """
        变换动作索引
        Args:
            action: 原始动作 (0-8)
            transformation: 变换类型 (0-7)
        Returns:
            变换后的动作索引
        """
        # 将action转换为2D坐标
        row, col = action // 3, action % 3

        # 应用变换
        if transformation == 0:
            # 原始
            new_row, new_col = row, col
        elif transformation == 1:
            # 旋转90度
            new_row, new_col = col, 2 - row
        elif transformation == 2:
            # 旋转180度
            new_row, new_col = 2 - row, 2 - col
        elif transformation == 3:
            # 旋转270度
            new_row, new_col = 2 - col, row
        elif transformation == 4:
            # 水平翻转
            new_row, new_col = 2 - row, col
        elif transformation == 5:
            # 垂直翻转
            new_row, new_col = row, 2 - col
        elif transformation == 6:
            # 主对角线翻转
            new_row, new_col = col, row
        elif transformation == 7:
            # 副对角线翻转
            new_row, new_col = 2 - col, 2 - row

        # 转换回1D索引
        return new_row * 3 + new_col

    def copy(self):
        """Create a deep copy of the game state"""
        new_game = TicTacToeGame()
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.last_move = self.last_move
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        return new_game

    def __str__(self):
        """String representation of the board"""
        symbols = {0: '.', 1: 'X', -1: 'O'}
        result = ""
        for i in range(self.board_size):
            for j in range(self.board_size):
                result += symbols[self.board[i, j]] + " "
            result += "\n"
        result += f"Current player: {'X' if self.current_player == 1 else 'O'}"
        return result


# ============ 使用示例 ============

def demonstrate_symmetries():
    """演示对称变换功能"""
    game = TicTacToeGame()

    # 进行几步棋
    game.make_move(0)  # X在左上角
    game.make_move(4)  # O在中心
    game.make_move(2)  # X在右上角

    print("原始棋盘:")
    print(game)
    print("\n" + "=" * 40 + "\n")

    # 获取所有对称状态
    symmetries = game.get_all_symmetries()

    print("所有8种对称变换:")
    transformation_names = [
        "原始", "旋转90°", "旋转180°", "旋转270°",
        "水平翻转", "垂直翻转", "主对角线翻转", "副对角线翻转"
    ]

    for i, sym_game in enumerate(symmetries):
        print(f"{transformation_names[i]}:")
        print(sym_game)
        print()

    # 演示动作变换
    print("动作变换示例:")
    action = 1  # 顶部中央位置
    print(f"原始动作: {action} (位置: 顶部中央)")

    for i in range(8):
        transformed_action = TicTacToeGame.transform_action(action, i)
        print(f"{transformation_names[i]}: 动作 {action} -> {transformed_action}")

    # 演示状态和动作概率的对称变换
    print("\n" + "=" * 40)
    print("状态和动作概率的对称变换:")

    state = game.get_state_tensor()
    action_probs = np.array([0.1, 0.2, 0.1, 0.0, 0.0, 0.3, 0.1, 0.1, 0.1])

    symmetries = TicTacToeGame.get_symmetries(state, action_probs)

    print("原始动作概率分布:")
    print(action_probs.reshape(3, 3))

    for i, (sym_state, sym_probs) in enumerate(symmetries[:3]):  # 只显示前3个
        print(f"\n{transformation_names[i]}后的动作概率分布:")
        print(sym_probs.reshape(3, 3))


if __name__ == "__main__":
    demonstrate_symmetries()