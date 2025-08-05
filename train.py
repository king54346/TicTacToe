import os
import time
import pickle
import threading
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import deque
import multiprocessing as mp
from typing import List, Tuple, Dict
import logging
from datetime import datetime

from game import TicTacToeGame
from net import TicTacToeNet, AlphaZeroLoss
from mcts import MCTSAgent

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class GameDataset(Dataset):
    """Dataset for storing game data"""

    def __init__(self, data_file: str = None):
        self.states = []
        self.policies = []
        self.values = []

        if data_file and os.path.exists(data_file):
            self.load_data(data_file)

    def add_game_data(self, states: List[np.ndarray], policies: List[np.ndarray], values: List[float]):
        """Add game data to dataset"""
        self.states.extend(states)
        self.policies.extend(policies)
        self.values.extend(values)

    def save_data(self, filepath: str):
        """Save dataset to pickle file"""
        data = {
            'states': self.states,
            'policies': self.policies,
            'values': self.values
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Saved {len(self.states)} samples to {filepath}")

    def load_data(self, filepath: str):
        """Load dataset from pickle file"""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)

            self.states = data['states']
            self.policies = data['policies']
            self.values = data['values']
            logger.info(f"Loaded {len(self.states)} samples from {filepath}")
        except Exception as e:
            logger.error(f"Error loading data from {filepath}: {e}")

    def clear(self):
        """Clear all data"""
        self.states.clear()
        self.policies.clear()
        self.values.clear()

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.states[idx]),
            torch.FloatTensor(self.policies[idx]),
            torch.FloatTensor([self.values[idx]])
        )


class SelfPlayWorker:
    """Worker for generating self-play games"""

    def __init__(self, agent_id: int, model_path: str, data_dir: str,
                 num_simulations: int = 400, temperature_threshold: int = 10):
        self.agent_id = agent_id
        self.model_path = model_path
        self.data_dir = data_dir
        self.num_simulations = num_simulations
        self.temperature_threshold = temperature_threshold

        # Load neural network
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.neural_net = TicTacToeNet()

        if os.path.exists(model_path):
            self.neural_net = TicTacToeNet.load_checkpoint(model_path, device)
        else:
            logger.warning(f"Model file {model_path} not found, using random initialization")

        self.neural_net.eval()

        # Create MCTS agent
        self.agent = MCTSAgent(self.neural_net, num_simulations)

        # Data storage
        self.game_data = []

    def play_game(self) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
        """Play a single self-play game"""
        game = TicTacToeGame()
        game_states = []
        game_policies = []
        game_players = []

        move_count = 0

        while not game.game_over and move_count < 50:  # Safety limit
            # Get current state
            current_player = game.current_player
            state = game.get_canonical_form(current_player)

            # Get action probabilities from MCTS
            temperature = 1.0 if move_count < self.temperature_threshold else 0.1
            action, action_probs = self.agent.get_action(game, temperature)

            # Store game data
            game_states.append(state)
            game_policies.append(action_probs)
            game_players.append(current_player)

            # Make move
            if action is not None:
                game.make_move(action)

            move_count += 1

        # Calculate game outcome for each position
        game_result = game.get_game_result(1)  # Result from player 1's perspective
        game_values = []

        for player in game_players:
            if player == 1:
                game_values.append(game_result)
            else:
                game_values.append(-game_result)

        return game_states, game_policies, game_values

    def generate_games(self, num_games: int):
        """Generate multiple self-play games"""
        logger.info(f"Agent {self.agent_id} starting {num_games} self-play games")

        all_states = []
        all_policies = []
        all_values = []

        for game_num in range(num_games):
            try:
                states, policies, values = self.play_game()
                all_states.extend(states)
                all_policies.extend(policies)
                all_values.extend(values)

                if (game_num + 1) % 10 == 0:
                    logger.info(f"Agent {self.agent_id} completed {game_num + 1}/{num_games} games")

            except Exception as e:
                logger.error(f"Error in game {game_num} for agent {self.agent_id}: {e}")
                continue

        # Save data
        if all_states:
            data_file = os.path.join(self.data_dir, f"selfplay_data_agent_{self.agent_id}_{int(time.time())}.pkl")
            dataset = GameDataset()
            dataset.add_game_data(all_states, all_policies, all_values)
            dataset.save_data(data_file)

            logger.info(f"Agent {self.agent_id} generated {len(all_states)} training samples")

    def update_model(self):
        """Update model from latest checkpoint"""
        try:
            if os.path.exists(self.model_path):
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self.neural_net = TicTacToeNet.load_checkpoint(self.model_path, device)
                self.neural_net.eval()
                self.agent.neural_net = self.neural_net
                logger.info(f"Agent {self.agent_id} updated model from {self.model_path}")
        except Exception as e:
            logger.error(f"Error updating model for agent {self.agent_id}: {e}")


def self_play_worker_process(agent_id: int, model_path: str, data_dir: str,
                             games_per_iteration: int, stop_event: mp.Event):
    """Worker process for self-play generation"""
    worker = SelfPlayWorker(agent_id, model_path, data_dir)

    iteration = 0
    while not stop_event.is_set():
        try:
            # Update model periodically
            if iteration % 5 == 0:  # Update every 5 iterations
                worker.update_model()

            # Generate games
            worker.generate_games(games_per_iteration)
            iteration += 1

            # Small delay to prevent overwhelming the system
            time.sleep(1)

        except Exception as e:
            logger.error(f"Error in self-play worker {agent_id}: {e}")
            time.sleep(5)


class AlphaZeroTrainer:
    """Main trainer class for AlphaZero"""

    def __init__(self, model_path: str = "model.pth", data_dir: str = "data",
                 num_agents: int = 4, games_per_iteration: int = 25):
        self.model_path = model_path
        self.data_dir = data_dir
        self.num_agents = num_agents
        self.games_per_iteration = games_per_iteration

        # Create directories
        os.makedirs(data_dir, exist_ok=True)

        # 初始化神经网络
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device

        if os.path.exists(model_path):
            self.neural_net = TicTacToeNet.load_checkpoint(model_path, device)
            logger.info(f"Loaded existing model from {model_path}")
        else:
            self.neural_net = TicTacToeNet().to(device)
            self.neural_net.save_checkpoint(model_path)
            logger.info(f"Created new model and saved to {model_path}")

        # 训练组件
        self.optimizer = optim.Adam(self.neural_net.parameters(), lr=0.001, weight_decay=1e-4)
        self.loss_fn = AlphaZeroLoss()
        # 通过训练轮次动态调整学习率
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
        # 数据集加载
        self.dataset = GameDataset()
        self.max_data_size = 100000  # Keep latest N samples

        # 处理自我对弈的事件
        self.stop_event = mp.Event()
        self.processes = []

    #  开始自我对弈进程
    def start_self_play_processes(self):
        """Start self-play worker processes"""
        logger.info(f"Starting {self.num_agents} self-play processes")

        for agent_id in range(self.num_agents):
            process = mp.Process(
                target=self_play_worker_process,
                args=(agent_id, self.model_path, self.data_dir, self.games_per_iteration, self.stop_event)
            )
            process.start()
            self.processes.append(process)
            logger.info(f"Started self-play process {agent_id}")

    # 停止自我对弈进程
    def stop_self_play_processes(self):
        """Stop all self-play processes"""
        logger.info("Stopping self-play processes")
        self.stop_event.set()

        for process in self.processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()

        self.processes.clear()
    #  加载新数据
    def load_new_data(self):
        """Load new data from pkl files"""
        data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.pkl')]

        new_data_count = 0
        for data_file in data_files:
            file_path = os.path.join(self.data_dir, data_file)

            try:
                # Load data
                temp_dataset = GameDataset(file_path)

                if len(temp_dataset) > 0:
                    self.dataset.add_game_data(
                        temp_dataset.states,
                        temp_dataset.policies,
                        temp_dataset.values
                    )
                    new_data_count += len(temp_dataset)

                # Remove processed file
                os.remove(file_path)

            except Exception as e:
                logger.error(f"Error loading data from {file_path}: {e}")

        # Limit dataset size
        if len(self.dataset) > self.max_data_size:
            excess = len(self.dataset) - self.max_data_size
            self.dataset.states = self.dataset.states[excess:]
            self.dataset.policies = self.dataset.policies[excess:]
            self.dataset.values = self.dataset.values[excess:]

        if new_data_count > 0:
            logger.info(f"Loaded {new_data_count} new samples, total dataset size: {len(self.dataset)}")

        return new_data_count
    # 训练模型
    def train_model(self, batch_size: int = 64, epochs: int = 5):
        """Train the neural network"""
        if len(self.dataset) < batch_size:
            logger.warning(f"Not enough data for training (have {len(self.dataset)}, need {batch_size})")
            return

        logger.info(f"Training model with {len(self.dataset)} samples")

        dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

        self.neural_net.train()
        total_loss = 0
        total_value_loss = 0
        total_policy_loss = 0

        for epoch in range(epochs):
            epoch_loss = 0
            epoch_value_loss = 0
            epoch_policy_loss = 0

            for batch_idx, (states, policies, values) in enumerate(dataloader):
                states = states.to(self.device)
                policies = policies.to(self.device)
                values = values.to(self.device)

                self.optimizer.zero_grad()

                # 前向传播
                log_policy_pred, value_pred = self.neural_net(states)

                # 计算损失
                loss, value_loss, policy_loss = self.loss_fn(
                    log_policy_pred, value_pred, policies, values.squeeze()
                )

                # 反向传播和优化
                loss.backward()
                self.optimizer.step()

                # 记录损失
                epoch_loss += loss.item()
                epoch_value_loss += value_loss.item()
                epoch_policy_loss += policy_loss.item()

            total_loss += epoch_loss
            total_value_loss += epoch_value_loss
            total_policy_loss += epoch_policy_loss

            if (epoch + 1) % 2 == 0:
                logger.info(f"Epoch {epoch + 1}/{epochs}: "
                            f"Loss={epoch_loss / len(dataloader):.4f}, "
                            f"Value Loss={epoch_value_loss / len(dataloader):.4f}, "
                            f"Policy Loss={epoch_policy_loss / len(dataloader):.4f}")

        # 计算平均损失
        avg_loss = total_loss / (epochs * len(dataloader))
            # 更新学习率调度器
        self.scheduler.step(avg_loss)

        # Save model
        self.neural_net.save_checkpoint(self.model_path)
        # 评估模型
        self.neural_net.eval()

        logger.info(f"训练完成。平均损失: {avg_loss:.4f}")
        logger.info(f"当前学习率: {self.optimizer.param_groups[0]['lr']}")

    def run_training_loop(self, update_interval: int = 60):
        """Main training loop"""
        logger.info("Starting AlphaZero training loop")

        # 开启自我对弈进程
        self.start_self_play_processes()

        try:
            last_update_time = time.time()

            while True:
                current_time = time.time()

                #  校验是否需要更新模型
                if current_time - last_update_time >= update_interval:
                    # 加载新数据
                    new_data_count = self.load_new_data()

                    # 如果有新数据则训练模型
                    if new_data_count > 0:
                        self.train_model()

                    last_update_time = current_time
                    logger.info(f"Model update completed. Next update in {update_interval} seconds.")

                # Sleep for a short time
                time.sleep(5)

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        finally:
            self.stop_self_play_processes()
            logger.info("Training stopped")


def main():
    """Main function to start training"""
    trainer = AlphaZeroTrainer(
        model_path="alphazero_model.pth",
        data_dir="training_data",
        num_agents=4,
        games_per_iteration=25
    )

    # Run training loop (updates every 60 seconds)
    trainer.run_training_loop(update_interval=60*3)


if __name__ == "__main__":
    # Set multiprocessing start method
    mp.set_start_method('spawn', force=True)
    main()