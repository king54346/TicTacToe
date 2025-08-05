import torch
import numpy as np
import random
from typing import Tuple
import logging

from game import TicTacToeGame
from net import TicTacToeNet
from mcts import MCTSAgent

logger = logging.getLogger(__name__)


class RandomAgent:
    """Random agent for baseline comparison"""

    def get_best_action(self, game_state: TicTacToeGame) -> int:
        """Get random legal action"""
        legal_actions = game_state.get_legal_actions()
        if not legal_actions:
            return None
        return random.choice(legal_actions)


class HumanAgent:
    """Human agent for interactive play"""

    def get_best_action(self, game_state: TicTacToeGame) -> int:
        """Get action from human input"""
        print("\nCurrent board:")
        print(game_state)

        legal_actions = game_state.get_legal_actions()
        print(f"Legal actions: {legal_actions}")

        while True:
            try:
                action = int(input("Enter your move (0-8): "))
                if action in legal_actions:
                    return action
                else:
                    print(f"Invalid move! Legal actions are: {legal_actions}")
            except ValueError:
                print("Please enter a valid number between 0-8")


def play_game(agent1, agent2, verbose=False) -> Tuple[int, int]:
    """
    Play a game between two agents
    Returns: (winner, num_moves)
    winner: 1 if agent1 wins, -1 if agent2 wins, 0 if draw
    """
    game = TicTacToeGame()
    agents = {1: agent1, -1: agent2}
    move_count = 0

    if verbose:
        print("Starting new game!")
        print(game)

    while not game.game_over and move_count < 50:
        current_agent = agents[game.current_player]

        try:
            action = current_agent.get_best_action(game)
            if action is None:
                break

            success = game.make_move(action)
            if not success:
                logger.warning(f"Invalid move {action} by agent {game.current_player}")
                break

            move_count += 1

            if verbose:
                print(f"\nMove {move_count}: Player {1 if game.current_player == -1 else -1} played action {action}")
                print(game)

        except Exception as e:
            logger.error(f"Error getting action from agent: {e}")
            break

    winner = game.winner if game.game_over else 0
    return winner, move_count


def evaluate_agents(agent1, agent2, num_games=100, verbose=False) -> dict:
    """Evaluate two agents against each other"""
    results = {"agent1_wins": 0, "agent2_wins": 0, "draws": 0, "total_moves": 0}

    for game_num in range(num_games):
        # Alternate who goes first
        if game_num % 2 == 0:
            winner, moves = play_game(agent1, agent2, verbose and game_num < 3)
            if winner == 1:
                results["agent1_wins"] += 1
            elif winner == -1:
                results["agent2_wins"] += 1
            else:
                results["draws"] += 1
        else:
            winner, moves = play_game(agent2, agent1, verbose and game_num < 3)
            if winner == 1:
                results["agent2_wins"] += 1
            elif winner == -1:
                results["agent1_wins"] += 1
            else:
                results["draws"] += 1

        results["total_moves"] += moves

        if (game_num + 1) % 20 == 0:
            logger.info(f"Completed {game_num + 1}/{num_games} evaluation games")

    # Calculate statistics
    results["agent1_winrate"] = results["agent1_wins"] / num_games
    results["agent2_winrate"] = results["agent2_wins"] / num_games
    results["draw_rate"] = results["draws"] / num_games
    results["avg_moves"] = results["total_moves"] / num_games

    return results


def benchmark_model(model_path: str, num_games=100):
    """Benchmark trained model against random agent"""
    print(f"Benchmarking model: {model_path}")

    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        neural_net = TicTacToeNet.load_checkpoint(model_path, device)
        mcts_agent = MCTSAgent(neural_net, num_simulations=400)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Using random initialization")
        neural_net = TicTacToeNet().to(device)
        mcts_agent = MCTSAgent(neural_net, num_simulations=400)

    random_agent = RandomAgent()

    # Evaluate
    results = evaluate_agents(mcts_agent, random_agent, num_games, verbose=False)

    print("\nBenchmark Results:")
    print(f"MCTS Agent vs Random Agent ({num_games} games)")
    print(f"MCTS Agent wins: {results['agent1_wins']} ({results['agent1_winrate']:.2%})")
    print(f"Random Agent wins: {results['agent2_wins']} ({results['agent2_winrate']:.2%})")
    print(f"Draws: {results['draws']} ({results['draw_rate']:.2%})")
    print(f"Average moves per game: {results['avg_moves']:.1f}")

    return results


def play_human_vs_ai(model_path: str):
    """Play interactively against the AI"""
    print("Loading AI model...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        neural_net = TicTacToeNet.load_checkpoint(model_path, device)
        ai_agent = MCTSAgent(neural_net, num_simulations=800)
        print("AI model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Using random AI")
        ai_agent = RandomAgent()

    human_agent = HumanAgent()

    print("\nWelcome to Tic-Tac-Toe!")
    print("You are X (player 1), AI is O (player -1)")
    print("Board positions:")
    print("0 1 2")
    print("3 4 5")
    print("6 7 8")

    while True:
        print("\n" + "=" * 30)
        winner, moves = play_game(human_agent, ai_agent, verbose=True)

        if winner == 1:
            print("\nCongratulations! You won!")
        elif winner == -1:
            print("\nAI won! Better luck next time!")
        else:
            print("\nIt's a draw!")

        play_again = input("\nPlay again? (y/n): ").lower().strip()
        if play_again != 'y':
            break

    print("Thanks for playing!")


def demo_training_progress():
    """Demo function to show model improvement over time"""
    model_files = [
        "model_epoch_0.pth",  # Random initialization
        "model_epoch_10.pth",  # After some training
        "model_epoch_50.pth",  # More training
        "alphazero_model.pth"  # Latest model
    ]

    random_agent = RandomAgent()

    print("Training Progress Demo")
    print("=" * 50)

    for model_file in model_files:
        if not torch.cuda.is_available():
            continue

        try:
            print(f"\nEvaluating {model_file}...")
            results = benchmark_model(model_file, num_games=50)

        except Exception as e:
            print(f"Could not evaluate {model_file}: {e}")


def main():
    """Main demo function"""
    import argparse

    parser = argparse.ArgumentParser(description="AlphaZero TicTacToe Evaluation")
    parser.add_argument("--mode", choices=["benchmark", "human", "demo"],
                        default="human", help="Evaluation mode")
    parser.add_argument("--model", type=str, default="alphazero_model.pth",
                        help="Path to model file")
    parser.add_argument("--games", type=int, default=100,
                        help="Number of games for benchmark")

    args = parser.parse_args()

    if args.mode == "benchmark":
        benchmark_model(args.model, args.games)
    elif args.mode == "human":
        play_human_vs_ai(args.model)
    elif args.mode == "demo":
        demo_training_progress()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()