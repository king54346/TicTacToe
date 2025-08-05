import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ResBlock(nn.Module):
    """Residual block with proper shortcut connections"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += residual
        out = F.relu(out)

        return out


class TicTacToeNet(nn.Module):
    """Neural network for Tic-Tac-Toe with policy and value heads"""

    def __init__(self, input_channels: int = 3, num_blocks: int = 4, base_channels: int = 64, board_size: int = 3):
        super(TicTacToeNet, self).__init__()

        self.board_size = board_size
        self.num_actions = board_size * board_size  # 9 for 3x3 board

        # Input layer
        self.input_layer = nn.Conv2d(input_channels, base_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn_input = nn.BatchNorm2d(base_channels)

        # Residual blocks
        self.res_blocks = nn.ModuleList([
            ResBlock(base_channels, base_channels) for _ in range(num_blocks)
        ])

        # Policy head
        self.policy_conv = nn.Conv2d(base_channels, 16, kernel_size=1, stride=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(16)
        self.policy_fc = nn.Linear(16 * board_size * board_size, self.num_actions)

        # Value head
        self.value_conv = nn.Conv2d(base_channels, 8, kernel_size=1, stride=1, bias=False)
        self.value_bn = nn.BatchNorm2d(8)
        self.value_fc1 = nn.Linear(8 * board_size * board_size, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # 公共头
        x = F.relu(self.bn_input(self.input_layer(x)))

        # Residual blocks
        for block in self.res_blocks:
            x = block(x)

        # 策略头
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)  # Flatten
        policy = self.policy_fc(policy)
        policy = F.log_softmax(policy, dim=1)  # Use log_softmax for numerical stability

        # 价值头
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)  # Flatten
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value

    def predict(self, state):
        """Predict policy and value for a single state"""
        with torch.no_grad():
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).unsqueeze(0)

            log_policy, value = self.forward(state)
            policy = torch.exp(log_policy).squeeze(0).cpu().numpy()
            value = value.squeeze(0).cpu().numpy()[0]

            return policy, value
    # todo 输入一个批次的状态,输出一个批次的策略和价值
    # todo 输入棋盘,输出每个合法位置的动作概率和价值,

    def save_checkpoint(self, filepath):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'model_config': {
                'input_channels': 3,
                'num_blocks': 4,
                'base_channels': 64,
                'board_size': self.board_size
            }
        }, filepath)

    @classmethod
    def load_checkpoint(cls, filepath, device='cpu'):
        """Load model from checkpoint"""
        checkpoint = torch.load(filepath, map_location=device)
        config = checkpoint['model_config']

        model = cls(**config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

        return model


class AlphaZeroLoss(nn.Module):
    """Combined loss function for AlphaZero training"""

    def __init__(self, value_loss_weight=1.0, policy_loss_weight=1.0):
        super(AlphaZeroLoss, self).__init__()
        self.value_loss_weight = value_loss_weight
        self.policy_loss_weight = policy_loss_weight

    def forward(self, log_policy_pred, value_pred, policy_target, value_target):
        # 均方差回归任务连续数值 (任意实数)
        # 交叉熵分类任务概率分布 (0-1之间，和为1)
        # 负对数似然损失
        # Value loss (MSE)
        # 价值损失 均方误差
        value_loss = F.mse_loss(value_pred.squeeze(), value_target)

        # Policy loss (cross-entropy with target policy)
        # 策略损失  负对数似然损失
        policy_loss = -torch.sum(policy_target * log_policy_pred) / log_policy_pred.size(0)

        # Combined loss
        total_loss = (self.value_loss_weight * value_loss +
                      self.policy_loss_weight * policy_loss)

        #  返回总损失、价值损失和策略损失
        return total_loss, value_loss, policy_loss