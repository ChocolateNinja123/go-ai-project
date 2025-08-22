
"""
Neural Network Architecture для игры Го
Современная архитектура, объединяющая лучшие практики:
- Базовая ResNet с улучшениями KataGo
- Squeeze-and-Excitation блоки для attention
- Global pooling для capture глобального контекста
- Auxiliary targets для лучшего обучения
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional
import math

class SqueezeExciteBlock(nn.Module):
    """
    Squeeze-and-Excitation блок для channel attention
    Позволяет сети адаптивно перевешивать важные каналы
    """
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size, channels, _, _ = x.size()
        # Squeeze: Global Average Pooling
        squeezed = self.squeeze(x).view(batch_size, channels)
        # Excite: FC -> ReLU -> FC -> Sigmoid
        excited = self.excite(squeezed).view(batch_size, channels, 1, 1)
        # Scale исходные feature maps
        return x * excited.expand_as(x)

class GlobalPoolingBias(nn.Module):
    """
    Global pooling bias структура из KataGo
    Позволяет convolutional layers учитывать глобальный контекст доски
    """
    def __init__(self, input_channels: int, pooling_channels: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(pooling_channels)
        self.relu = nn.ReLU(inplace=True)
        # 3 типа pooling: mean, mean*board_size, max
        self.fc = nn.Linear(3 * pooling_channels, input_channels)

    def forward(self, x_input, x_pool):
        batch_size, channels, height, width = x_pool.size()

        # Применяем BatchNorm и ReLU
        x_pool = self.relu(self.bn(x_pool))

        # Global pooling: mean, mean*board_size, max
        mean_pool = F.adaptive_avg_pool2d(x_pool, 1).view(batch_size, -1)
        scaled_mean = mean_pool * height  # масштабируем на размер доски
        max_pool = F.adaptive_max_pool2d(x_pool, 1).view(batch_size, -1)

        # Объединяем все типы pooling
        global_features = torch.cat([mean_pool, scaled_mean, max_pool], dim=1)

        # Проецируем обратно в размерность input channels
        bias = self.fc(global_features).view(batch_size, -1, 1, 1)

        # Добавляем bias к исходному тензору
        return x_input + bias

class ResidualBlock(nn.Module):
    """
    Улучшенный ResNet блок с SE-блоками и опциональным global pooling
    """
    def __init__(self, channels: int, use_se: bool = True, use_global_pool: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        # Squeeze-and-Excitation блок
        self.se = SqueezeExciteBlock(channels) if use_se else nn.Identity()

        # Global pooling bias
        self.global_pool = GlobalPoolingBias(channels, channels) if use_global_pool else None

    def forward(self, x):
        identity = x

        out = F.relu(self.bn1(self.conv1(x)))

        # Применяем global pooling bias если есть
        if self.global_pool is not None:
            out = self.global_pool(out, x)

        out = self.bn2(self.conv2(out))
        out = self.se(out)  # SE блок

        out += identity  # residual connection
        return F.relu(out)

class PolicyHead(nn.Module):
    """
    Policy head с global pooling для лучшего понимания позиции
    """
    def __init__(self, input_channels: int, board_size: int):
        super().__init__()
        self.board_size = board_size

        # Основная сверточная часть
        self.conv = nn.Conv2d(input_channels, 32, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(32)

        # Global pooling для pass move
        self.global_pool = GlobalPoolingBias(32, input_channels)

        # Финальные слои
        self.final_conv = nn.Conv2d(32, 1, 1)
        self.pass_fc = nn.Linear(3 * input_channels, 1)  # для pass move

    def forward(self, x):
        batch_size = x.size(0)

        # Основная обработка
        policy = F.relu(self.bn(self.conv(x)))

        # Добавляем global context
        policy = self.global_pool(policy, x)

        # Policy для обычных ходов
        move_policy = self.final_conv(policy).view(batch_size, -1)

        # Policy для pass move (используем global features)
        global_features = torch.cat([
            F.adaptive_avg_pool2d(x, 1).view(batch_size, -1),
            F.adaptive_avg_pool2d(x, 1).view(batch_size, -1) * self.board_size,
            F.adaptive_max_pool2d(x, 1).view(batch_size, -1)
        ], dim=1)
        pass_policy = self.pass_fc(global_features)

        # Объединяем обычные ходы и pass
        full_policy = torch.cat([move_policy, pass_policy], dim=1)
        return F.log_softmax(full_policy, dim=1)

class ValueHead(nn.Module):
    """
    Value head для предсказания исхода игры
    """
    def __init__(self, input_channels: int, board_size: int):
        super().__init__()
        self.board_size = board_size

        self.conv = nn.Conv2d(input_channels, 32, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(32)

        # Global features для value estimation
        self.fc1 = nn.Linear(3 * 32 + 3 * input_channels, 256)
        self.fc2 = nn.Linear(256, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        batch_size = x.size(0)

        # Локальные features
        value_conv = F.relu(self.bn(self.conv(x)))

        # Global features из основного тензора
        x_global = torch.cat([
            F.adaptive_avg_pool2d(x, 1).view(batch_size, -1),
            F.adaptive_avg_pool2d(x, 1).view(batch_size, -1) * self.board_size,
            F.adaptive_max_pool2d(x, 1).view(batch_size, -1)
        ], dim=1)

        # Global features из conv тензора
        conv_global = torch.cat([
            F.adaptive_avg_pool2d(value_conv, 1).view(batch_size, -1),
            F.adaptive_avg_pool2d(value_conv, 1).view(batch_size, -1) * self.board_size,
            F.adaptive_max_pool2d(value_conv, 1).view(batch_size, -1)
        ], dim=1)

        # Объединяем все global features
        all_features = torch.cat([x_global, conv_global], dim=1)

        value = F.relu(self.fc1(all_features))
        value = self.dropout(value)
        value = torch.tanh(self.fc2(value))

        return value

class OwnershipHead(nn.Module):
    """
    Auxiliary head для предсказания ownership каждой точки доски
    Улучшает credit assignment как в KataGo
    """
    def __init__(self, input_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        ownership = F.relu(self.bn1(self.conv1(x)))
        ownership = torch.tanh(self.conv2(ownership))  # [-1, 1] для каждой точки
        return ownership

class GoNeuralNetwork(nn.Module):
    """
    Основная нейронная сеть для игры Го
    Объединяет современные техники из исследований:
    - ResNet backbone с SE-блоками
    - Global pooling из KataGo
    - Auxiliary ownership head
    - Эффективная архитектура с compound scaling принципами
    """

    def __init__(self, board_size: int = 19, input_planes: int = 17, 
                 channels: int = 256, blocks: int = 20, use_auxiliary: bool = True):
        super().__init__()
        self.board_size = board_size
        self.use_auxiliary = use_auxiliary

        # Входная конволюция
        self.input_conv = nn.Conv2d(input_planes, channels, 3, padding=1, bias=False)
        self.input_bn = nn.BatchNorm2d(channels)

        # Residual blocks - первые без global pooling, последние с ним
        self.blocks = nn.ModuleList()
        for i in range(blocks):
            use_global_pool = i >= blocks // 2  # используем global pooling во второй половине сети
            self.blocks.append(ResidualBlock(channels, use_se=True, use_global_pool=use_global_pool))

        # Output heads
        self.policy_head = PolicyHead(channels, board_size)
        self.value_head = ValueHead(channels, board_size)

        if use_auxiliary:
            self.ownership_head = OwnershipHead(channels)

        # Инициализация весов
        self._initialize_weights()

    def _initialize_weights(self):
        """Правильная инициализация весов"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x) -> Dict[str, torch.Tensor]:
        """
        Forward pass сети

        Args:
            x: входной тензор [batch_size, input_planes, board_size, board_size]

        Returns:
            Dictionary с policy, value и опционально ownership предсказаниями
        """
        # Входной слой
        x = F.relu(self.input_bn(self.input_conv(x)))

        # Residual blocks
        for block in self.blocks:
            x = block(x)

        # Output heads
        policy = self.policy_head(x)
        value = self.value_head(x)

        outputs = {
            'policy': policy,
            'value': value
        }

        if self.use_auxiliary:
            ownership = self.ownership_head(x)
            outputs['ownership'] = ownership

        return outputs

    def get_device(self) -> torch.device:
        """Возвращает устройство модели"""
        return next(self.parameters()).device

    def predict(self, board_input: np.ndarray) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
        """
        Делает предсказание для одной позиции

        Args:
            board_input: numpy array с представлением доски

        Returns:
            (policy_probs, value_estimate, ownership_map)
        """
        self.eval()
        device = self.get_device()

        # Конвертируем в тензор
        if len(board_input.shape) == 3:
            board_input = board_input[np.newaxis, ...]  # добавляем batch dimension

        input_tensor = torch.from_numpy(board_input).float().to(device)

        with torch.no_grad():
            outputs = self.forward(input_tensor)

            # Policy (log probabilities -> probabilities)
            policy_log_probs = outputs['policy']
            policy_probs = F.softmax(policy_log_probs, dim=1).cpu().numpy()[0]

            # Value
            value = outputs['value'].cpu().numpy()[0, 0]

            # Ownership (если есть)
            ownership = None
            if 'ownership' in outputs:
                ownership = outputs['ownership'].cpu().numpy()[0, 0]

        return policy_probs, value, ownership

def create_efficient_go_net(board_size: int = 19, model_size: str = 'medium') -> GoNeuralNetwork:
    """
    Создает нейронную сеть с оптимальными параметрами для разных размеров

    Args:
        board_size: размер доски
        model_size: 'small', 'medium', 'large'

    Returns:
        Настроенная нейронная сеть
    """
    # Параметры основанные на compound scaling принципах EfficientNet
    size_configs = {
        'small': {'channels': 128, 'blocks': 10, 'input_planes': 11},
        'medium': {'channels': 256, 'blocks': 20, 'input_planes': 17}, 
        'large': {'channels': 384, 'blocks': 30, 'input_planes': 23}
    }

    config = size_configs[model_size]

    return GoNeuralNetwork(
        board_size=board_size,
        channels=config['channels'],
        blocks=config['blocks'],
        input_planes=config['input_planes'],
        use_auxiliary=True
    )

# Функция для подсчета параметров
def count_parameters(model):
    """Подсчитывает количество параметров модели"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Тестирование модели
    model = create_efficient_go_net(19, 'medium')
    print(f"Модель создана. Параметров: {count_parameters(model):,}")

    # Тест forward pass
    batch_size = 4
    test_input = torch.randn(batch_size, 17, 19, 19)

    with torch.no_grad():
        outputs = model(test_input)
        print(f"Policy shape: {outputs['policy'].shape}")
        print(f"Value shape: {outputs['value'].shape}")
        if 'ownership' in outputs:
            print(f"Ownership shape: {outputs['ownership'].shape}")
