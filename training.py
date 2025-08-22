
"""
Training система для игры Го
Реализует современные техники self-play обучения:
- Playout cap randomization из KataGo
- Data augmentation для Го
- Auxiliary targets (ownership)
- Adaptive learning rate и оптимизация
- EfficientZero-inspired improvements
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import random
import time
import os
from pathlib import Path
from collections import deque, defaultdict
import multiprocessing as mp
from dataclasses import dataclass
import pickle
import json
import copy
import multiprocessing as mp

from game_logic import GoGame
from ai.neural_net import GoNeuralNetwork, create_efficient_go_net # <- с 'ai.'
from ai.ai_agent import GoAIAgent                                # <- с 'ai.'
from ai.mcts import run_mcts_search, MCTSConfig                  # <- с 'ai.'

@dataclass
class TrainingConfig:
    """Конфигурация для обучения"""
    # Основные параметры
    board_size: int = 19
    model_size: str = 'medium'

    # Self-play параметры
    games_per_iteration: int = 100
    mcts_simulations: int = 800
    mcts_simulations_fast: int = 200  # для playout cap randomization
    fast_play_ratio: float = 0.75  # доля быстрых ходов

    # Обучающие параметры
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    training_steps_per_iteration: int = 1000

    # Data management
    buffer_size: int = 100000
    min_buffer_size: int = 10000

    # Auxiliary targets
    use_ownership_target: bool = True
    ownership_weight: float = 1.0

    # Аугментация
    augment_data: bool = True

    # Evaluation
    eval_games: int = 20
    eval_interval: int = 5  # каждые N итераций

    # Сохранение
    save_interval: int = 10
    checkpoint_dir: str = './models'

    # Устройство
    device: str = 'auto'
    num_workers: int = 4

class TrainingExample:
    """Пример для обучения"""
    def __init__(self, board_input: np.ndarray, policy_target: np.ndarray, 
                 value_target: float, ownership_target: Optional[np.ndarray] = None):
        self.board_input = board_input
        self.policy_target = policy_target
        self.value_target = value_target
        self.ownership_target = ownership_target

class ReplayBuffer:
    """
    Буфер для хранения обучающих примеров
    С эффективным сэмплингом и data augmentation
    """

    def __init__(self, max_size: int, board_size: int):
        self.max_size = max_size
        self.board_size = board_size
        self.buffer = deque(maxlen=max_size)
        self.game_boundaries = []  # индексы начала игр для правильной аугментации

    def add_game(self, examples: List[TrainingExample]):
        """Добавляет примеры из одной игры"""
        start_idx = len(self.buffer)

        for example in examples:
            self.buffer.append(example)

        end_idx = len(self.buffer)
        self.game_boundaries.append((start_idx, end_idx))

        # Удаляем старые границы если буфер переполнился
        while self.game_boundaries and self.game_boundaries[0][0] >= self.max_size:
            self.game_boundaries.pop(0)

    def sample(self, batch_size: int, augment: bool = True) -> List[TrainingExample]:
        """Сэмплирует batch примеров с опциональной аугментацией"""
        if len(self.buffer) < batch_size:
            return list(self.buffer)

        examples = random.sample(list(self.buffer), batch_size)

        if augment:
            examples = [self._augment_example(ex) for ex in examples]

        return examples

    def _augment_example(self, example: TrainingExample) -> TrainingExample:
        """
        Аугментирует пример используя симметрии Го
        (повороты и отражения)
        """
        # Выбираем случайную трансформацию
        transform = random.randint(0, 7)  # 4 поворота × 2 отражения

        # Применяем трансформацию к board input
        augmented_input = self._transform_board_input(example.board_input, transform)

        # Применяем к policy target
        augmented_policy = self._transform_policy(example.policy_target, transform)

        # Применяем к ownership target если есть
        augmented_ownership = None
        if example.ownership_target is not None:
            augmented_ownership = self._transform_2d_array(example.ownership_target, transform)

        return TrainingExample(
            augmented_input,
            augmented_policy,
            example.value_target,  # value не зависит от трансформации
            augmented_ownership
        )

    def _transform_board_input(self, board_input: np.ndarray, transform: int) -> np.ndarray:
        """Трансформирует board input (channels × height × width)"""
        result = board_input.copy()

        # Трансформируем только пространственные каналы
        # (не трансформируем глобальные features как текущий игрок, komi и т.д.)
        spatial_channels = min(12, board_input.shape[0])  # первые каналы пространственные

        for c in range(spatial_channels):
            result[c] = self._transform_2d_array(board_input[c], transform)

        return result

    def _transform_policy(self, policy: np.ndarray, transform: int) -> np.ndarray:
        """Трансформирует policy вектор"""
        # Разделяем на moves и pass
        pass_prob = policy[-1]
        move_probs = policy[:-1].reshape(self.board_size, self.board_size)

        # Трансформируем move probabilities
        transformed_moves = self._transform_2d_array(move_probs, transform)

        # Собираем обратно
        result = np.zeros_like(policy)
        result[:-1] = transformed_moves.flatten()
        result[-1] = pass_prob

        return result

    def _transform_2d_array(self, arr: np.ndarray, transform: int) -> np.ndarray:
        """Применяет трансформацию к 2D массиву"""
        # transform: 0-3 повороты, 4-7 повороты + отражение

        if transform >= 4:
            arr = np.fliplr(arr)  # горизонтальное отражение
            transform -= 4

        # Поворот на 90° × transform раз
        return np.rot90(arr, transform)

    def __len__(self):
        return len(self.buffer)

class GoTrainer:
    """
    Основной класс для обучения агента игре Го
    """

    def __init__(self, config: 'ConfigManager'):
        self.config = config  # Сохраняем весь менеджер
        self.training_config = config.training  # Выделяем конфиг обучения для удобства

        # Определяем устройство из правильной секции
        if config.system.device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(config.system.device)

        print(f"Используем устройство: {self.device}")

        # Создаем нейронную сеть
        self.neural_net = create_efficient_go_net(
            config.game.board_size, config.model.model_size
        )
        self.neural_net.to(self.device)

        # Создаем оптимизатор
        self.optimizer = optim.AdamW(
            self.neural_net.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=1000, T_mult=2
        )

        # Replay buffer
        self.replay_buffer = ReplayBuffer(self.training_config.buffer_size, config.game.board_size)

        # Агенты для self-play и evaluation
        self.training_agent = GoAIAgent(
            config=config,  # Передаем полный конфиг
            device=str(self.device)
        )

        # Статистика обучения
        self.training_stats = defaultdict(list)
        self.iteration = 0
        self.best_win_rate = 0.0

        # Создаем директории
        Path(self.training_config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def train(self, num_iterations: int):
        """
        Основной цикл обучения

        Args:
            num_iterations: количество итераций обучения
        """
        print(f"Начинаем обучение на {num_iterations} итераций")
        print(f"Параметров в модели: {sum(p.numel() for p in self.neural_net.parameters()):,}")

        for iteration in range(num_iterations):
            self.iteration = iteration
            print(f"\n{'='*60}")
            print(f"ИТЕРАЦИЯ {iteration + 1}/{num_iterations}")
            print(f"{'='*60}")

            # 1. Self-play фаза
            start_time = time.time()
            self._generate_self_play_data()
            self_play_time = time.time() - start_time

            # 2. Обучение фаза
            if len(self.replay_buffer) >= self.training_config.min_buffer_size:
                start_time = time.time()
                training_metrics = self._training_step()
                training_time = time.time() - start_time

                # Обновляем статистику
                self.training_stats['policy_loss'].append(training_metrics['policy_loss'])
                self.training_stats['value_loss'].append(training_metrics['value_loss'])
                if 'ownership_loss' in training_metrics:
                    self.training_stats['ownership_loss'].append(training_metrics['ownership_loss'])

                print(f"Обучение завершено за {training_time:.1f}с")
                print(f"Policy Loss: {training_metrics['policy_loss']:.4f}")
                print(f"Value Loss: {training_metrics['value_loss']:.4f}")
                if 'ownership_loss' in training_metrics:
                    print(f"Ownership Loss: {training_metrics['ownership_loss']:.4f}")

            # 3. Evaluation фаза
            if (iteration + 1) % self.training_config.eval_interval == 0:
                win_rate = self._evaluate_agent()
                self.training_stats['win_rate'].append(win_rate)

                if win_rate > self.best_win_rate:
                    self.best_win_rate = win_rate
                    self._save_best_model()

            # 4. Сохранение checkpoint
            if (iteration + 1) % self.training_config.save_interval == 0:
                self._save_checkpoint()

            print(f"Итерация завершена. Self-play: {self_play_time:.1f}с")
            print(f"Размер буфера: {len(self.replay_buffer)}")

        print("\n🎉 Обучение завершено!")
        self._save_final_model()
        self._plot_training_curves()

    def _generate_self_play_data(self):
        """Генерирует данные через self-play с playout cap randomization"""
        print(f"Генерируем {self.training_config.games_per_iteration} self-play игр...")

        # Обновляем веса агента
        self.training_agent.neural_net.load_state_dict(self.neural_net.state_dict())

        games_completed = 0
        examples_generated = 0

        for game_idx in range(self.training_config.games_per_iteration):
            game = GoGame(self.config.game.board_size)
            game_examples = []

            while not game.game_ended:
                if random.random() < self.training_config.fast_play_ratio:
                    num_sims = self.training_config.mcts_simulations_fast
                    add_noise = False
                else:
                    num_sims = self.config.mcts.simulations
                    add_noise = True

                move, action_probs = run_mcts_search(
                    self.training_agent.neural_net,
                    game,
                    self.training_agent.mcts_config,
                    num_simulations=num_sims,
                    temperature=1.0,
                    add_noise=add_noise
                )

                if num_sims == self.config.mcts.simulations:
                    board_input = self.training_agent._game_to_input(game)
                    ownership_target = None
                    if self.training_config.use_ownership_target:
                        with torch.no_grad():
                            self.neural_net.eval()
                            input_tensor = torch.from_numpy(board_input[np.newaxis, ...]).float().to(self.device)
                            outputs = self.neural_net(input_tensor)
                            if 'ownership' in outputs:
                                ownership_target = outputs['ownership'].cpu().numpy()[0, 0]

                    example = TrainingExample(
                        board_input=board_input,
                        policy_target=action_probs,
                        value_target=0.0,
                        ownership_target=ownership_target
                    )
                    game_examples.append((example, game.current_player))

                if move == (-1, -1):
                    game.pass_move()
                else:
                    game.make_move(move[0], move[1])

            winner = game.get_winner()
            for example, player in game_examples:
                if winner is None or winner == 0:
                    example.value_target = 0.0
                elif winner == player:
                    example.value_target = 1.0
                else:
                    example.value_target = -1.0

            if game_examples:
                self.replay_buffer.add_game([ex for ex, _ in game_examples])
                examples_generated += len(game_examples)

            games_completed += 1
            if (game_idx + 1) % 20 == 0:
                print(f"  Завершено игр: {game_idx + 1}/{self.training_config.games_per_iteration}")

        print(f"Self-play завершен: {games_completed} игр, {examples_generated} примеров")

    def _training_step(self) -> Dict[str, float]:
        """Выполняет один шаг обучения"""
        self.neural_net.train()
        total_policy_loss, total_value_loss, total_ownership_loss = 0.0, 0.0, 0.0
        num_batches = 0

        for step in range(self.training_config.training_steps_per_iteration):
            examples = self.replay_buffer.sample(self.training_config.batch_size, augment=self.training_config.augment_data)
            if len(examples) < self.training_config.batch_size:
                continue

            board_inputs = torch.stack([torch.from_numpy(ex.board_input) for ex in examples]).float().to(self.device)
            policy_targets = torch.stack([torch.from_numpy(ex.policy_target) for ex in examples]).float().to(self.device)
            value_targets = torch.tensor([ex.value_target for ex in examples]).float().to(self.device).unsqueeze(1)

            outputs = self.neural_net(board_inputs)
            policy_loss = F.kl_div(outputs['policy'], policy_targets, reduction='batchmean')
            value_loss = F.mse_loss(outputs['value'], value_targets)
            ownership_loss = torch.tensor(0.0, device=self.device)

            if self.training_config.use_ownership_target and 'ownership' in outputs:
                ownership_examples = [ex for ex in examples if ex.ownership_target is not None]
                if ownership_examples:
                    ownership_targets = torch.stack([torch.from_numpy(ex.ownership_target) for ex in ownership_examples]).float().to(self.device).unsqueeze(1)
                    ownership_preds = outputs['ownership'][:len(ownership_examples)]
                    ownership_loss = F.mse_loss(ownership_preds, ownership_targets)

            total_loss = policy_loss + value_loss + self.training_config.ownership_weight * ownership_loss
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.neural_net.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_ownership_loss += ownership_loss.item()
            num_batches += 1

        return {
            'policy_loss': total_policy_loss / max(1, num_batches),
            'value_loss': total_value_loss / max(1, num_batches),
            'ownership_loss': total_ownership_loss / max(1, num_batches)
        }

    def _evaluate_agent(self) -> float:
        """Оценивает текущего агента против предыдущей версии"""
        print(f"Оценка агента ({self.training_config.eval_games} игр)...")

        eval_agent = GoAIAgent(config=self.config, device=str(self.device))
        eval_agent.neural_net.load_state_dict(self.neural_net.state_dict())

        baseline_config = copy.deepcopy(self.config)
        baseline_config.model.model_size = 'small'
        baseline_agent = GoAIAgent(config=baseline_config, device=str(self.device))

        wins = 0
        total_games = self.training_config.eval_games
        for game_idx in range(total_games):
            if game_idx % 2 == 0:
                result = eval_agent.play_game(baseline_agent, num_simulations=400, show_progress=False)
                if result['winner'] == 1: wins += 1
            else:
                result = baseline_agent.play_game(eval_agent, num_simulations=400, show_progress=False)
                if result['winner'] == -1: wins += 1

        win_rate = wins / total_games
        print(f"Win rate: {win_rate:.3f} ({wins}/{total_games})")
        return win_rate

    def _save_checkpoint(self):
        checkpoint_path = Path(self.training_config.checkpoint_dir) / f"checkpoint_iter_{self.iteration + 1}.pt"
        checkpoint = {
            'iteration': self.iteration, 'model_state_dict': self.neural_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(), 'scheduler_state_dict': self.scheduler.state_dict(),
            'training_stats': dict(self.training_stats), 'config': self.config, 'best_win_rate': self.best_win_rate
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint сохранен: {checkpoint_path}")

    def _save_best_model(self):
        best_model_path = Path(self.training_config.checkpoint_dir) / "best_model.pt"
        torch.save({
            'model_state_dict': self.neural_net.state_dict(), 'iteration': self.iteration,
            'win_rate': self.best_win_rate, 'config': self.config
        }, best_model_path)
        print(f"🏆 Новая лучшая модель сохранена: {best_model_path} (win rate: {self.best_win_rate:.3f})")

    def _save_final_model(self):
        final_path = Path(self.training_config.checkpoint_dir) / "final_model.pt"
        torch.save({
            'model_state_dict': self.neural_net.state_dict(), 'training_stats': dict(self.training_stats),
            'config': self.config, 'total_iterations': self.iteration + 1
        }, final_path)
        print(f"Финальная модель сохранена: {final_path}")

    def _plot_training_curves(self):
        try:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            if self.training_stats['policy_loss']:
                axes[0, 0].plot(self.training_stats['policy_loss']); axes[0, 0].set_title('Policy Loss')
            if self.training_stats['value_loss']:
                axes[0, 1].plot(self.training_stats['value_loss']); axes[0, 1].set_title('Value Loss')
            if self.training_stats['ownership_loss']:
                axes[1, 0].plot(self.training_stats['ownership_loss']); axes[1, 0].set_title('Ownership Loss')
            if self.training_stats['win_rate']:
                axes[1, 1].plot(self.training_stats['win_rate']); axes[1, 1].set_title('Win Rate'); axes[1, 1].set_ylim(0, 1)
            plt.tight_layout()
            plots_path = Path(self.training_config.checkpoint_dir) / "training_curves.png"
            plt.savefig(plots_path, dpi=150, bbox_inches='tight')
            print(f"Графики обучения сохранены: {plots_path}")
        except ImportError:
            print("matplotlib не установлен, графики не построены")

    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.neural_net.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.iteration = checkpoint['iteration']
        self.training_stats = defaultdict(list, checkpoint['training_stats'])
        self.best_win_rate = checkpoint['best_win_rate']
        print(f"Checkpoint загружен: итерация {self.iteration + 1}")

def train_go_agent(config: 'ConfigManager', num_iterations: int, **kwargs):
    """
    Удобная функция для запуска обучения

    Args:
        config: Полный объект ConfigManager
        num_iterations: количество итераций
        **kwargs: дополнительные параметры для TrainingConfig
    """
    # Обновляем конфиг обучения дополнительными параметрами, если они есть
    for key, value in kwargs.items():
        if hasattr(config.training, key):
            setattr(config.training, key, value)

    trainer = GoTrainer(config)
    trainer.train(num_iterations)

    return trainer

if __name__ == "__main__":
    # Пример запуска обучения
    print("Запуск обучения агента для игры Го...")

    # Быстрый тест на маленькой доске
    config = TrainingConfig(
        board_size=9,
        model_size='small',
        games_per_iteration=10,
        mcts_simulations=100,
        mcts_simulations_fast=50,
        training_steps_per_iteration=100,
        eval_interval=2,
        save_interval=2
    )

    trainer = GoTrainer(config)
    trainer.train(5)  # 5 итераций для теста

    print("✅ Тестовое обучение завершено успешно")
