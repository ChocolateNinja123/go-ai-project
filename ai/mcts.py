
"""
Monte Carlo Tree Search (MCTS) для игры Го
Реализация с современными улучшениями:
- PUCT формула из AlphaZero
- Policy target pruning из KataGo
- Forced playouts для лучшей exploration
- Dirichlet noise для исследования
- Efficient tree node management
"""

import numpy as np
import math
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import random
from dataclasses import dataclass
from game_logic import GoGame, Move

@dataclass
class MCTSConfig:
    """Конфигурация для MCTS"""
    c_puct: float = 1.1  # exploration constant
    c_fpu: float = 0.2   # first play urgency reduction
    dirichlet_alpha: float = 0.03  # Dirichlet noise parameter
    dirichlet_epsilon: float = 0.25  # mixing ratio for Dirichlet noise
    forced_playouts_k: float = 2.0  # forced playouts parameter
    temperature: float = 1.0  # temperature for move selection
    add_noise: bool = True  # добавлять ли Dirichlet noise в root

class MCTSNode:
    """
    Узел MCTS дерева с эффективным хранением статистики
    """

    def __init__(self, game_state: GoGame, parent: Optional['MCTSNode'] = None, 
                 move: Optional[Tuple[int, int]] = None, prior_prob: float = 0.0):
        self.game_state = game_state.clone()
        self.parent = parent
        self.move = move  # ход, который привел к этому состоянию
        self.prior_prob = prior_prob

        # MCTS статистика
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: Dict[Tuple[int, int], 'MCTSNode'] = {}
        self.is_expanded = False

        # Для policy target pruning
        self.forced_playouts = 0

    @property
    def value(self) -> float:
        """Средняя value этого узла"""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_leaf(self) -> bool:
        """Проверяет является ли узел листом"""
        return not self.is_expanded

    def select_child(self, config: MCTSConfig) -> 'MCTSNode':
        """
        Выбирает child узел используя PUCT формулу
        """
        if not self.children:
            raise ValueError("No children to select from")

        best_child = None
        best_value = -float('inf')

        total_visits = sum(child.visit_count for child in self.children.values())
        sqrt_total = math.sqrt(total_visits + 1)

        for child in self.children.values():
            # PUCT value
            if child.visit_count == 0:
                # First Play Urgency
                mean_value = self.value - config.c_fpu * math.sqrt(
                    sum(c.prior_prob for c in self.children.values() if c.visit_count > 0)
                )
            else:
                mean_value = child.value

            # UCB часть
            exploration = config.c_puct * child.prior_prob * sqrt_total / (1 + child.visit_count)

            puct_value = mean_value + exploration

            if puct_value > best_value:
                best_value = puct_value
                best_child = child

        return best_child

    def expand(self, policy_probs: np.ndarray, game: GoGame):
        """
        Расширяет узел, создавая child узлы для всех легальных ходов
        """
        if self.is_expanded:
            return

        legal_moves = game.get_legal_moves()

        for move in legal_moves:
            if move == (-1, -1):  # pass move
                move_idx = game.board_size * game.board_size
            else:
                x, y = move
                move_idx = x * game.board_size + y

            if move_idx < len(policy_probs):
                prior_prob = policy_probs[move_idx]

                # Создаем новое состояние игры
                child_game = game.clone()
                if move == (-1, -1):
                    child_game.pass_move()
                else:
                    child_game.make_move(move[0], move[1])

                child_node = MCTSNode(child_game, self, move, prior_prob)
                self.children[move] = child_node

        self.is_expanded = True

    def backup(self, value: float):
        """
        Обновляет статистику по всему пути до корня
        """
        self.visit_count += 1
        self.value_sum += value

        if self.parent is not None:
            # Инвертируем value для родителя (разные игроки)
            self.parent.backup(-value)

    def get_action_probs(self, config: MCTSConfig) -> np.ndarray:
        """
        Возвращает вероятности действий на основе visit counts
        С опциональным policy target pruning
        """
        board_size = self.game_state.board_size
        action_probs = np.zeros(board_size * board_size + 1)  # +1 for pass

        if not self.children:
            return action_probs

        # Собираем visit counts
        visits = {}
        for move, child in self.children.items():
            visits[move] = max(1, child.visit_count - child.forced_playouts)

        total_visits = sum(visits.values())

        if total_visits == 0:
            return action_probs

        # Конвертируем в action probabilities
        for move, visit_count in visits.items():
            if move == (-1, -1):  # pass move
                action_idx = board_size * board_size
            else:
                x, y = move
                action_idx = x * board_size + y

            action_probs[action_idx] = visit_count / total_visits

        return action_probs

class MCTS:
    """
    Monte Carlo Tree Search с современными улучшениями
    """

    def __init__(self, neural_net, config: MCTSConfig = None):
        self.neural_net = neural_net
        self.config = config if config else MCTSConfig()

    def search(self, game: GoGame, num_simulations: int) -> MCTSNode:
        """
        Выполняет MCTS search

        Args:
            game: текущее состояние игры
            num_simulations: количество симуляций

        Returns:
            Root узел после search
        """
        root = MCTSNode(game)

        # Расширяем root
        policy_probs, value, _ = self.neural_net.predict(self._game_to_input(game))

        # Добавляем Dirichlet noise к policy в root
        if self.config.add_noise and not game.game_ended:
            legal_moves = game.get_legal_moves()
            noise = np.random.dirichlet([self.config.dirichlet_alpha] * len(legal_moves))

            # Применяем noise только к легальным ходам
            for i, move in enumerate(legal_moves):
                if move == (-1, -1):
                    move_idx = game.board_size * game.board_size
                else:
                    x, y = move
                    move_idx = x * game.board_size + y

                if move_idx < len(policy_probs):
                    policy_probs[move_idx] = (
                        (1 - self.config.dirichlet_epsilon) * policy_probs[move_idx] +
                        self.config.dirichlet_epsilon * noise[i]
                    )

        root.expand(policy_probs, game)
        root.backup(value)

        # Forced playouts в root для лучшего exploration
        if self.config.forced_playouts_k > 0:
            self._apply_forced_playouts(root)

        # Выполняем симуляции
        for _ in range(num_simulations - 1):  # -1 так как уже сделали одну
            self._simulate(root)

        return root

    def _simulate(self, root: MCTSNode):
        """Одна симуляция MCTS"""
        node = root
        path = [node]

        # Selection: идем вниз по дереву, выбирая лучшие узлы
        while not node.is_leaf() and not node.game_state.game_ended:
            node = node.select_child(self.config)
            path.append(node)

        # Expansion & Evaluation
        if not node.game_state.game_ended:
            # Получаем предсказания сети
            policy_probs, value, _ = self.neural_net.predict(
                self._game_to_input(node.game_state)
            )

            # Расширяем узел
            node.expand(policy_probs, node.game_state)

        else:
            # Игра окончена, используем реальный результат
            winner = node.game_state.get_winner()
            current_player = node.game_state.current_player

            if winner is None or winner == 0:
                value = 0.0
            elif winner == current_player:
                value = 1.0
            else:
                value = -1.0

        # Backup: обновляем статистику по всему пути
        for path_node in reversed(path):
            path_node.backup(value)
            value = -value  # инвертируем для следующего уровня

    def _apply_forced_playouts(self, node: MCTSNode):
        """
        Применяет forced playouts к child узлам root для лучшего exploration
        Идея из KataGo
        """
        if not node.children:
            return

        total_visits = sum(child.visit_count for child in node.children.values())

        for child in node.children.values():
            # Вычисляем минимальное количество forced playouts
            min_playouts = int(
                self.config.forced_playouts_k * child.prior_prob * 
                math.sqrt(total_visits)
            )

            # Добавляем forced playouts если нужно
            needed_playouts = max(0, min_playouts - child.visit_count)
            child.forced_playouts = min(needed_playouts, child.visit_count)

    def get_best_move(self, root: MCTSNode, temperature: float = None) -> Tuple[int, int]:
        """
        Выбирает лучший ход на основе visit counts

        Args:
            root: корневой узел после search
            temperature: температура для выбора (None = использовать из config)

        Returns:
            Лучший ход (x, y) или (-1, -1) для pass
        """
        if temperature is None:
            temperature = self.config.temperature

        if not root.children:
            return (-1, -1)  # pass если нет детей

        if temperature < 1e-6:
            # Детерминистичный выбор
            best_move = None
            best_visits = -1

            for move, child in root.children.items():
                effective_visits = max(1, child.visit_count - child.forced_playouts)
                if effective_visits > best_visits:
                    best_visits = effective_visits
                    best_move = move

            return best_move if best_move else (-1, -1)

        else:
            # Стохастический выбор с температурой
            moves = list(root.children.keys())
            visits = [
                max(1, child.visit_count - child.forced_playouts) 
                for child in root.children.values()
            ]

            # Применяем температуру
            log_visits = np.log(np.array(visits) + 1e-10)
            probs = np.exp(log_visits / temperature)
            probs /= np.sum(probs)

            # Выбираем ход
            chosen_idx = np.random.choice(len(moves), p=probs)
            return moves[chosen_idx]

    def _game_to_input(self, game: GoGame) -> np.ndarray:
        """
        Конвертирует состояние игры в input для нейронной сети

        Создает feature planes:
        - Текущие камни игрока (1 plane)
        - Камни противника (1 plane) 
        - История последних N ходов (2*N planes)
        - Легальность ходов (1 plane)
        - Текущий игрок (1 plane)
        - Ko позиция (1 plane)
        - Захваченные камни (2 planes)
        """
        board_size = game.board_size
        
        # Получаем требуемое количество плоскостей из конфига MCTS
        # Если конфига нет (например, при прямом вызове), используем стандартное значение
        num_planes = getattr(self.config, 'input_planes', 17)
        
        input_array = np.zeros((num_planes, board_size, board_size), dtype=np.float32)

        current_player = game.current_player

        # --- Обязательные плоскости (первые 3) ---
        # Plane 0: камни текущего игрока
        input_array[0] = (game.board == current_player).astype(np.float32)
        # Plane 1: камни противника
        input_array[1] = (game.board == -current_player).astype(np.float32)
        # Plane 2: текущий игрок (1 если черные, 0 если белые)
        input_array[2].fill(1.0 if current_player == 1 else 0.0)

        plane_idx = 3
        if num_planes <= 3:
            return input_array

        # --- История ходов (8 плоскостей, если хватает места) ---
        if plane_idx + 8 <= num_planes:
            history_length = min(4, len(game.move_history))
            for i in range(history_length):
                move = game.move_history[-(i+1)]
                if move.x >= 0 and move.y >= 0:
                    history_plane_start = plane_idx + i * 2
                    if move.player == current_player:
                        input_array[history_plane_start][move.x, move.y] = 1.0
                    else:
                        input_array[history_plane_start + 1][move.x, move.y] = 1.0
            plane_idx += 8
        
        if plane_idx >= num_planes:
            return input_array

        # --- Дополнительные фичи (добавляются по одной, пока есть место) ---
        
        # Легальные ходы
        if plane_idx < num_planes:
            legal_moves = game.get_legal_moves()
            for move in legal_moves:
                if move != (-1, -1):
                    x, y = move
                    input_array[plane_idx][x, y] = 1.0
            plane_idx += 1
        
        if plane_idx >= num_planes:
            return input_array
            
        # Ko позиция
        if plane_idx < num_planes:
            if game.ko_position is not None:
                input_array[plane_idx] = (game.ko_position != 0).astype(np.float32)
            plane_idx += 1
            
        if plane_idx >= num_planes:
            return input_array
            
        # Захваченные камни
        if plane_idx + 2 <= num_planes:
            max_captured = board_size * board_size * 0.4
            input_array[plane_idx].fill(game.captured_stones[current_player] / max(1, max_captured))
            input_array[plane_idx + 1].fill(game.captured_stones[-current_player] / max(1, max_captured))
            plane_idx += 2

        if plane_idx >= num_planes:
            return input_array
            
        # Количество ходов
        if plane_idx < num_planes:
            max_moves = board_size * board_size * 2
            input_array[plane_idx].fill(len(game.move_history) / max(1, max_moves))
            plane_idx += 1
            
        if plane_idx >= num_planes:
            return input_array
            
        # Komi
        if plane_idx < num_planes:
            input_array[plane_idx].fill(game.komi / (board_size * board_size) * (1 if current_player == -1 else -1))
            plane_idx += 1
            
        return input_array

def run_mcts_search(neural_net, game: GoGame, config: MCTSConfig, num_simulations: int = 800,
                   temperature: float = 1.0, add_noise: bool = True) -> Tuple[Tuple[int, int], np.ndarray]:
    """
    Удобная функция для выполнения MCTS search

    Returns:
        (best_move, action_probabilities)
    """
    config.temperature = temperature
    config.add_noise = add_noise
    mcts = MCTS(neural_net, config)

    root = mcts.search(game, num_simulations)
    best_move = mcts.get_best_move(root, temperature)
    action_probs = root.get_action_probs(config)

    return best_move, action_probs

if __name__ == "__main__":
    # Тестирование MCTS
    from .neural_net import create_efficient_go_net

    print("Тестирование MCTS...")

    # Создаем модель и игру
    model = create_efficient_go_net(9, 'small')  # маленькая модель для теста
    game = GoGame(9)

    # Запускаем MCTS
    best_move, action_probs = run_mcts_search(model, game, 100, temperature=1.0)

    print(f"Лучший ход: {best_move}")
    print(f"Общая сумма вероятностей: {action_probs.sum():.4f}")
    print("✅ MCTS тест прошел успешно")
