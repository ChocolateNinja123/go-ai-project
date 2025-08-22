
"""
AI Agent для игры Го
Объединяет нейронную сеть и MCTS в единого интеллектуального агента
Включает современные техники из исследований
"""

import torch
import numpy as np
from typing import Tuple, Optional, Dict, Any
import time
import os
from pathlib import Path

from typing import List, Tuple, Optional, Dict, Any
from game_logic import GoGame
from .neural_net import GoNeuralNetwork, create_efficient_go_net
from .mcts import MCTS, MCTSConfig, run_mcts_search

class GoAIAgent:
    """
    Интеллектуальный агент для игры Го
    Объединяющий нейронную сеть и MCTS поиск
    """

    def __init__(self, config, model_path: Optional[str] = None, device: str = 'auto'):
        """
        Инициализация ИИ агента

        Args:
            config: Полный объект ConfigManager
            model_path: путь к сохраненной модели (None для новой модели)
            device: устройство для вычислений ('auto', 'cpu', 'cuda')
        """
        self.config = config
        self.board_size = config.game.board_size
        self.model_size = config.model.model_size

        # Определяем устройство
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Используем устройство: {self.device}")

        # Создаем нейронную сеть
        self.neural_net = create_efficient_go_net(self.board_size, self.model_size)
        self.neural_net.to(self.device)

        # Загружаем предобученную модель если есть
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
            print(f"Загружена модель из {model_path}")
        else:
            print("Создана новая модель")

        # Создаем конфигурацию MCTS из основного конфига
        self.mcts_config = config.mcts
        # Устанавливаем правильное количество входных плоскостей!
        num_planes = config.model.size_configs[self.model_size]['input_planes']
        self.mcts_config.input_planes = num_planes

        # Статистика
        self.games_played = 0
        self.total_thinking_time = 0.0

    def _create_mcts_config(self, board_size: int) -> MCTSConfig:
        """Создает конфигурацию MCTS адаптированную к размеру доски"""
        # Адаптируем параметры к размеру доски
        if board_size <= 9:
            dirichlet_alpha = 0.15
            c_puct = 1.0
        elif board_size <= 13:
            dirichlet_alpha = 0.08
            c_puct = 1.1
        else:  # 19x19
            dirichlet_alpha = 0.03
            c_puct = 1.1

        return MCTSConfig(
            c_puct=c_puct,
            c_fpu=0.2,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_epsilon=0.25,
            forced_playouts_k=2.0,
            temperature=1.0,
            add_noise=True
        )

    def select_move(self, game: GoGame, num_simulations: int = 800, 
                   temperature: float = None, thinking_time: float = None) -> Tuple[int, int]:
        """
        Выбирает лучший ход для текущей позиции

        Args:
            game: текущее состояние игры
            num_simulations: количество MCTS симуляций
            temperature: температура для выбора хода (None = автоматически)
            thinking_time: максимальное время на размышления в секундах

        Returns:
            Выбранный ход (x, y) или (-1, -1) для пас
        """
        start_time = time.time()

        # Определяем температуру автоматически если не задана
        if temperature is None:
            move_count = len(game.move_history)
            if move_count < 30:  # opening
                temperature = 1.0
            elif move_count < 150:  # middle game  
                temperature = 0.5
            else:  # endgame
                temperature = 0.1

        # Адаптируем количество симуляций к времени
        if thinking_time:
            # Простая эвристика: больше симуляций для важных позиций
            if self._is_critical_position(game):
                num_simulations = min(num_simulations * 2, 1600)

        # Конфигурируем MCTS
        config = MCTSConfig(
            c_puct=self.mcts_config.c_puct,
            c_fpu=self.mcts_config.c_fpu,
            dirichlet_alpha=self.mcts_config.dirichlet_alpha,
            dirichlet_epsilon=self.mcts_config.dirichlet_epsilon,
            forced_playouts_k=self.mcts_config.forced_playouts_k,
            temperature=temperature,
            add_noise=self.mcts_config.add_noise
        )

        # Выполняем MCTS поиск
        mcts = MCTS(self.neural_net, config)
        root = mcts.search(game, num_simulations)

        # Выбираем лучший ход
        best_move = mcts.get_best_move(root, temperature)

        # Обновляем статистику
        elapsed_time = time.time() - start_time
        self.total_thinking_time += elapsed_time

        return best_move

    def evaluate_position(self, game: GoGame) -> Dict[str, Any]:
        """
        Оценивает позицию на доске

        Returns:
            Словарь с оценками (value, policy, ownership если доступно)
        """
        self.neural_net.eval()

        # Конвертируем игру в input для сети
        board_input = self._game_to_input(game)

        # Получаем предсказания
        policy_probs, value, ownership = self.neural_net.predict(board_input)

        # Создаем читаемую policy map
        policy_map = np.zeros((game.board_size, game.board_size))
        for x in range(game.board_size):
            for y in range(game.board_size):
                if game.is_valid_move(x, y, game.current_player):
                    move_idx = x * game.board_size + y
                    if move_idx < len(policy_probs):
                        policy_map[x, y] = policy_probs[move_idx]

        result = {
            'value': float(value),
            'policy_map': policy_map,
            'pass_probability': float(policy_probs[-1]) if len(policy_probs) > 0 else 0.0,
            'best_moves': self._get_top_moves(game, policy_probs)
        }

        if ownership is not None:
            result['ownership'] = ownership

        return result

    def _get_top_moves(self, game: GoGame, policy_probs: np.ndarray, top_k: int = 5) -> List[Tuple[Tuple[int, int], float]]:
        """Получает топ-K ходов с вероятностями"""
        moves_with_probs = []

        legal_moves = game.get_legal_moves()
        for move in legal_moves:
            if move == (-1, -1):
                prob = policy_probs[-1] if len(policy_probs) > 0 else 0.0
            else:
                x, y = move
                move_idx = x * game.board_size + y
                prob = policy_probs[move_idx] if move_idx < len(policy_probs) else 0.0

            moves_with_probs.append((move, prob))

        # Сортируем по вероятности и берем топ-K
        moves_with_probs.sort(key=lambda x: x[1], reverse=True)
        return moves_with_probs[:top_k]

    def _is_critical_position(self, game: GoGame) -> bool:
        """Определяет является ли позиция критической (нужно больше времени на размышления)"""
        # Простая эвристика: критичные позиции
        # 1. Много недавних захватов
        recent_captures = 0
        for i in range(min(10, len(game.move_history))):
            move = game.move_history[-(i+1)]
            # Здесь можно добавить логику для определения захватов

        # 2. Мало легальных ходов (может быть ko fight)
        legal_moves = len(game.get_legal_moves())

        # 3. Endgame (много ходов сыграно)
        move_count = len(game.move_history)

        return (recent_captures > 3 or 
                legal_moves < game.board_size or 
                move_count > game.board_size * game.board_size * 0.7)

    def _game_to_input(self, game: GoGame) -> np.ndarray:
        """Конвертирует игру в input для нейронной сети"""
        # Используем функцию из MCTS модуля
        mcts = MCTS(self.neural_net, self.mcts_config)
        return mcts._game_to_input(game)

    def play_game(self, opponent_agent: 'GoAIAgent', num_simulations: int = 800,
                 show_progress: bool = True) -> Dict[str, Any]:
        """
        Играет полную игру против другого агента

        Args:
            opponent_agent: агент-противник
            num_simulations: количество MCTS симуляций на ход
            show_progress: показывать ли прогресс игры

        Returns:
            Результаты игры
        """
        game = GoGame(self.board_size)
        move_history = []

        agents = {1: self, -1: opponent_agent}  # черные: self, белые: opponent

        while not game.game_ended:
            current_agent = agents[game.current_player]

            if show_progress:
                player_name = "Черные" if game.current_player == 1 else "Белые"
                print(f"\nХод {len(game.move_history) + 1}: {player_name}")

            # Выбираем ход
            move = current_agent.select_move(game, num_simulations)

            # Делаем ход
            if move == (-1, -1):
                game.pass_move()
                if show_progress:
                    print("Пас")
            else:
                success = game.make_move(move[0], move[1])
                if not success:
                    print(f"Неверный ход: {move}")
                    break
                if show_progress:
                    print(f"Ход: {chr(ord('A') + move[1])}{move[0] + 1}")

            move_history.append((move, game.current_player))

        # Подсчитываем результат
        black_score, white_score = game.calculate_score()
        winner = game.get_winner()

        result = {
            'winner': winner,
            'black_score': black_score,
            'white_score': white_score,
            'move_count': len(game.move_history),
            'final_board': game.get_board_state(),
            'move_history': move_history
        }

        self.games_played += 1
        if opponent_agent != self:
            opponent_agent.games_played += 1

        if show_progress:
            winner_name = {1: "Черные", -1: "Белые", 0: "Ничья", None: "Неопределен"}[winner]
            print(f"\n=== Игра окончена ===")
            print(f"Победитель: {winner_name}")
            print(f"Очки - Черные: {black_score:.1f}, Белые: {white_score:.1f}")
            print(f"Количество ходов: {len(game.move_history)}")

        return result

    def save_model(self, path: str):
        """Сохраняет модель на диск"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            'model_state_dict': self.neural_net.state_dict(),
            'board_size': self.board_size,
            'model_size': self.model_size,
            'games_played': self.games_played,
            'total_thinking_time': self.total_thinking_time
        }

        torch.save(save_dict, path)
        print(f"Модель сохранена в {path}")

    def load_model(self, path: str):
        """Загружает модель с диска"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Файл модели не найден: {path}")

        checkpoint = torch.load(path, map_location=self.device)

        self.neural_net.load_state_dict(checkpoint['model_state_dict'])
        self.games_played = checkpoint.get('games_played', 0)
        self.total_thinking_time = checkpoint.get('total_thinking_time', 0.0)

        print(f"Модель загружена из {path}")
        print(f"Игр сыграно: {self.games_played}")
        print(f"Общее время размышлений: {self.total_thinking_time:.1f}с")

    def get_statistics(self) -> Dict[str, Any]:
        """Возвращает статистику агента"""
        avg_thinking_time = (self.total_thinking_time / max(1, self.games_played))

        return {
            'games_played': self.games_played,
            'total_thinking_time': self.total_thinking_time,
            'average_thinking_time': avg_thinking_time,
            'board_size': self.board_size,
            'model_size': self.model_size,
            'device': str(self.device),
            'model_parameters': sum(p.numel() for p in self.neural_net.parameters())
        }

class MultiAgentArena:
    """
    Арена для турниров между несколькими агентами
    Полезно для тестирования и сравнения разных версий
    """

    def __init__(self, agents: List[GoAIAgent]):
        """
        Args:
            agents: список агентов для турнира
        """
        self.agents = agents
        self.results = []

    def run_tournament(self, games_per_pair: int = 10, 
                      num_simulations: int = 400) -> Dict[str, Any]:
        """
        Запускает турнир всех против всех

        Args:
            games_per_pair: количество игр между каждой парой агентов
            num_simulations: количество MCTS симуляций на ход

        Returns:
            Результаты турнира
        """
        results = {}

        print(f"Запускаем турнир между {len(self.agents)} агентами")
        print(f"Игр между парами: {games_per_pair}")

        # Играем все против всех
        for i, agent1 in enumerate(self.agents):
            for j, agent2 in enumerate(self.agents):
                if i >= j:  # избегаем дублирования и игр сам с собой
                    continue

                pair_name = f"Agent_{i}_vs_Agent_{j}"
                print(f"\nИграем {pair_name}...")

                wins = {i: 0, j: 0, 'draws': 0}

                for game_num in range(games_per_pair):
                    # Чередуем цвета
                    if game_num % 2 == 0:
                        black_agent, white_agent = agent1, agent2
                        black_idx, white_idx = i, j
                    else:
                        black_agent, white_agent = agent2, agent1
                        black_idx, white_idx = j, i

                    # Играем игру
                    game_result = black_agent.play_game(
                        white_agent, num_simulations, show_progress=False
                    )

                    # Записываем результат
                    winner = game_result['winner']
                    if winner == 1:  # черные выиграли
                        wins[black_idx] += 1
                    elif winner == -1:  # белые выиграли
                        wins[white_idx] += 1
                    else:  # ничья
                        wins['draws'] += 1

                    print(f"  Игра {game_num + 1}: {'Черные' if winner == 1 else 'Белые' if winner == -1 else 'Ничья'}")

                results[pair_name] = wins

                # Показываем итоги пары
                print(f"Результат {pair_name}:")
                print(f"  Agent_{i}: {wins[i]} побед")
                print(f"  Agent_{j}: {wins[j]} побед") 
                print(f"  Ничьи: {wins['draws']}")

        self.results = results
        return results

    def print_tournament_summary(self):
        """Выводит сводку турнира"""
        if not self.results:
            print("Турнир еще не проводился")
            return

        print("\n" + "="*50)
        print("СВОДКА ТУРНИРА")
        print("="*50)

        # Подсчитываем общую статистику для каждого агента
        agent_stats = {i: {'wins': 0, 'losses': 0, 'draws': 0} 
                      for i in range(len(self.agents))}

        for pair_name, wins in self.results.items():
            # Парсим имена агентов из строки
            parts = pair_name.split('_vs_')
            agent1_idx = int(parts[0].split('_')[1])
            agent2_idx = int(parts[1].split('_')[1])

            agent_stats[agent1_idx]['wins'] += wins[agent1_idx]
            agent_stats[agent1_idx]['losses'] += wins[agent2_idx]
            agent_stats[agent1_idx]['draws'] += wins['draws']

            agent_stats[agent2_idx]['wins'] += wins[agent2_idx]
            agent_stats[agent2_idx]['losses'] += wins[agent1_idx]
            agent_stats[agent2_idx]['draws'] += wins['draws']

        # Выводим рейтинг
        for i, stats in agent_stats.items():
            total_games = stats['wins'] + stats['losses'] + stats['draws']
            win_rate = stats['wins'] / max(1, total_games) * 100

            print(f"Agent_{i}: {stats['wins']}-{stats['losses']}-{stats['draws']} "
                  f"({win_rate:.1f}% побед)")

if __name__ == "__main__":
    # Тестирование AI агента
    print("Создаем и тестируем AI агента...")

    # Создаем агента для 9x9 доски
    agent = GoAIAgent(board_size=9, model_size='small')

    # Тестируем оценку позиции
    game = GoGame(9)
    evaluation = agent.evaluate_position(game)

    print(f"Оценка начальной позиции: {evaluation['value']:.3f}")
    print(f"Лучшие ходы: {evaluation['best_moves'][:3]}")

    # Тестируем выбор хода
    move = agent.select_move(game, num_simulations=50)
    print(f"Выбранный ход: {move}")

    print("✅ AI агент успешно создан и протестирован")
