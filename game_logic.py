
"""
Game Logic для игры Го
Основной модуль, реализующий правила и механику игры Го
"""

import numpy as np
from typing import Tuple, List, Optional, Set
from collections import deque
from dataclasses import dataclass
import copy

@dataclass
class Move:
    """Представление хода в игре Го"""
    x: int
    y: int
    player: int  # 1 для черных, -1 для белых, 0 для пустой клетки

    def __hash__(self):
        return hash((self.x, self.y, self.player))

class GoGame:
    """
    Основной класс игры Го с современной реализацией правил
    Включает правила ко, самоубийства и подсчет территории
    """

    def __init__(self, board_size: int = 19, komi: float = 7.5):
        """
        Инициализация игры Го

        Args:
            board_size: размер доски (9, 13 или 19)
            komi: компенсация белым за ход вторыми
        """
        self.board_size = board_size
        self.komi = komi
        self.board = np.zeros((board_size, board_size), dtype=np.int8)
        self.current_player = 1  # 1 - черные, -1 - белые
        self.move_history = []
        self.captured_stones = {1: 0, -1: 0}  # захваченные камни
        self.ko_position = None  # позиция для правила ко
        self.consecutive_passes = 0
        self.game_ended = False

    def is_valid_move(self, x: int, y: int, player: int) -> bool:
        """
        Проверяет валидность хода

        Args:
            x, y: координаты хода
            player: игрок (1 или -1)

        Returns:
            True если ход валиден
        """
        # Проверка границ доски
        if not (0 <= x < self.board_size and 0 <= y < self.board_size):
            return False

        # Проверка что клетка пуста
        if self.board[x, y] != 0:
            return False

        # Создаем копию доски для проверки
        test_board = self.board.copy()
        test_board[x, y] = player

        # Проверяем захваты противника
        opponent = -player
        captured_groups = []
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if (0 <= nx < self.board_size and 0 <= ny < self.board_size and
                test_board[nx, ny] == opponent):
                group = self._get_group(test_board, nx, ny)
                if self._count_liberties(test_board, group) == 0:
                    captured_groups.extend(group)

        # Удаляем захваченные камни
        for gx, gy in captured_groups:
            test_board[gx, gy] = 0

        # Проверяем что наша группа имеет дыхания (правило самоубийства)
        our_group = self._get_group(test_board, x, y)
        if self._count_liberties(test_board, our_group) == 0:
            return False

        # Проверяем правило ко
        if self.ko_position is not None and np.array_equal(test_board, self.ko_position):
            return False

        return True

    def make_move(self, x: int, y: int, player: int = None) -> bool:
        """
        Делает ход на доске

        Args:
            x, y: координаты хода
            player: игрок (если None, используется текущий)

        Returns:
            True если ход успешно сделан
        """
        if player is None:
            player = self.current_player

        if not self.is_valid_move(x, y, player):
            return False

        # Сохраняем текущее состояние для правила ко
        old_board = self.board.copy()

        # Делаем ход
        self.board[x, y] = player

        # Захватываем камни противника
        opponent = -player
        total_captured = 0
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if (0 <= nx < self.board_size and 0 <= ny < self.board_size and
                self.board[nx, ny] == opponent):
                group = self._get_group(self.board, nx, ny)
                if self._count_liberties(self.board, group) == 0:
                    for gx, gy in group:
                        self.board[gx, gy] = 0
                        total_captured += 1

        self.captured_stones[player] += total_captured

        # Обновляем позицию ко
        if total_captured == 1 and len(self._get_group(self.board, x, y)) == 1:
            self.ko_position = old_board
        else:
            self.ko_position = None

        # Добавляем ход в историю
        move = Move(x, y, player)
        self.move_history.append(move)

        # Переключаем игрока
        self.current_player = -self.current_player
        self.consecutive_passes = 0

        return True

    def pass_move(self, player: int = None) -> None:
        """Пропускает ход"""
        if player is None:
            player = self.current_player

        move = Move(-1, -1, player)  # -1, -1 означает пас
        self.move_history.append(move)
        self.current_player = -self.current_player
        self.consecutive_passes += 1

        if self.consecutive_passes >= 2:
            self.game_ended = True

    def _get_group(self, board: np.ndarray, x: int, y: int) -> List[Tuple[int, int]]:
        """Получает группу связанных камней"""
        if board[x, y] == 0:
            return []

        color = board[x, y]
        group = []
        visited = set()
        queue = deque([(x, y)])

        while queue:
            cx, cy = queue.popleft()
            if (cx, cy) in visited:
                continue

            visited.add((cx, cy))
            group.append((cx, cy))

            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nx, ny = cx + dx, cy + dy
                if (0 <= nx < self.board_size and 0 <= ny < self.board_size and
                    (nx, ny) not in visited and board[nx, ny] == color):
                    queue.append((nx, ny))

        return group

    def _count_liberties(self, board: np.ndarray, group: List[Tuple[int, int]]) -> int:
        """Подсчитывает дыхания для группы"""
        liberties = set()
        for x, y in group:
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if (0 <= nx < self.board_size and 0 <= ny < self.board_size and
                    board[nx, ny] == 0):
                    liberties.add((nx, ny))
        return len(liberties)

    def get_legal_moves(self, player: int = None) -> List[Tuple[int, int]]:
        """Получает все легальные ходы для игрока"""
        if player is None:
            player = self.current_player

        legal_moves = []
        for x in range(self.board_size):
            for y in range(self.board_size):
                if self.is_valid_move(x, y, player):
                    legal_moves.append((x, y))

        # Всегда можно пасовать
        legal_moves.append((-1, -1))
        return legal_moves

    def calculate_score(self) -> Tuple[float, float]:
        """
        Подсчет очков в конце игры (по правилам территории)

        Returns:
            (очки черных, очки белых)
        """
        # Находим территории
        territory = np.zeros_like(self.board)
        visited = np.zeros_like(self.board, dtype=bool)

        for x in range(self.board_size):
            for y in range(self.board_size):
                if not visited[x, y] and self.board[x, y] == 0:
                    territory_group, surrounding = self._get_territory(x, y, visited)

                    # Если территория окружена только одним цветом
                    if len(surrounding) == 1:
                        owner = list(surrounding)[0]
                        for tx, ty in territory_group:
                            territory[tx, ty] = owner

        # Подсчет очков
        black_territory = np.sum(territory == 1)
        white_territory = np.sum(territory == -1)
        black_stones = np.sum(self.board == 1)
        white_stones = np.sum(self.board == -1)

        black_score = black_territory + black_stones + self.captured_stones[1]
        white_score = white_territory + white_stones + self.captured_stones[-1] + self.komi

        return black_score, white_score

    def _get_territory(self, x: int, y: int, visited: np.ndarray) -> Tuple[List[Tuple[int, int]], Set[int]]:
        """Получает территорию и окружающие её цвета"""
        territory = []
        surrounding_colors = set()
        queue = deque([(x, y)])

        while queue:
            cx, cy = queue.popleft()
            if visited[cx, cy]:
                continue

            visited[cx, cy] = True

            if self.board[cx, cy] == 0:
                territory.append((cx, cy))
                for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < self.board_size and 0 <= ny < self.board_size:
                        if not visited[nx, ny]:
                            if self.board[nx, ny] == 0:
                                queue.append((nx, ny))
                            else:
                                surrounding_colors.add(self.board[nx, ny])
            else:
                surrounding_colors.add(self.board[cx, cy])

        return territory, surrounding_colors

    def get_winner(self) -> Optional[int]:
        """Определяет победителя игры"""
        if not self.game_ended:
            return None

        black_score, white_score = self.calculate_score()
        if black_score > white_score:
            return 1
        elif white_score > black_score:
            return -1
        else:
            return 0  # ничья

    def get_board_state(self) -> np.ndarray:
        """Возвращает текущее состояние доски"""
        return self.board.copy()

    def clone(self) -> 'GoGame':
        """Создает копию игры"""
        cloned_game = GoGame(self.board_size, self.komi)
        cloned_game.board = self.board.copy()
        cloned_game.current_player = self.current_player
        cloned_game.move_history = self.move_history.copy()
        cloned_game.captured_stones = self.captured_stones.copy()
        cloned_game.ko_position = self.ko_position.copy() if self.ko_position is not None else None
        cloned_game.consecutive_passes = self.consecutive_passes
        cloned_game.game_ended = self.game_ended
        return cloned_game
