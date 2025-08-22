
"""
Главный файл игры Го с графическим интерфейсом
Поддерживает режимы: Человек vs Человек, Человек vs ИИ, ИИ vs ИИ
"""

import pygame
import sys
import threading
import time
import os
from typing import Optional, Tuple, Dict, Any
from pathlib import Path
import numpy as np

from game_logic import GoGame
from ai.ai_agent import GoAIAgent
from config import get_config, ConfigManager

# Инициализация Pygame
pygame.init()

class GoGUI:
    """
    Графический интерфейс для игры Го
    """

    def __init__(self, config_manager: ConfigManager):
        self.config = config_manager
        self.game_config = config_manager.game
        self.gui_config = config_manager.gui

        # Игровое состояние
        self.game = GoGame(self.game_config.board_size, self.game_config.komi)
        self.ai_agent = None
        self.game_mode = 'human_vs_human'  # 'human_vs_human', 'human_vs_ai', 'ai_vs_ai'
        self.human_player = 1  # какой игрок человек в режиме human_vs_ai

        # Pygame настройки
        self.screen = pygame.display.set_mode((
            self.gui_config.window_width, 
            self.gui_config.window_height
        ))
        pygame.display.set_caption("Go Game - Advanced AI")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)

        # Вычисляем размеры доски
        self._calculate_board_layout()

        # Состояние интерфейса
        self.selected_cell = None
        self.show_legal_moves = self.gui_config.show_legal_moves
        self.show_ownership = self.gui_config.show_ownership
        self.ai_thinking = False
        self.last_move = None

        # Загружаем звуки если включены
        self.sounds = {}
        if self.gui_config.enable_sounds:
            self._load_sounds()

        # Меню состояние
        self.showing_menu = True
        self.menu_buttons = self._create_menu_buttons()

        print("GUI инициализирован")
        print(f"Размер доски: {self.game_config.board_size}x{self.game_config.board_size}")

    def _calculate_board_layout(self):
        """Вычисляет размеры и позиции элементов доски"""
        board_size = self.game_config.board_size
        margin = self.gui_config.board_margin

        # Доступное пространство для доски
        available_width = self.gui_config.window_width - 2 * margin
        available_height = self.gui_config.window_height - 2 * margin - 100  # место для UI

        # Размер клетки
        self.cell_size = min(available_width, available_height) // (board_size + 1)

        # Размеры доски
        self.board_width = self.cell_size * (board_size - 1)
        self.board_height = self.cell_size * (board_size - 1)

        # Позиция доски
        self.board_x = (self.gui_config.window_width - self.board_width) // 2
        self.board_y = margin + 50  # место для информации сверху

        # Радиус камня
        self.stone_radius = int(self.cell_size * self.gui_config.stone_radius_ratio)

    def _load_sounds(self):
        """Загружает звуковые файлы"""
        for sound_name, sound_file in self.gui_config.sound_files.items():
            if os.path.exists(sound_file):
                try:
                    self.sounds[sound_name] = pygame.mixer.Sound(sound_file)
                except pygame.error:
                    print(f"Не удалось загрузить звук: {sound_file}")

    def _create_menu_buttons(self):
        """Создает кнопки главного меню"""
        button_width = 200
        button_height = 50
        button_spacing = 20

        center_x = self.gui_config.window_width // 2
        start_y = 200

        buttons = [
            {
                'text': 'Человек vs Человек',
                'rect': pygame.Rect(center_x - button_width//2, start_y, button_width, button_height),
                'action': lambda: self._start_game('human_vs_human')
            },
            {
                'text': 'Человек vs ИИ (Черные)',
                'rect': pygame.Rect(center_x - button_width//2, start_y + (button_height + button_spacing), button_width, button_height),
                'action': lambda: self._start_game('human_vs_ai', human_player=1)
            },
            {
                'text': 'Человек vs ИИ (Белые)',
                'rect': pygame.Rect(center_x - button_width//2, start_y + 2*(button_height + button_spacing), button_width, button_height),
                'action': lambda: self._start_game('human_vs_ai', human_player=-1)
            },
            {
                'text': 'ИИ vs ИИ',
                'rect': pygame.Rect(center_x - button_width//2, start_y + 3*(button_height + button_spacing), button_width, button_height),
                'action': lambda: self._start_game('ai_vs_ai')
            },
            {
                'text': 'Загрузить ИИ модель',
                'rect': pygame.Rect(center_x - button_width//2, start_y + 4*(button_height + button_spacing), button_width, button_height),
                'action': self._load_ai_model
            },
            {
                'text': 'Выход',
                'rect': pygame.Rect(center_x - button_width//2, start_y + 5*(button_height + button_spacing), button_width, button_height),
                'action': self._quit_game
            }
        ]

        return buttons

    def _start_game(self, mode: str, human_player: int = 1):
        """Начинает новую игру"""
        self.game_mode = mode
        self.human_player = human_player
        self.game = GoGame(self.game_config.board_size, self.game_config.komi)
        self.showing_menu = False
        self.last_move = None

        print(f"Начата игра в режиме: {mode}")

        # Если нужен ИИ, проверяем что он загружен
        if mode in ['human_vs_ai', 'ai_vs_ai'] and self.ai_agent is None:
            print("ИИ не загружен, создаем новую модель...")
            self.ai_agent = GoAIAgent(config=self.config)

        # Если ИИ играет первым (черными)
        if mode == 'human_vs_ai' and human_player == -1:
            self._make_ai_move()
        elif mode == 'ai_vs_ai':
            # Запускаем ИИ vs ИИ в отдельном потоке
            threading.Thread(target=self._ai_vs_ai_game, daemon=True).start()

    def _load_ai_model(self):
        """Загружает модель ИИ"""
        # Ищем лучшую модель в директории
        models_dir = Path(self.config.training.checkpoint_dir)

        best_model_path = models_dir / "best_model.pt"
        final_model_path = models_dir / "final_model.pt"

        model_path = None
        if best_model_path.exists():
            model_path = str(best_model_path)
        elif final_model_path.exists():
            model_path = str(final_model_path)
        else:
            # Ищем любой checkpoint
            checkpoints = list(models_dir.glob("checkpoint_*.pt"))
            if checkpoints:
                model_path = str(sorted(checkpoints)[-1])

        if model_path:
            try:
                self.ai_agent = GoAIAgent(config=self.config)
                print(f"ИИ модель загружена: {model_path}")
            except Exception as e:
                print(f"Ошибка загрузки модели: {e}")
                self.ai_agent = GoAIAgent(config=self.config)
                print("Создана новая модель")
        else:
            print("Модели не найдены, создаем новую")
            self.ai_agent = GoAIAgent(
                board_size=self.game_config.board_size,
                model_size=self.config.model.model_size
            )

    def _quit_game(self):
        """Выходит из игры"""
        pygame.quit()
        sys.exit()

    def _make_ai_move(self):
        """Делает ход ИИ в отдельном потоке"""
        if self.ai_agent and not self.game.game_ended:
            self.ai_thinking = True
            threading.Thread(target=self._ai_move_thread, daemon=True).start()

    def _ai_move_thread(self):
        """Поток для хода ИИ"""
        try:
            move = self.ai_agent.select_move(
                self.game, 
                num_simulations=self.config.mcts.simulations
            )

            if move == (-1, -1):
                self.game.pass_move()
                self._play_sound('stone_place')
            else:
                success = self.game.make_move(move[0], move[1])
                if success:
                    self.last_move = move
                    self._play_sound('stone_place')

        except Exception as e:
            print(f"Ошибка хода ИИ: {e}")
        finally:
            self.ai_thinking = False

    def _ai_vs_ai_game(self):
        """Игра ИИ против ИИ"""
        while not self.game.game_ended and self.game_mode == 'ai_vs_ai':
            self._make_ai_move()
            # Ждем завершения хода
            while self.ai_thinking:
                time.sleep(0.1)
            time.sleep(0.5)  # пауза между ходами для наблюдения

    def _play_sound(self, sound_name: str):
        """Воспроизводит звук"""
        if sound_name in self.sounds:
            self.sounds[sound_name].play()

    def _get_board_coordinates(self, pos: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """Конвертирует позицию мыши в координаты доски"""
        mouse_x, mouse_y = pos

        # Проверяем что клик в области доски
        if (mouse_x < self.board_x or mouse_x > self.board_x + self.board_width or
            mouse_y < self.board_y or mouse_y > self.board_y + self.board_height):
            return None

        # Вычисляем координаты доски
        x = round((mouse_x - self.board_x) / self.cell_size)
        y = round((mouse_y - self.board_y) / self.cell_size)

        # Проверяем границы
        if 0 <= x < self.game_config.board_size and 0 <= y < self.game_config.board_size:
            return (x, y)

        return None

    def _handle_board_click(self, pos: Tuple[int, int]):
        """Обрабатывает клик по доске"""
        coords = self._get_board_coordinates(pos)
        if not coords:
            return

        x, y = coords

        # Проверяем можем ли мы делать ход
        if self.game.game_ended or self.ai_thinking:
            return

        # В режиме human vs ai проверяем что сейчас ход человека
        if (self.game_mode == 'human_vs_ai' and 
            self.game.current_player != self.human_player):
            return

        # В режиме ai vs ai не принимаем клики
        if self.game_mode == 'ai_vs_ai':
            return

        # Делаем ход
        if self.game.is_valid_move(x, y, self.game.current_player):
            success = self.game.make_move(x, y)
            if success:
                self.last_move = (x, y)
                self._play_sound('stone_place')

                # Если режим human vs ai, делаем ход ИИ
                if self.game_mode == 'human_vs_ai' and not self.game.game_ended:
                    self._make_ai_move()

    def _handle_key_press(self, key):
        """Обрабатывает нажатия клавиш"""
        if key == pygame.K_ESCAPE:
            if self.showing_menu:
                self._quit_game()
            else:
                self.showing_menu = True

        elif key == pygame.K_p:
            # Pass move
            if not self.game.game_ended and not self.ai_thinking:
                if (self.game_mode == 'human_vs_human' or
                    (self.game_mode == 'human_vs_ai' and 
                     self.game.current_player == self.human_player)):
                    self.game.pass_move()
                    self._play_sound('stone_place')

                    if self.game_mode == 'human_vs_ai' and not self.game.game_ended:
                        self._make_ai_move()

        elif key == pygame.K_l:
            # Toggle legal moves display
            self.show_legal_moves = not self.show_legal_moves

        elif key == pygame.K_o:
            # Toggle ownership display
            self.show_ownership = not self.show_ownership

        elif key == pygame.K_n:
            # New game
            if not self.showing_menu:
                self._start_game(self.game_mode, self.human_player)

    def _draw_menu(self):
        """Рисует главное меню"""
        self.screen.fill(self.gui_config.colors['background'])

        # Заголовок
        title = self.font.render("Go Game - Advanced AI", True, self.gui_config.colors['text'])
        title_rect = title.get_rect(center=(self.gui_config.window_width//2, 100))
        self.screen.blit(title, title_rect)

        # Кнопки
        for button in self.menu_buttons:
            color = (200, 200, 200) if button['rect'].collidepoint(pygame.mouse.get_pos()) else (170, 170, 170)
            pygame.draw.rect(self.screen, color, button['rect'])
            pygame.draw.rect(self.screen, (100, 100, 100), button['rect'], 2)

            text = self.small_font.render(button['text'], True, self.gui_config.colors['text'])
            text_rect = text.get_rect(center=button['rect'].center)
            self.screen.blit(text, text_rect)

        # Информация о загруженной модели
        if self.ai_agent:
            info_text = "ИИ модель: Загружена"
            color = (0, 150, 0)
        else:
            info_text = "ИИ модель: Не загружена"
            color = (150, 0, 0)

        info_surface = self.small_font.render(info_text, True, color)
        self.screen.blit(info_surface, (20, self.gui_config.window_height - 30))

    def _draw_board(self):
        """Рисует игровую доску"""
        # Фон
        self.screen.fill(self.gui_config.colors['background'])

        # Линии доски
        for i in range(self.game_config.board_size):
            # Горизонтальные линии
            start_x = self.board_x
            end_x = self.board_x + self.board_width
            y = self.board_y + i * self.cell_size
            pygame.draw.line(self.screen, self.gui_config.colors['board_lines'], 
                           (start_x, y), (end_x, y), 2)

            # Вертикальные линии
            x = self.board_x + i * self.cell_size
            start_y = self.board_y
            end_y = self.board_y + self.board_height
            pygame.draw.line(self.screen, self.gui_config.colors['board_lines'],
                           (x, start_y), (x, end_y), 2)

        # Звездные точки
        self._draw_star_points()

        # Камни
        self._draw_stones()

        # Подсветка последнего хода
        if self.last_move and self.gui_config.show_last_move:
            self._draw_last_move_highlight()

        # Легальные ходы
        if self.show_legal_moves and not self.game.game_ended:
            self._draw_legal_moves()

        # Ownership overlay
        if self.show_ownership and self.ai_agent:
            self._draw_ownership()

    def _draw_star_points(self):
        """Рисует звездные точки на доске"""
        star_points = []
        size = self.game_config.board_size

        if size == 19:
            star_points = [(3, 3), (3, 9), (3, 15), (9, 3), (9, 9), (9, 15), (15, 3), (15, 9), (15, 15)]
        elif size == 13:
            star_points = [(3, 3), (3, 9), (6, 6), (9, 3), (9, 9)]
        elif size == 9:
            star_points = [(2, 2), (2, 6), (4, 4), (6, 2), (6, 6)]

        for x, y in star_points:
            screen_x = self.board_x + x * self.cell_size
            screen_y = self.board_y + y * self.cell_size
            pygame.draw.circle(self.screen, self.gui_config.colors['star_points'], 
                             (screen_x, screen_y), 4)

    def _draw_stones(self):
        """Рисует камни на доске"""
        for x in range(self.game_config.board_size):
            for y in range(self.game_config.board_size):
                stone = self.game.board[x, y]
                if stone != 0:
                    screen_x = self.board_x + x * self.cell_size
                    screen_y = self.board_y + y * self.cell_size

                    color = (self.gui_config.colors['black_stone'] if stone == 1 
                            else self.gui_config.colors['white_stone'])

                    pygame.draw.circle(self.screen, color, 
                                     (screen_x, screen_y), self.stone_radius)
                    pygame.draw.circle(self.screen, (0, 0, 0), 
                                     (screen_x, screen_y), self.stone_radius, 2)

    def _draw_last_move_highlight(self):
        """Рисует подсветку последнего хода"""
        if self.last_move:
            x, y = self.last_move
            screen_x = self.board_x + x * self.cell_size
            screen_y = self.board_y + y * self.cell_size

            pygame.draw.circle(self.screen, self.gui_config.colors['last_move'],
                             (screen_x, screen_y), self.stone_radius + 5, 3)

    def _draw_legal_moves(self):
        """Рисует легальные ходы"""
        legal_moves = self.game.get_legal_moves()

        for move in legal_moves:
            if move == (-1, -1):  # skip pass move
                continue

            x, y = move
            screen_x = self.board_x + x * self.cell_size
            screen_y = self.board_y + y * self.cell_size

            # Полупрозрачный круг
            s = pygame.Surface((self.stone_radius * 2, self.stone_radius * 2))
            s.set_alpha(50)
            s.fill(self.gui_config.colors['legal_moves'][:3])

            self.screen.blit(s, (screen_x - self.stone_radius, 
                               screen_y - self.stone_radius))

    def _draw_ownership(self):
        """Рисует ownership prediction"""
        try:
            evaluation = self.ai_agent.evaluate_position(self.game)
            if 'ownership' in evaluation:
                ownership = evaluation['ownership']

                for x in range(self.game_config.board_size):
                    for y in range(self.game_config.board_size):
                        if self.game.board[x, y] == 0:  # только пустые клетки
                            value = ownership[x, y]

                            screen_x = self.board_x + x * self.cell_size
                            screen_y = self.board_y + y * self.cell_size

                            # Цвет зависит от ownership
                            if value > 0.1:
                                color = (0, 0, 0, int(min(255, value * 255)))  # черный
                            elif value < -0.1:
                                color = (255, 255, 255, int(min(255, abs(value) * 255)))  # белый
                            else:
                                continue

                            # Рисуем полупрозрачный квадрат
                            s = pygame.Surface((self.cell_size//2, self.cell_size//2))
                            s.set_alpha(color[3])
                            s.fill(color[:3])

                            self.screen.blit(s, (screen_x - self.cell_size//4, 
                                               screen_y - self.cell_size//4))
        except Exception as e:
            print(f"Ошибка отображения ownership: {e}")

    def _draw_info(self):
        """Рисует информационную панель"""
        # Текущий игрок
        current_player_text = "Черные" if self.game.current_player == 1 else "Белые"
        if self.ai_thinking:
            current_player_text += " (ИИ думает...)"

        info_text = self.font.render(f"Ход: {current_player_text}", True, 
                                   self.gui_config.colors['text'])
        self.screen.blit(info_text, (20, 20))

        # Количество ходов
        moves_text = self.small_font.render(f"Ходов: {len(self.game.move_history)}", 
                                          True, self.gui_config.colors['text'])
        self.screen.blit(moves_text, (20, 50))

        # Захваченные камни
        captured_text = self.small_font.render(
            f"Захвачено - Черные: {self.game.captured_stones[1]}, "
            f"Белые: {self.game.captured_stones[-1]}", 
            True, self.gui_config.colors['text']
        )
        self.screen.blit(captured_text, (200, 50))

        # Конец игры
        if self.game.game_ended:
            winner = self.game.get_winner()
            black_score, white_score = self.game.calculate_score()

            winner_text = {1: "Черные", -1: "Белые", 0: "Ничья", None: "Неопределен"}[winner]

            result_text = self.font.render(
                f"Игра окончена! Победитель: {winner_text}", 
                True, (255, 0, 0)
            )
            self.screen.blit(result_text, (20, self.gui_config.window_height - 80))

            score_text = self.small_font.render(
                f"Очки - Черные: {black_score:.1f}, Белые: {white_score:.1f}",
                True, self.gui_config.colors['text']
            )
            self.screen.blit(score_text, (20, self.gui_config.window_height - 55))

        # Управление
        controls = [
            "ESC - Меню",
            "P - Пас", 
            "L - Легальные ходы",
            "O - Ownership",
            "N - Новая игра"
        ]

        for i, control in enumerate(controls):
            control_text = self.small_font.render(control, True, 
                                                self.gui_config.colors['text'])
            self.screen.blit(control_text, (self.gui_config.window_width - 200, 20 + i * 18))

    def run(self):
        """Главный игровой цикл"""
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    self._handle_key_press(event.key)

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # левая кнопка мыши
                        if self.showing_menu:
                            # Обработка кликов по меню
                            for button in self.menu_buttons:
                                if button['rect'].collidepoint(event.pos):
                                    button['action']()
                        else:
                            # Обработка кликов по доске
                            self._handle_board_click(event.pos)

            # Отрисовка
            if self.showing_menu:
                self._draw_menu()
            else:
                self._draw_board()
                self._draw_info()

            pygame.display.flip()
            self.clock.tick(60)  # 60 FPS

        pygame.quit()

def main():
    """Главная функция"""
    print("Запуск игры Го с продвинутым ИИ...")

    # Создаем конфигурацию
    config = get_config('default', 19)

    # Проверяем аргументы командной строки
    if len(sys.argv) > 1:
        if sys.argv[1] == '--fast':
            config = get_config('fast_training', 9)
        elif sys.argv[1] == '--small':
            config = get_config('lightweight', 13)
        elif sys.argv[1] == '--mobile':
            config = get_config('mobile', 9)

    config.print_summary()

    # Создаем и запускаем GUI
    try:
        gui = GoGUI(config)
        gui.run()
    except Exception as e:
        print(f"Ошибка запуска GUI: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
