
"""
Конфигурационный файл для проекта игры Го
Централизованное управление всеми параметрами
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List

@dataclass
class GameConfig:
    """Конфигурация игры"""
    board_size: int = 19
    komi: float = 7.5
    time_limit: Optional[float] = None  # секунды на игру (None = без лимита)

@dataclass 
class ModelConfig:
    """Конфигурация модели"""
    # Архитектура
    model_size: str = 'medium'  # 'small', 'medium', 'large'
    input_planes: int = 17
    use_auxiliary_targets: bool = True
    use_squeeze_excitation: bool = True
    use_global_pooling: bool = True

    # Размеры для разных конфигураций
    size_configs: Dict[str, Dict[str, int]] = field(default_factory=lambda: {
        'small': {
            'channels': 128,
            'blocks': 10,
            'input_planes': 11
        },
        'medium': {
            'channels': 256, 
            'blocks': 20,
            'input_planes': 17
        },
        'large': {
            'channels': 384,
            'blocks': 30, 
            'input_planes': 23
        }
    })

@dataclass
class MCTSConfig:
    """Конфигурация MCTS"""
    # Основные параметры
    input_planes: int = 17
    simulations: int = 800
    c_puct: float = 1.1
    c_fpu: float = 0.2

    # Dirichlet noise
    dirichlet_alpha: float = 0.03  # для 19x19, адаптируется автоматически
    dirichlet_epsilon: float = 0.25

    # Forced playouts (KataGo)
    forced_playouts_k: float = 2.0

    # Температура
    temperature_schedule: Dict[str, float] = field(default_factory=lambda: {
        'opening': 1.0,    # первые 30 ходов
        'midgame': 0.5,    # 30-150 ходов
        'endgame': 0.1     # >150 ходов
    })

    # Адаптация к размеру доски
    board_size_adaptations: Dict[int, Dict[str, float]] = field(default_factory=lambda: {
        9: {'dirichlet_alpha': 0.15, 'c_puct': 1.0, 'simulations': 400},
        13: {'dirichlet_alpha': 0.08, 'c_puct': 1.1, 'simulations': 600}, 
        19: {'dirichlet_alpha': 0.03, 'c_puct': 1.1, 'simulations': 800}
    })

@dataclass
class TrainingConfig:
    """Конфигурация обучения"""
    # Self-play
    games_per_iteration: int = 100
    playout_cap_randomization: bool = True
    fast_play_ratio: float = 0.75
    mcts_simulations_fast: int = 200

    # Обучение
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    training_steps_per_iteration: int = 1000

    # Оптимизация
    optimizer: str = 'adamw'
    scheduler: str = 'cosine_annealing'
    gradient_clip_norm: float = 1.0

    # Data augmentation
    augment_data: bool = True
    augmentation_probability: float = 0.8

    # Auxiliary targets
    use_ownership_target: bool = True
    ownership_weight: float = 1.0

    # Replay buffer
    buffer_size: int = 100000
    min_buffer_size: int = 10000

    # Evaluation
    eval_games: int = 20
    eval_interval: int = 5
    eval_simulations: int = 400

    # Сохранение
    save_interval: int = 10
    save_best_model: bool = True
    checkpoint_dir: str = './models'

    # Адаптивные параметры по размеру доски
    board_size_scaling: Dict[int, Dict[str, Any]] = field(default_factory=lambda: {
        9: {
            'games_per_iteration': 50,
            'mcts_simulations_fast': 100,
            'buffer_size': 50000,
            'training_steps_per_iteration': 500
        },
        13: {
            'games_per_iteration': 75, 
            'mcts_simulations_fast': 150,
            'buffer_size': 75000,
            'training_steps_per_iteration': 750
        },
        19: {
            'games_per_iteration': 100,
            'mcts_simulations_fast': 200, 
            'buffer_size': 100000,
            'training_steps_per_iteration': 1000
        }
    })

@dataclass
class GUIConfig:
    """Конфигурация графического интерфейса"""
    # Размеры окна
    window_width: int = 800
    window_height: int = 900

    # Размеры доски
    board_margin: int = 50
    stone_radius_ratio: float = 0.45  # относительно size клетки

    # Цвета
    colors: Dict[str, tuple] = field(default_factory=lambda: {
        'background': (245, 245, 220),  # beige
        'board_lines': (139, 69, 19),   # saddle brown
        'black_stone': (30, 30, 30),
        'white_stone': (245, 245, 245),
        'star_points': (100, 100, 100),
        'last_move': (255, 0, 0),       # red highlight
        'legal_moves': (0, 255, 0, 50), # semi-transparent green
        'text': (0, 0, 0)
    })

    # Настройки отображения
    show_coordinates: bool = True
    show_last_move: bool = True
    show_legal_moves: bool = False
    show_ownership: bool = False  # показывать ownership prediction

    # Звуки
    enable_sounds: bool = True
    sound_files: Dict[str, str] = field(default_factory=lambda: {
        'stone_place': 'sounds/stone_place.wav',
        'stone_capture': 'sounds/stone_capture.wav',
        'game_end': 'sounds/game_end.wav'
    })

@dataclass
class SystemConfig:
    """Системная конфигурация"""
    # Устройство вычислений
    device: str = 'auto'  # 'auto', 'cpu', 'cuda'

    # Многопоточность
    num_workers: int = 4
    use_multiprocessing: bool = True

    # Память
    pin_memory: bool = True
    max_memory_gb: Optional[float] = None

    # Логирование
    log_level: str = 'INFO'
    log_file: Optional[str] = 'go_training.log'

    # Воспроизводимость
    random_seed: Optional[int] = 42
    deterministic: bool = False

class ConfigManager:
    """
    Менеджер конфигураций с поддержкой профилей
    """

    def __init__(self):
        self.game = GameConfig()
        self.model = ModelConfig()
        self.mcts = MCTSConfig()
        self.training = TrainingConfig()
        self.gui = GUIConfig()
        self.system = SystemConfig()

    def adapt_to_board_size(self, board_size: int):
        """Адаптирует конфигурации к размеру доски"""
        # Адаптируем MCTS
        if board_size in self.mcts.board_size_adaptations:
            adaptations = self.mcts.board_size_adaptations[board_size]
            for key, value in adaptations.items():
                setattr(self.mcts, key, value)

        # Адаптируем обучение
        if board_size in self.training.board_size_scaling:
            adaptations = self.training.board_size_scaling[board_size]
            for key, value in adaptations.items():
                setattr(self.training, key, value)

        # Обновляем игровую конфигурацию
        self.game.board_size = board_size

        # Адаптируем komi для маленьких досок
        if board_size == 9:
            self.game.komi = 5.5
        elif board_size == 13:
            self.game.komi = 6.5
        else:
            self.game.komi = 7.5

    def create_profile(self, profile_name: str) -> 'ConfigManager':
        """Создает предустановленный профиль конфигурации"""
        config = ConfigManager()

        if profile_name == 'fast_training':
            # Быстрое обучение для тестирования
            config.game.board_size = 9
            config.model.model_size = 'small'
            config.mcts.simulations = 200
            config.training.games_per_iteration = 20
            config.training.training_steps_per_iteration = 200
            config.training.eval_games = 10
            config.training.eval_interval = 2

        elif profile_name == 'production':
            # Продакшн конфигурация для серьезного обучения
            config.game.board_size = 19
            config.model.model_size = 'large'
            config.mcts.simulations = 1200
            config.training.games_per_iteration = 200
            config.training.training_steps_per_iteration = 2000
            config.training.eval_games = 50
            config.training.buffer_size = 200000

        elif profile_name == 'lightweight':
            # Легкая конфигурация для слабых машин
            config.game.board_size = 13
            config.model.model_size = 'small'
            config.mcts.simulations = 400
            config.training.games_per_iteration = 50
            config.training.batch_size = 16
            config.system.num_workers = 2

        elif profile_name == 'mobile':
            # Конфигурация для мобильных устройств
            config.game.board_size = 9
            config.model.model_size = 'small'
            config.model.use_auxiliary_targets = False
            config.mcts.simulations = 200
            config.system.device = 'cpu'
            config.system.num_workers = 1

        config.adapt_to_board_size(config.game.board_size)
        return config

    def save_to_file(self, filename: str):
        """Сохраняет конфигурацию в JSON файл"""
        import json
        from dataclasses import asdict

        config_dict = {
            'game': asdict(self.game),
            'model': asdict(self.model),
            'mcts': asdict(self.mcts),
            'training': asdict(self.training),
            'gui': asdict(self.gui),
            'system': asdict(self.system)
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

        print(f"Конфигурация сохранена в {filename}")

    def load_from_file(self, filename: str):
        """Загружает конфигурацию из JSON файла"""
        import json

        with open(filename, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)

        # Обновляем конфигурации
        for section_name, section_data in config_dict.items():
            if hasattr(self, section_name):
                section = getattr(self, section_name)
                for key, value in section_data.items():
                    if hasattr(section, key):
                        setattr(section, key, value)

        print(f"Конфигурация загружена из {filename}")

    def print_summary(self):
        """Выводит краткую сводку конфигурации"""
        print("Текущая конфигурация:")
        print(f"  Размер доски: {self.game.board_size}x{self.game.board_size}")
        print(f"  Размер модели: {self.model.model_size}")
        print(f"  MCTS симуляции: {self.mcts.simulations}")
        print(f"  Batch size: {self.training.batch_size}")
        print(f"  Learning rate: {self.training.learning_rate}")
        print(f"  Устройство: {self.system.device}")
        print(f"  Воркеры: {self.system.num_workers}")

# Предустановленные конфигурации
def get_config(profile: str = 'default', board_size: int = 19) -> ConfigManager:
    """
    Получает конфигурацию по профилю

    Args:
        profile: профиль конфигурации
        board_size: размер доски (переопределяет профиль)

    Returns:
        Настроенный ConfigManager
    """
    if profile == 'default':
        config = ConfigManager()
        config.adapt_to_board_size(board_size)
    else:
        config = ConfigManager().create_profile(profile)
        if board_size != config.game.board_size:
            config.adapt_to_board_size(board_size)

    return config

# Глобальная конфигурация по умолчанию
DEFAULT_CONFIG = get_config('default', 19)

if __name__ == "__main__":
    # Тестирование конфигурации
    print("Тестирование системы конфигурации...")

    # Создаем разные профили
    profiles = ['fast_training', 'production', 'lightweight', 'mobile']

    for profile in profiles:
        print(f"\n=== Профиль: {profile} ===")
        config = ConfigManager().create_profile(profile)
        config.print_summary()

    # Тестируем сохранение/загрузку
    test_config = get_config('fast_training')
    test_config.save_to_file('test_config.json')

    loaded_config = ConfigManager()
    loaded_config.load_from_file('test_config.json')

    # Удаляем тестовый файл
    os.remove('test_config.json')

    print("\n✅ Система конфигурации работает корректно")
