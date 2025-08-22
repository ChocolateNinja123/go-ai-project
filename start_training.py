# start_training.py (ФИНАЛЬНАЯ ВЕРСИЯ)
from training import train_go_agent
from config import get_config, ConfigManager # Добавляем ConfigManager

if __name__ == "__main__":
    print("🚀 Запускаем быстрый тестовый цикл обучения...")

    # Загружаем профиль конфигурации для быстрого обучения
    fast_config: ConfigManager = get_config('fast_training')

    # Создаем и запускаем тренер
    trainer = train_go_agent(
        config=fast_config, # Передаем весь объект конфига
        num_iterations=5,   # Количество циклов
        games_per_iteration=10,
        training_steps_per_iteration=50
    )

    print("✅ Тестовое обучение завершено!")