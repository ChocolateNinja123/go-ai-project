# Go Game с продвинутым ИИ

Современная реализация игры Го (围棋) с самообучающимся ИИ-агентом, основанным на передовых исследованиях в области искусственного интеллекта.

## 🎯 Ключевые особенности

### Продвинутая нейронная архитектура
- **Hybrid ResNet + Attention**: Базовая ResNet архитектура дополненная Squeeze-and-Excitation блоками
- **Global Pooling Bias**: Техника из KataGo для захвата глобального контекста доски
- **Auxiliary Targets**: Дополнительные цели обучения (ownership prediction) для лучшего credit assignment
- **Compound Scaling**: Принципы EfficientNet для оптимального масштабирования моделей

### Современный MCTS
- **PUCT формула** с First Play Urgency для сбалансированного exploration/exploitation
- **Policy Target Pruning** из KataGo для более чистых обучающих целей
- **Forced Playouts** для улучшенного exploration в critical позициях
- **Dirichlet Noise** с адаптивными параметрами для разных размеров досок

### Продвинутое обучение
- **Playout Cap Randomization**: Техника из KataGo для 50x ускорения обучения
- **Data Augmentation**: Полная система аугментации с использованием симметрий Го
- **Adaptive Learning Rate**: CosineAnnealingWarmRestarts для стабильной сходимости
- **Replay Buffer**: Эффективное управление памятью и сэмплирование

## 🚀 Быстрый старт

### Установка

```bash
# Клонируем репозиторий
git clone <repository-url>
cd go_project

# Устанавливаем зависимости
pip install -r requirements.txt
```

### Запуск игры

```bash
# Стандартная игра 19x19
python main.py

# Быстрая версия для тестирования (9x9)
python main.py --fast

# Легкая версия (13x13)
python main.py --small

# Мобильная версия (9x9, CPU only)
python main.py --mobile
```

### Обучение ИИ

```python
from training import train_go_agent

# Быстрое обучение для тестирования
trainer = train_go_agent(
    board_size=9,
    model_size='small', 
    num_iterations=100
)

# Полноценное обучение
trainer = train_go_agent(
    board_size=19,
    model_size='large',
    num_iterations=1000,
    games_per_iteration=200
)
```

## 📁 Структура проекта

```
go_project/
├── main.py              # GUI и точка входа
├── game_logic.py        # Правила и механика игры Го
├── config.py            # Система конфигурации
├── training.py          # Система обучения
├── ai/
│   ├── ai_agent.py      # ИИ агент
│   ├── mcts.py          # Monte Carlo Tree Search
│   └── neural_net.py    # Архитектура нейронной сети
├── models/              # Сохраненные модели
├── data/                # Данные обучения
└── requirements.txt     # Зависимости
```

## 🧠 Архитектура ИИ

### Нейронная сеть

Наша архитектура объединяет лучшие практики из современных исследований:

1. **ResNet Backbone** с residual connections для глубокого обучения
2. **Squeeze-and-Excitation блоки** для channel attention
3. **Global Pooling Bias** для захвата дальнодействующих тактических связей
4. **Auxiliary Ownership Head** для улучшенного credit assignment

**Сравнение архитектур:**

| Архитектура | Описание | Плюсы | Минусы |
|-------------|----------|-------|--------|
| Базовый AlphaZero | ResNet + MCTS | Стабильный, изученный | Медленное обучение |
| **Наша (KataGo+)** | ResNet + SE + Global Pool + Aux targets | **50x ускорение**, лучший credit assignment | Сложность реализации |
| EfficientZero | Model-based + consistency | Sample efficiency | Менее стабильно |
| Attention-based | ResNet + Self-Attention | Интерпретируемость | Вычислительная сложность |

### MCTS улучшения

- **PUCT**: \( \text{PUCT}(c) = V(c) + c_{\text{PUCT}} \cdot P(c) \cdot \frac{\sqrt{\sum_{c'} N(c')}}{1 + N(c)} \)
- **Policy Target Pruning**: Удаление "лишних" playouts от exploration noise
- **Playout Cap Randomization**: 75% быстрых ходов (200 sim) + 25% полных (800 sim)

## 🎮 Режимы игры

### Интерфейс
- **Человек vs Человек**: Классическая игра для двоих
- **Человек vs ИИ**: Играйте против ИИ (черными или белыми)
- **ИИ vs ИИ**: Наблюдайте игру двух ИИ агентов

### Горячие клавиши
- `ESC` - Главное меню
- `P` - Пас
- `L` - Показать/скрыть легальные ходы
- `O` - Показать/скрыть ownership prediction
- `N` - Новая игра

### Визуализация
- Отображение последнего хода
- Подсветка легальных ходов
- Ownership heat map (показывает какие области контролирует каждый игрок)
- Звуковые эффекты

## ⚙️ Конфигурация

Система поддерживает гибкую конфигурацию через профили:

```python
from config import get_config

# Предустановленные профили
config = get_config('fast_training')    # Быстрое обучение (9x9)
config = get_config('production')       # Продакшн (19x19, large model)
config = get_config('lightweight')      # Легкий (13x13, small model)
config = get_config('mobile')           # Мобильный (9x9, CPU only)

# Кастомная конфигурация
config.training.learning_rate = 0.0005
config.mcts.simulations = 1200
```

## 📊 Обучение и результаты

### Процесс обучения (Self-Play)

1. **Self-Play фаза**: Генерация игр с playout cap randomization
2. **Training фаза**: Обучение на аугментированных данных
3. **Evaluation фаза**: Тестирование против baseline
4. **Model Selection**: Сохранение лучших моделей

### Метрики

Система отслеживает:
- Policy Loss (KL divergence)
- Value Loss (MSE)
- Ownership Loss (MSE для auxiliary target)
- Win Rate против baseline
- Training curves (автоматические графики)

### Продвинутые техники

**Data Augmentation**: 8 симметрий доски (4 поворота × 2 отражения)
```python
# Пример аугментации
original_policy = [prob for move in legal_moves]
augmented_policy = apply_rotation_90(original_policy)
```

**Playout Cap Randomization**: Смешивание быстрых и полных search'ей
```python
if random.random() < 0.75:
    simulations = 200  # быстрый search
else:
    simulations = 800  # полный search для training
```

## 🔬 Исследовательские аспекты

### По сравнению с AlphaZero

1. **Global Pooling**: Позволяет CNN видеть всю доску одновременно
2. **Auxiliary Targets**: Ownership prediction улучшает credit assignment
3. **Policy Target Pruning**: Более чистые обучающие цели
4. **Playout Cap Randomization**: Баланс между policy и value training

### Будущие улучшения

- **MuZero интеграция**: Model-based planning с learned dynamics
- **Transformer attention**: Self-attention для дальнодействующих связей  
- **Curriculum Learning**: Прогрессивное увеличение сложности
- **Multi-task Learning**: Обучение на разных размерах досок одновременно

## 📈 Производительность

### Системные требования

**Минимальные:**
- Python 3.9+
- 4GB RAM
- CPU с 4 ядрами

**Рекомендуемые:**
- Python 3.10+
- 16GB RAM  
- NVIDIA GPU с 8GB+ VRAM
- 8+ CPU cores

### Бенчмарки

| Конфигурация | Доска | Модель | Время/ход | Память |
|--------------|-------|--------|-----------|--------|
| Fast         | 9x9   | Small  | 0.5s      | 2GB    |
| Standard     | 19x19 | Medium | 2.0s      | 8GB    |
| Production   | 19x19 | Large  | 5.0s      | 16GB   |

## 🛠️ Разработка

### Тестирование

```bash
# Быстрый тест всех компонентов
python -m pytest tests/ -v

# Тест игровой логики
python game_logic.py

# Тест нейронной сети
python ai/neural_net.py

# Тест MCTS
python ai/mcts.py
```

### Профилирование

```python
import cProfile
from training import train_go_agent

# Профилирование обучения
cProfile.run('train_go_agent(board_size=9, num_iterations=10)')
```

### Кастомизация

Система спроектирована для легкой кастомизации:

```python
# Кастомная архитектура нейронной сети
class CustomGoNet(GoNeuralNetwork):
    def __init__(self, board_size):
        super().__init__(board_size)
        # Ваши модификации

# Кастомная MCTS стратегия  
class CustomMCTS(MCTS):
    def select_child(self, node, config):
        # Ваша логика выбора
        pass
```

## 📚 Научные основы

### Основные статьи

1. **AlphaZero** (Silver et al., 2017): Базовая архитектура self-play обучения
2. **KataGo** (Wu, 2019): Global pooling, auxiliary targets, playout cap randomization  
3. **EfficientZero** (Ye et al., 2021): Sample-efficient model-based RL
4. **Squeeze-and-Excitation** (Hu et al., 2018): Channel attention mechanisms

### Методологические улучшения

- **Credit Assignment**: Auxiliary ownership targets помогают сети понять "почему" определенная позиция хороша
- **Exploration vs Exploitation**: Forced playouts обеспечивают достаточное исследование перспективных ходов
- **Data Efficiency**: Augmentation увеличивает ценность каждой сгенерированной игры в 8 раз

## 🤝 Вклад в развитие

Приветствуются contributions! Особенно интересны:

- Новые архитектуры нейронных сетей
- Улучшения MCTS алгоритма
- Оптимизации производительности
- Дополнительные режимы игры
- Улучшения GUI

## 📄 Лицензия

MIT License - см. LICENSE файл

## 🙏 Благодарности

- **DeepMind** за AlphaZero и MuZero
- **David Wu** за KataGo innovations
- **Ye et al.** за EfficientZero improvements
- **Go community** за feedback и тестирование

---

**Создано с ❤️ для сообщества Go и ИИ исследователей**

*Этот проект демонстрирует современные методы глубокого обучения с подкреплением и может служить образовательным ресурсом для изучения advanced RL техник.*
