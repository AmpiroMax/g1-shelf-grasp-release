# Воспроизведение

## Среда PPO и исполнение хватов

Используйте Linux с NVIDIA GPU и окружением Isaac Sim 5.1 и Isaac Lab. Код ожидает установленный `rsl_rl` и репозиторий Unitree с USD робота G1. Задайте путь к нему через `UNITREE_SIM_ROOT`. Выберите одну физическую карту через `CUDA_VISIBLE_DEVICES`. На Боре используется только физическая GPU 1 с UUID `GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c`.

Файлы RoboBenchMart можно подготовить в отдельном каталоге. При наличии `catalog.json` код сцен берёт нужные USD из этого каталога без импорта RoboBenchMart. Экспортёр копирует слои и зависимости, на которые ссылаются сцены, сохраняет SHA-256 и повторно разрешает зависимости в новой копии. Он использует OpenUSD из окружения Isaac.

```sh
python assets/prepare_robobench.py \
  --source /path/to/authorized/RoboBenchMart \
  --output assets/local/robobench \
  --manifest ppo/runtime/scenes/barilla/scene.json \
  --manifest ppo/runtime/scenes/milk/scene.json \
  --manifest ppo/runtime/scenes/havregryn/scene.json \
  --manifest ppo/runtime/scenes/oreo/scene.json \
  --manifest ppo/runtime/scenes/nutella/scene.json
export RBM_ROOT="$PWD/assets/local/robobench"
```

Запуски трёхсоседней ветки описаны в `ppo/runtime/plan.json`. Для Barilla, молока, HavreGryn и Oreo в `ppo/` есть отдельные входные скрипты. Для веток с переносом требуется проверенный `ppo/runtime/parents/barilla_2500.pt`; Barilla стартует со случайных весов. Ветка Oreo в этой серии дала 0/55. Исправленная двухфазная ветка использует собственную очередь и веса Barilla с индекса 1000.

Метрики промежуточного чекпоинта воспроизводятся на 11 позах корпуса и 5 стартах руки на позу. Оценка сохраняет SHA-256 весов и счётчики R, G, L, hold10 и удержания без нарушений допуска соседей.

## SFT

Распакуйте требуемые шарды из `dataset/shards`. Тренеры принимают пути к исходным весам и установкам моделей. Варианты `crowded`, `loose` и `single` содержат по 3 000 эпизодов, `crowded_single` — 6 000, `mix` — 9 000.

- `sft/train_smolvla.py --help` — 30 000 шагов, батч 32, BF16, проверка SHA-256 манифеста и наличия файлов.
- `sft/build_groot_view.py --help` — представление LeRobot с правой наручной камерой в профиле `right_wrist_ccw90_letterbox_v1`.
- `sft/train_groot.py --help` — статистика на выбранной выборке, 12 000 обновлений, Adafactor и BF16. Нужны GR00T и его исходные веса, а для локальной загрузки Qwen можно указать `--qwen`.
- `sft/train_octo.py --help` — тот же набор кадров, статистика только по обучающей выборке, 12 000 обновлений из микробатчей по 4 и накопление градиента на 8 микробатчах. Нужен экспорт инициализации Octo G1 с `g1_init_params.npz`, тестовым батчем и сохранённым эталонным выходом, а также представление с `meta/stats.json` и отдельный Python с зависимостями декодера кадров.

## Модели позы хвата

`grasp/evaluate_proposals.py` принимает один набор предсказаний на попытку от DexGraspNet 2.0, GraspTTA или ISAGrasp, облака точек в той же системе координат и сохранённые состояния начала попыток. Для каждого стартового состояния фактическая поза кисти и траектория проверяются в физике. `grasp/dex_arm.py` переносит пальцы на Inspire, подводит кисть с дифференциальным IK, смыкает пальцы, поднимает кисть на 6,5 см и отводит её на 22 см. Флаг `--closure near` опробует раннее смыкание при сближении пальца с целью до 2 см. `--closure fixed` использует запланированный такт начала смыкания.

Кэш предсказаний, сцена и чекпоинт среды задаются аргументами оценивающего скрипта. В `sources.json` перечислены попытки. Файлы `proposals/<product>_<lane>.npz` содержат `rot`, `trans` и `joints`, а `clouds/<product>_<lane>.npz` содержит `origin` для переноса предсказания в сцену.
