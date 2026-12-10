# Воспроизведение

## Среда PPO и исполнение хватов

Используйте Linux с NVIDIA GPU и окружением Isaac Sim 5.1 и Isaac Lab. Код ожидает установленный `rsl_rl` и репозиторий Unitree с USD робота G1. Задайте путь к нему через `UNITREE_SIM_ROOT`. Выберите одну физическую карту через `CUDA_VISIBLE_DEVICES`. На Боре используется только физическая GPU 1 с UUID `GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c`.

Проверочные запуски PPO и исполнение хватов прошли на Linux x86-64 с Python 3.11.15, Isaac Sim 5.1.0, Isaac Lab 2.3.2.post1, `rsl-rl-lib` 3.0.1, PyTorch 2.7.0+cu128 и NumPy 1.26.0. В проверенном каталоге Unitree зафиксирована ревизия `e30c25b1dffdf92ada1d6c8c1fe9a47bdde0fecc`.

Файлы RoboBenchMart можно подготовить в отдельном каталоге. При наличии `catalog.json` код сцен берёт нужные USD из этого каталога без импорта RoboBenchMart. Экспортёр копирует слои и зависимости, на которые ссылаются сцены, сохраняет SHA-256 и повторно разрешает зависимости в новой копии. Он использует OpenUSD из окружения Isaac. В `assets/robobench-manifest.json` зафиксированы SHA-256 131 файла проверенного набора.

```sh
python assets/prepare_robobench.py \
  --source /path/to/authorized/RoboBenchMart \
  --output assets/local/robobench \
  --manifest ppo/runtime/scenes/barilla/scene.json \
  --manifest ppo/runtime/scenes/milk/scene.json \
  --manifest ppo/runtime/scenes/havregryn/scene.json \
  --manifest ppo/runtime/scenes/oreo/scene.json \
  --manifest ppo/runtime/scenes/nutella/scene.json \
  $(find ppo/recorded ppo/native/recipes -name scene.json -exec printf '%s %s\n' --manifest {} \;)
export RBM_ROOT="$PWD/assets/local/robobench"
```

Запуски трёхсоседней ветки описаны в `ppo/runtime/plan.json`. Для Barilla, молока, HavreGryn и Oreo в `ppo/` есть отдельные входные скрипты. Для веток с переносом требуется проверенный `ppo/runtime/parents/barilla_2500.pt`; Barilla стартует со случайных весов. Ветка Oreo в этой серии дала 0/55. Исправленная двухфазная ветка использует собственную очередь и веса Barilla с индекса 500 или 1000.

Запуски Coca-Cola и Nutella используют параметры из сохранённых журналов в `ppo/recorded/`. `--dry-run` выводит команды по фазам и SHA-256 исходника наград.

- `python ppo/train_cola.py --output runs/cola` начинает с нуля. На второй фазе бюджет в 80 контактных тактов начинает покрывать бонус пяти пальцев. После индекса 767 полка переключается на три соседних предмета. Основная последовательность сохраняет индексы 255, 511, 767, 1023 и 2023. Последние 500 обновлений с дополнительной сеткой поз завершаются на индексе 2523.
- `python ppo/train_nutella.py --output runs/nutella --parent /path/to/cola/model_511.pt` переносит модель и оптимизатор Coca-Cola. Мягкая фаза заканчивается на 661, строгая продолжается до 768. Переход на три соседних предмета происходит после 768, следующие чекпоинты — 893 и 1893. Последние 500 обновлений с дополнительной сеткой поз завершаются на индексе 2393.

После включения дополнительной сетки половину свободных стартов выбираем из 11 заданных поз. Остальные свободные старты остаются равномерными в прежних диапазонах. Ветку с якорным положением руки считаем отдельно. Распределения и веса поз записаны в планах Coca-Cola и Nutella.

Первые фазы Coca-Cola и Nutella прошли по одному проверочному обновлению в 64 средах на отделённых ассетах. Coca-Cola стартовала со случайных весов, Nutella загрузила полный `model_511.pt`. Оба запуска сохранили чекпоинты и замеры физических параметров.

### Отключение слагаемых награды

Два запуска Coca-Cola из статьи доступны через `--ablation`. Оба начинают со случайных весов при seed 42, используют 1 024 среды по 24 такта и завершаются чекпоинтом `model_999.pt` после 1 000 обновлений. `common_only` оставляет 16 общих слагаемых. `abs_ge_1_keep_time` оставляет 13 слагаемых с порогом модуля 1 и сохранённым штрафом за время. В рецептах записаны исходные коэффициенты, SHA-256 исходника наград, тренера и измеренных весов.

```sh
python ppo/train_cola.py --ablation common_only --output runs/cola-common
python ppo/train_cola.py --ablation abs_ge_1_keep_time --output runs/cola-threshold
```

Для остальных пяти товаров те же два правила заданы в `ppo/runtime/plan.json`. Команда запускает оба варианта для перечисленных товаров. Выберите хост и физическую GPU перед запуском. На Боре действуют ограничения из раздела о среде PPO.

```sh
python ppo/runtime/run_night.py descartes --slots 1 --admit-free-mib 16000 nutella barilla milk oreo havregryn
```

Режим `--ablation` печатает путь к готовым весам. Для их оценки задайте `PHYSICS_RECEIPT` и `--out` внутри одного свежего каталога. Скрипт прочитает сохранённый `experiment.json` рядом с чекпоинтом и выполнит оценку на 55 стартах с порогом подъёма 2 см.

```sh
mkdir -p runs/cola-common/evaluation
PHYSICS_RECEIPT="$PWD/runs/cola-common/evaluation/physics.json" \
  python ppo/runtime/evaluate_final_no_grad.py --headless --device cuda:0 --object cola \
    --checkpoint /path/to/cola-common/model_999.pt --out runs/cola-common/evaluation
```

### Исходная полка сентября

Фазы Barilla, молока и HavreGryn основаны на сохранённых `experiment.json`. В `ppo/native/recipes` для каждой фазы сохранены сцена, стартовая поза руки, якорь и полный список переопределений. SHA-256 архивных файлов указаны в `receipt.json`. Политики используют LSTM из двух слоёв по 384 единицы и горизонт 96 тактов.

| Скрипт | Начальные веса | Фазы по индексам чекпоинтов |
|---|---|---|
| `ppo/train_barilla.py` | Случайные | До 400 в 256 средах. Затем трение 3 у робота, цели и полки, 320 сред, экспорт 2500 |
| `ppo/train_milk.py` | Barilla `model_500.pt` | Мягкая до 1000, строгая до 1500 в описанном запуске. Обе по 320 сред |
| `ppo/train_havregryn.py` | Barilla `model_500.pt` | Мягкая до 1100, строгая до 1600. Обе по 320 сред |
| `ppo/train_oreo.py` | Barilla `model_500.pt` | Две фазы до 1300 и 2000. Замер выполнен на чекпоинте 750 мягкой фазы |

```sh
python ppo/train_barilla.py --through-parent --output runs/barilla
python ppo/train_milk.py --parent /path/to/Barilla/model_500.pt --parent-index 500 \
  --parent-evaluation /path/to/Barilla/results.json --end-index 1500 --output runs/milk
python ppo/train_havregryn.py --parent /path/to/Barilla/model_500.pt --parent-index 500 \
  --parent-evaluation /path/to/Barilla/results.json --output runs/havregryn
```

Без `--through-parent` запуск Barilla идёт до индекса 2500. Для восстановления от архивного `model_400.pt` передайте `--parent`. При переносе загружаются модель и оптимизатор. PPO сохраняет чекпоинты на индексах, кратных 250, и в конце фазы. После каждой фазы скрипт оценивает её последний чекпоинт и сохранённые индексы с шагом 500 на общей сетке из 55 попыток. Для проверки команд без Isaac добавьте `--dry-run`.

Для Oreo, молока и HavreGryn включён `approach_new_minimum=1` в обеих фазах. Вес подвода равен 3. После первого такта и до подтверждённого хвата считается положительный прирост относительно наименьшего расстояния от кончиков пальцев до поверхности товара за эпизод. Минимум обновляется и при скорости товара от 5 см/с, когда за сам подвод награда равна нулю. Смена формулы исключает повторное начисление за уже пройденный отрезок.

В строгой фазе вес удержания без опоры и бонуса пяти контактов повышается с 1 до 1,5. Штрафы за толчок, раннее смыкание, изгиб большого пальца и боковой увод при подъёме приобретают веса −2, −0,3, −0,5 и −0,5 соответственно. Минимальный разнос противопоставленных контактов равен 3 см для Oreo, 3,5 см для молока и 4 см для HavreGryn. Исходные фазы и коэффициенты каждого товара записаны в его рецепте.

На отделённых ассетах проверены обе фазы Barilla и строгие фазы молока и HavreGryn. Исправленные мягкие фазы молока и HavreGryn прошли по три проверочных обновления в восьми средах с загрузкой полного `model_500.pt`. Полные запуски используют 320 сред. `--phase-checkpoint` для молока, HavreGryn и Oreo предназначен для продолжения прерванной первой фазы с полного чекпоинта этой же политики.

Исправленный рецепт Oreo запускается отдельно от трёхсоседнего эксперимента.

```sh
python ppo/train_oreo.py train --checkpoint /path/to/Barilla/model_500.pt --parent-index 500 --parent-evaluation /path/to/Barilla/results.json --output runs/oreo
```

Команда принимает полный чекпоинт Barilla с состоянием оптимизатора. Для запуска требуется хотя бы один ненулевой показатель в оценке Barilla. Параметр `--parent-evaluation` позволяет переиспользовать проверенный замер того же чекпоинта. При старте от индекса 500 мягкая фаза Oreo заканчивается на 1300, строгая на 2000. В каждой фазе 320 сред с горизонтом 96 тактов. `restore-parent` восстанавливает веса от чекпоинта Barilla с индексом 400. `evaluate` запускает независимый замер, а `smoke` выполняет одно обновление в восьми средах.

В независимом замере исправленный чекпоинт Oreo `model_750.pt` дал 55 подводов, 50 хватов, 49 подъёмов и 41 удержание из 55. В этом замере порог подъёма равен 4 см. Для трёхсоседних серий порог составляет 2 см.

Метрики промежуточного чекпоинта на исходной полке воспроизводятся на 11 позах корпуса и 5 стартах руки на позу. Оценка сохраняет SHA-256 весов и счётчики R, G, L и hold10.

### Выгрузка контрольных точек PPO

`ppo/export_milestones.py` читает завершённые замеры трёхсоседней серии и проверяет контрольные суммы весов и записей по 11 позам. Для каждого чекпоинта он сверяет 55 попыток, счётчики метрик и фактическую физику. Во всех выгруженных замерах коэффициент трения равен 3 у робота, полки, цели и трёх соседей, масса каждого товара равна 200 г. Порог подъёма для удержания составляет 2 см.

Передайте каталог продукта с промежуточными `requested_*/result.json` через `--milestones`. Для итоговой оценки ветки на 2 000 обновлений передайте `--final` с путём до `result.json`. Объедините выгруженные массивы в поле `evaluations` файла снимка. График строится по `actual_updates`.

```sh
python ppo/export_milestones.py --milestones cola /path/to/recorded_milestones/cola > cola.json
python ppo/export_milestones.py --final barilla /path/to/results/barilla/result.json > barilla.json
jq -s '{evaluations: add}' cola.json barilla.json > snapshot.json
python ppo/plot_milestones.py snapshot.json ppo-milestones.png
```

При восстановлении родительского чекпоинта Barilla в очереди Oreo опция `watch_oreo_milestones.py --parent-only` ждёт индекс 500 и измеряет его на Barilla. На Декартесе очередям передаётся `UNITREE_SIM_ROOT="$HOME/dexterious/unitree_sim_isaaclab"`. Этот путь нужен архивному оценщику при импорте конфигурации робота.

Восстановленный `model_500.pt` дал 55 подводов, 49 захватов, 49 подъёмов и 46 удержаний из 55 на исходной полке Barilla с порогом подъёма 4 см. [Попытки и SHA-256 весов](barilla-recovery-500.json)

## SFT

Загрузите и проверьте требуемые шарды перед обучением. Варианты `crowded`, `loose` и `single` содержат по 3 000 эпизодов, `crowded_single` — 6 000, `mix` — 9 000. Тренеры принимают пути к исходным весам и установкам моделей. Периодическое сохранение выполняется через 250 обновлений.

```sh
git lfs fetch --include='dataset/shards/*-crowded.tar'
python dataset/extract_release.py --layout crowded
```

Для `crowded_single` скачайте обе выкладки через `--include='dataset/shards/*-crowded.tar,dataset/shards/*-single.tar'`. Для `mix` скачайте все шарды командой `git lfs fetch`. При повторном запуске распаковщик сверяет контрольную сумму каждого уже существующего эпизода.

- `sft/train_smolvla.py --help` — 30 000 шагов, батч 32, BF16, проверка SHA-256 манифеста и наличия файлов.
- `sft/build_groot_view.py --help` — представление LeRobot с правой наручной камерой в профиле `right_wrist_ccw90_letterbox_v1`.
- `sft/train_groot.py --help` — статистика на выбранной выборке, 12 000 обновлений, Adafactor и BF16. Нужны GR00T и его исходные веса, а для локальной загрузки Qwen можно указать `--qwen`.
- `sft/train_octo.py --help` — тот же набор кадров, статистика только по обучающей выборке, 12 000 обновлений из микробатчей по 4 и накопление градиента на 8 микробатчах. Скрипту нужны подготовленные веса, представление с `meta/stats.json` и отдельный Python с зависимостями декодера кадров.

```sh
/path/to/vla/python sft/train_smolvla.py --layout crowded \
  --initialization /path/to/smolvla-init --processor /path/to/smolvla-processor \
  --output runs/smol-crowded

/path/to/vla/python sft/build_groot_view.py --layout crowded --output runs/crowded-view
/path/to/groot/python sft/train_groot.py --source /path/to/Isaac-GR00T \
  --base /path/to/GR00T-N1.7 --view runs/crowded-view --output runs/groot-crowded
```

Для одиночной выкладки передайте `--layout single`. Для объединения плотных и одиночных демонстраций используйте `--layout crowded_single`. GR00T и Octo получают соответствующее представление данных, SmolVLA получает код выкладки напрямую.

Проверочные запуски GR00T и Octo на двух эпизодах из релиза выполнили по одному обновлению и сохранили веса. Перед шагом Octo загруженный экспорт сверили с эталонным выходом. Максимальная абсолютная разница составила 2,08 × 10⁻⁶. Проверка SmolVLA загрузила 3 000 эпизодов плотной выкладки и выполнила одно обновление в режиме `--smoke` без экспорта весов.

| Этап | Окружение проверочного запуска |
|---|---|
| GR00T N1.7 | Python 3.12.3, PyTorch 2.9.0+cu128, Transformers 4.57.3, Accelerate 1.13.0 и NumPy 1.26.4 |
| SmolVLA и декодер Octo | Python 3.12, PyTorch 2.11.0+cu128, LeRobot 0.6.2, Transformers 5.5.4 и PyArrow 26.0.0 |
| Инициализация Octo на CPU | Python 3.11.15, JAX и jaxlib 0.4.20, Flax 0.7.5, Optax 0.1.5, Transformers 4.36.2 и NumPy 1.24.3 |
| Обучение Octo на GPU | Python 3.11.18, JAX и jaxlib 0.6.2, Flax 0.10.6, Optax 0.2.5, Transformers 4.48.3 и NumPy 1.26.4 |

### Подготовка весов Octo

Скрипт `sft/prepare_octo.py` принимает локальный `rail-berkeley/octo-small-1.5` ревизии `dc9aa3019f764726c770814b27e4ab0fc6e32a58`. В окружении нужен исходный Octo ревизии `241fb3514b7c40957a86d869fecb7c7fc353f540` и кеш токенизатора, указанного в конфигурации модели. Подготовка на CPU добавляет левую камеру, 22 канала состояния и голову с 13 каналами действий. Совместимые параметры копируются из исходного чекпоинта. Остальные инициализируются с seed 42.

```sh
export PYTHONPATH="/path/to/octo-source${PYTHONPATH:+:$PYTHONPATH}"
/path/to/octo-cpu/python sft/prepare_octo.py --base /path/to/octo-small-1.5 --output runs/octo-init
/path/to/octo-gpu/python sft/train_octo.py --initialization runs/octo-init --view /path/to/groot_view \
  --input-python /path/to/vla/python --output runs/octo-sft
```

Подготовка сохраняет контрольный батч и выход CPU для проверки численного совпадения на GPU. Синтетический контрольный батч воспроизвёл исходные веса и конфигурацию адаптации побайтово. SHA-256 весов `cb4a03da4691164e674d5d18be15ae5a3eb33e24f1cb01403a92d17f69cec0b9`. Если нужны записанные наблюдения, передайте `--episode` с архивным NPZ и `--stats` с его нормализацией. Такой NPZ содержит `meta`, `state`, `action` и кадры `img_head`, `img_wrist_right`, `img_wrist_left`. При обучении используется статистика выбранного представления из релиза.

С синтетическим контрольным батчем максимальная абсолютная разница токенов CPU и GPU составила 4,63 × 10⁻⁵. После проверки Octo выполнил одно обновление на двух эпизодах релиза и сохранил веса.

## Модели позы хвата

`grasp/evaluate_proposals.py` принимает один набор предсказаний на попытку от DexGraspNet 2.0, GraspTTA или ISAGrasp, облака точек в той же системе координат и сохранённые состояния начала попыток. Для каждого стартового состояния фактическая поза кисти и траектория проверяются в физике. `grasp/dex_arm.py` переносит пальцы на Inspire, подводит кисть с дифференциальным IK, смыкает пальцы, поднимает кисть на 6,5 см и отводит её на 22 см. Флаг `--closure near` опробует раннее смыкание при сближении пальца с целью до 2 см. `--closure fixed` использует запланированный такт начала смыкания.

Кэш предсказаний, сцена и чекпоинт среды задаются аргументами оценивающего скрипта. В `sources.json` перечислены попытки. Файлы `proposals/<product>_<lane>.npz` содержат `rot`, `trans` и `joints`, а `clouds/<product>_<lane>.npz` содержит `origin` для переноса предсказания в сцену.

```sh
python grasp/evaluate_proposals.py --model dex --product nutella --layout crowded \
  --inputs /path/to/prediction-cache --checkpoint /path/to/scene-checkpoint.pt \
  --task /path/to/task.json --instruction 'Pick up the Nutella jar from the shelf.' \
  --output runs/grasp-dex-nutella
```

Для GraspTTA и ISAGrasp передайте `--model tta` и `--model isa` соответственно и используйте кэш предсказаний выбранной сети.

Проверка с отделёнными ассетами на старте `srn_nutella_00` исполнила и записала по одной попытке для DexGraspNet 2.0, GraspTTA и ISAGrasp. Результат удержания для каждой попытки — 0/1.
