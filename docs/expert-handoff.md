# Передача шести PPO-экспертов

Состояние на 11 декабря 2026 года. Код — https://github.com/AmpiroMax/g1-shelf-grasp-release. Репозиторий приватный. Коллеге нужен доступ к нему и SSH-доступ к серверам либо копия весов.

Эксперты получают состояние симулятора, включая суставы, положение товара и контакты. Изображения для инференса этих PPO-политик не используются. Реализация сети, среды и оценки входит в репозиторий.

## Выбранные веса

В каждой оценке 55 стартов, 11 положений робота × 5 повторов начальных углов руки. SR — подтверждённый хват, отсутствие опоры на полку, подъём от 2 см и удержание этих условий 10 последовательных тактов. Для молока, HavreGryn и Oreo высота учитывает поправку на наклон из их среды. Профили контактов предметно-зависимые. У Cola и Nutella три соседа; остальные четыре оцениваются на исходных полках с большим числом соседей. Показатели ниже относятся к этим зафиксированным условиям.

| Товар | Чекпоинт | Сервер | Удержание 10 | Соседей |
|---|---:|---|---:|---:|
| Coca-Cola | 2023 | Декартес | 34/55 | 3 |
| Nutella | 2393 | Бор | 49/55 | 3 |
| Barilla | 750 | Декартес | 47/55 | 31 |
| Молоко | 2000 | Декартес | 39/55 | 51 |
| Oreo | 750 | Бор | 40/55 | 26 |
| HavreGryn | 1600 | Бор | 48/55, повтор 49/55 | 41 |

Coca-Cola 2023 выбрана по 34 удержаниям, более поздняя 2523 дала 23. Молоко 2000 получено продолжением 1500 ещё на 500 обновлений с прежними настройками строгой фазы. До продолжения было 26/55, в повторе 29/55. Barilla 750 получена восстановлением от сохранённой архивной Barilla 400.

### Полные пути к файлам

**cola**, SSH `descartes22`

```text
/home/patratsky/grasp_out/paired_experts_24h_20261208/logs/20261209_191031_C1_cola_cap_three_neighbors_plus1000/model_2023.pt
```

**nutella**, SSH `borh22`

```text
/mnt/nfs/patratsky/nutella_from_cola_20261209/three_neighbors/continue_500_extra_poses_20261210/runtime/logs/20261210_000859_C1_nutella_extra_poses_plus500/model_2393.pt
```

**barilla**, SSH `descartes22`

```text
/home/patratsky/grasp_out/milk_barilla1000_reproduction_20261210/run/barilla_fr3/runtime/logs/scene437/20261210_224908_C1_barilla_fr3/model_750.pt
```

**milk**, SSH `descartes22`

```text
/home/patratsky/grasp_out/milk_strict_continue1500_20261210/runtime/logs/scene437/20261210_233658_C1_milk_strict/model_2000.pt
```

**oreo**, SSH `borh22`

```text
/mnt/nfs/patratsky/experts_from_barilla_500_bohr_20261210/oreo_from_600/oreo_soft/runtime/logs/scene437/20261210_170223_C1_oreo_soft/model_750.pt
```

**havregryn**, SSH `borh22`

```text
/mnt/nfs/patratsky/milk_havre_reward_audit_20261210/fixed_havregryn_96/havregryn_strict/runtime/logs/scene437/20261210_204337_C1_havregryn_strict/model_1600.pt
```

Контрольные суммы, серверы и пути сохранены в [weights.json](../ppo/evaluation_profiles/weights.json). Рядом лежат сцены, позы и параметры оценки.

## Подготовка

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AmpiroMax/g1-shelf-grasp-release.git
cd g1-shelf-grasp-release
```

Скопируйте нужные веса. Следующая команда скачивает молоко. Для остальных замените сервер, путь и каталог назначения по таблице.

```sh
mkdir -p checkpoints/milk
rsync -at --partial descartes22:/home/patratsky/grasp_out/milk_strict_continue1500_20261210/runtime/logs/scene437/20261210_233658_C1_milk_strict/model_2000.pt checkpoints/milk/
```

Для оценки требуются веса и ассеты. Загрузка 9 000 обучающих эпизодов для оценки не нужна.

Окружение — Linux, Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2.post1, rsl-rl-lib 3.0.1, PyTorch 2.7.0+cu128, NumPy 1.26.0. Нужен также Unitree с USD робота, использован commit e30c25b1dffdf92ada1d6c8c1fe9a47bdde0fecc. [Подробности окружения и подготовки ассетов](reproduction.md#среда-ppo-и-исполнение-хватов).

На другой машине отделённые ассеты готовятся из доступной копии RoboBenchMart.

```sh
python assets/prepare_robobench.py --source /path/to/RoboBenchMart --output assets/local/robobench
export RBM_ROOT="$PWD/assets/local/robobench"
export UNITREE_SIM_ROOT=/path/to/unitree_sim_isaaclab
export PYTHONPATH="$UNITREE_SIM_ROOT:/path/to/isaaclab/source/isaaclab_rl"
export CUDA_VISIBLE_DEVICES=0
export OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PPO_PYTHON=/path/to/isaac-environment/bin/python
```

Выберите исправную GPU вашей машины. На Боре разрешена только физическая GPU 1. Для уже установленных окружений используйте настройки ниже.

### Декартес

```sh
export UNITREE_SIM_ROOT=/home/patratsky/dexterious/unitree_sim_isaaclab
export PYTHONPATH="$UNITREE_SIM_ROOT:/home/patratsky/miniconda3/envs/robobench/lib/python3.11/site-packages/isaaclab/source/isaaclab_rl"
export RBM_ROOT=/home/patratsky/grasp_out/g1_shelf_release_assets/native_archive_20261210/assets
export CUDA_VISIBLE_DEVICES=0
export OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PPO_PYTHON=/home/patratsky/miniconda3/envs/robobench/bin/python
```

### Бор

```sh
export UNITREE_SIM_ROOT=/home/patratsky/shelf_replay/unitree
export PYTHONPATH="$UNITREE_SIM_ROOT:/home/patratsky/shelf_replay/env/lib/python3.11/site-packages/isaaclab/source/isaaclab_rl"
export RBM_ROOT=/mnt/nfs/patratsky/experts_from_barilla_500_bohr_20261210/input/assets
export CUDA_VISIBLE_DEVICES=GPU-924938f2-9823-a53e-6abe-7c07b5e6b14c
export LD_LIBRARY_PATH=/mnt/nfs/patratsky/shelf_gpu_userspace_580.178.04
export OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PPO_PYTHON=/home/patratsky/shelf_replay/env/bin/python
```

В каталогах ассетов каждого сервера подтверждено наличие файлов для размещённых на нём трёх экспертов. Для переноса остальных экспертов на этот сервер подготовьте полный каталог через prepare_robobench.py.

## Оценка

Все команды выполняются из корня репозитория с интерпретатором настроенного окружения. В примерах веса скачаны в checkpoints/. Вместо этого можно передать полный серверный путь из таблицы.

```sh
"$PPO_PYTHON" ppo/evaluate_expert.py --product cola --checkpoint checkpoints/cola/model_2023.pt --output runs/eval-cola
"$PPO_PYTHON" ppo/evaluate_expert.py --product nutella --checkpoint checkpoints/nutella/model_2393.pt --output runs/eval-nutella
"$PPO_PYTHON" ppo/evaluate_expert.py --product barilla --checkpoint checkpoints/barilla/model_750.pt --output runs/eval-barilla
"$PPO_PYTHON" ppo/evaluate_expert.py --product milk --checkpoint checkpoints/milk/model_2000.pt --output runs/eval-milk
"$PPO_PYTHON" ppo/evaluate_expert.py --product oreo --checkpoint checkpoints/oreo/model_750.pt --output runs/eval-oreo
"$PPO_PYTHON" ppo/evaluate_expert.py --product havregryn --checkpoint checkpoints/havregryn/model_1600.pt --output runs/eval-havregryn
```

Каждый --output должен быть новым каталогом. Дополнительный флаг --prepare-only проверяет SHA-256 весов и наличие USD и записывает фактическую команду без загрузки Isaac. Он создаёт каталог, поэтому полноценную оценку после такой проверки запускайте с другим --output.

Оценка сохраняет summary.json с числом попыток и счётчиками R, G, L, SR, журнал eval.log, копии сцены и позы, SHA-256 весов. SR в процентах равен 100 × counts.SR / trials. Максимум — 400 тактов на попытку. Coca-Cola и Nutella записывают результаты по позам в pose01.json…pose11.json и покадровые признаки в NPZ. Остальные четыре записывают results.json, hold_trace.npz и summary_2cm.json. Повторные физические прогоны могут давать немного различающиеся результаты.

Подготовка всех шести запусков проверена на серверах без использования GPU, контрольные суммы файлов сверены. Общий входной скрипт вызывает существующие программы оценки. Новые физические прогоны через этот вход при подготовке инструкции не выполнялись.

Для самостоятельного запуска коллеге нужны доступ к приватной репе, файлы весов, ассеты сцены и робота и указанное окружение.
