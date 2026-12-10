# Извлечение товара с магазинной полки пятипалой кистью

Код и данные к работе Максима Патрацкого «Сбор экспертных траекторий извлечения товара пятипалой кистью с магазинной полки». В Isaac Lab гуманоид Unitree G1 подводит кисть к целевому товару, захватывает и поднимает его при ограниченном зазоре до соседей. Эксперты с LSTM обучаются методом PPO по состоянию симулятора. VLA-модели дообучаются на изображениях, состояниях робота и командах из демонстраций.

## Данные

Релиз содержит **9 000 эпизодов из 3 000 начальных состояний**, по 500 состояний на каждый из шести товаров. Каждый старт представлен в трёх выкладках `crowded`, `loose` и `single`. В [манифесте](dataset/manifest.jsonl) одна строка соответствует старту, а поле `views` связывает три эпизода и их SHA-256. В [индексе шардов](dataset/shards.json) указаны размеры и SHA-256 18 архивов. Каждый архив содержит 500 файлов NPZ.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AmpiroMax/g1-shelf-grasp-release.git
cd g1-shelf-grasp-release
git lfs pull --include='dataset/shards/oreo-crowded.tar'
tar -xf dataset/shards/oreo-crowded.tar -C dataset
```

Для полного набора выполните `git lfs pull` и распакуйте каждый архив в `dataset/`. Файлы окажутся под `dataset/data/<товар>/`, как ожидает загрузчик. Git LFS скачивает около 11,5 ГБ по всем 18 шардам.

Зафиксированный набор доступен под тегом [dataset-v1.0](https://github.com/AmpiroMax/g1-shelf-grasp-release/tree/dataset-v1.0).

Каждый эпизод хранит три RGB-вида при 25 Гц, наблюдения робота и действия, физические команды при 50 Гц и сведения о старте. В видеопотоке `mp4_head_right_left` кадры головы, правого и левого запястий расположены горизонтально.

## Измерения

`R` — подвод, `G` — захват, `L` — подъём, `SR` — доля успешных попыток по критерию непрерывного удержания 10 тактов. На плотной полке после дообучения на плотных демонстрациях GR00T получил 16 успехов из 48, Octo — 1 из 48, SmolVLA — 23 из 48. В соответствующей исходной серии все три модели получили 0 из 48. Это замеры, приведённые в рукописи.

![Поэтапные результаты до и после дообучения на плотной полке](docs/media/dense-finetuning.png)

## Демонстрации

| Coca-Cola | Nutella | Oreo |
|---|---|---|
| ![Извлечение Coca-Cola](docs/media/cola-crowded.gif) | ![Извлечение Nutella](docs/media/nutella-crowded.gif) | ![Извлечение Oreo](docs/media/oreo-crowded.gif) |

Точные идентификаторы эпизодов и SHA-256 исходных записей приведены в [реестре примеров](docs/media/examples.json).

## Код

- Скрипты PPO для [Coca-Cola](ppo/train_cola.py), [Nutella](ppo/train_nutella.py), [Barilla](ppo/train_barilla.py), [молока](ppo/train_milk.py), [Oreo](ppo/train_oreo.py) и [HavreGryn](ppo/train_havregryn.py).
- Скрипты SFT на релизном корпусе для [GR00T](sft/train_groot.py), [Octo](sft/train_octo.py) и [SmolVLA](sft/train_smolvla.py).
- [Исполнение предсказаний позы](grasp/evaluate_proposals.py) для DexGraspNet 2.0, GraspTTA и ISAGrasp.
- [Замеры PPO](ppo/evaluate_milestones.py) сохраняют запрошенный и фактический номер обновления и SHA-256 весов. Для исторических прогонов берётся первый доступный чекпоинт после границы.
- [Упаковка корпуса](dataset/package_release.py) проверяет 9 000 SHA-256 и балансировку набора, группирует файлы по товарам и выкладкам и регистрирует их в Git LFS.

[Запуск PPO, SFT и моделей хвата, подготовка ассетов](docs/reproduction.md).
