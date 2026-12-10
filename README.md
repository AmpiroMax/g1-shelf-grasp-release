# Извлечение товара с магазинной полки пятипалой кистью

Код и данные к работе Максима Патрацкого «Сбор экспертных траекторий извлечения товара пятипалой кистью с магазинной полки». В Isaac Lab гуманоид Unitree G1 подводит кисть к целевому товару, захватывает и поднимает его при ограниченном зазоре до соседей. Эксперты с LSTM обучаются методом PPO по состоянию симулятора. VLA-модели дообучаются на изображениях, состояниях робота и командах из демонстраций.

## Данные

Релиз содержит **9 000 эпизодов из 3 000 начальных состояний**, по 500 состояний на каждый из шести товаров. Каждый старт представлен в трёх выкладках `crowded`, `loose` и `single`. В [манифесте](dataset/manifest.jsonl) одна строка соответствует старту, а поле `views` связывает три эпизода и их SHA-256. В [индексе шардов](dataset/shards.json) указаны размеры и SHA-256 18 архивов. Каждый архив содержит 500 файлов NPZ.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AmpiroMax/g1-shelf-grasp-release.git
cd g1-shelf-grasp-release
git lfs fetch --include='dataset/shards/oreo-crowded.tar'
python dataset/extract_release.py --product oreo --layout crowded
```

Пример извлекает 500 эпизодов Oreo на плотной полке. Для полного набора выполните `git lfs fetch` и `python dataset/extract_release.py`. Распаковщик читает архивы из хранилища Git LFS, сверяет SHA-256 архивов и эпизодов и кладёт файлы в `dataset/data/<товар>/`. Все 18 архивов занимают около 11,5 ГБ. `--verify-only` проверяет загруженные архивы без распаковки.

Зафиксированный набор доступен под тегом [dataset-v1.0](https://github.com/AmpiroMax/g1-shelf-grasp-release/tree/dataset-v1.0).

Каждый эпизод хранит три RGB-вида при 25 Гц, наблюдения робота и действия, физические команды при 50 Гц и сведения о старте. В видеопотоке `mp4_head_right_left` кадры головы, правого и левого запястий расположены горизонтально.

Из 3 000 стартов 2 856 взяты из исходного набора согласованных троек. Ещё 144 добавлены при выравнивании числа примеров. Способ получения различается по товарам. [Сбор, повтор команд и проверка удержания](docs/reproduction.md#сбор-демонстраций)

## Измерения

`R` — подвод, `G` — захват, `L` — подъём, `SR` — доля успешных попыток по критерию непрерывного удержания 10 тактов. На плотной полке после дообучения на плотных демонстрациях GR00T получил 16 успехов из 48, Octo — 1 из 48, SmolVLA — 23 из 48. В соответствующей исходной серии все три модели получили 0 из 48. Это замеры, приведённые в рукописи.

![Поэтапные результаты до и после дообучения на плотной полке](docs/media/dense-finetuning.png)

Динамика PPO на полке с тремя соседями измерена на 55 стартах для каждого чекпоинта. В выгрузке есть фактические номера обновлений, SHA-256 весов и счётчики по каждой позе. [Данные замеров](docs/ppo-milestones.json)

![Удержания по контрольным точкам PPO для шести товаров](docs/media/ppo-milestones.png)

В дополнительной серии с оплатой нового минимума расстояния Oreo достиг 41 удержания из 55 на чекпоинте с индексом 750. Для молока и HavreGryn та же формула включена в обеих фазах их рецептов. После 251 обновления от Barilla оба эксперта подвели кисть в 50 из 55 попыток. Для молока мягкий профиль засчитал 48 хватов и 5 удержаний на высоте от 2 см, строгий — 1 хват и 0 удержаний. Для HavreGryn соответствующие результаты составили 46 и 17 в мягком профиле, 2 и 0 в строгом. [Замеры тех же весов и стартов в двух профилях](docs/native-transfer-750.json)

## Демонстрации

| Coca-Cola | Nutella | Oreo |
|---|---|---|
| ![Извлечение Coca-Cola](docs/media/cola-crowded.gif) | ![Извлечение Nutella](docs/media/nutella-crowded.gif) | ![Извлечение Oreo](docs/media/oreo-crowded.gif) |
| `/Users/ampiro/programs/GeneralVibeCoding/g1-shelf-grasp-release/docs/media/cola-crowded.gif` | `/Users/ampiro/programs/GeneralVibeCoding/g1-shelf-grasp-release/docs/media/nutella-crowded.gif` | `/Users/ampiro/programs/GeneralVibeCoding/g1-shelf-grasp-release/docs/media/oreo-crowded.gif` |

Точные идентификаторы эпизодов и SHA-256 исходных записей приведены в [реестре примеров](docs/media/examples.json).

## Код

- Скрипты PPO для [Coca-Cola](ppo/train_cola.py), [Nutella](ppo/train_nutella.py), [Barilla](ppo/train_barilla.py), [молока](ppo/train_milk.py), [Oreo](ppo/train_oreo.py) и [HavreGryn](ppo/train_havregryn.py).
- Скрипты SFT на релизном корпусе для [GR00T](sft/train_groot.py), [Octo](sft/train_octo.py) и [SmolVLA](sft/train_smolvla.py).
- [Исполнение предсказаний позы](grasp/evaluate_proposals.py) для DexGraspNet 2.0, GraspTTA и ISAGrasp.
- [Замеры PPO](ppo/evaluate_milestones.py) сохраняют запрошенный и фактический номер обновления и SHA-256 весов. Для исторических прогонов берётся первый доступный чекпоинт после границы.
- [Упаковка корпуса](dataset/package_release.py) проверяет 9 000 SHA-256 и балансировку набора, группирует файлы по товарам и выкладкам и регистрирует их в Git LFS.

[Запуск PPO, SFT и моделей хвата, подготовка ассетов](docs/reproduction.md).
