ШЕСТЬ PPO-ЭКСПЕРТОВ: ПЕРЕДАЧА И ОЦЕНКА НА ДЕКАРТЕСЕ

Все перечисленные далее файлы находятся на Декартесе. Для выполнения оценки доступ к Бору, GitHub или ноутбуку не нужен. Ассеты робота и Python-окружение уже установлены на Декартесе в каталогах, указанных ниже.

1. ПОДКЛЮЧЕНИЕ

С ноутбука с настроенным SSH-конфигом:
ssh descartes22

Без локального SSH-псевдонима:
ssh -p 2224 patratsky@193.124.112.124

Нужен авторизованный SSH-ключ. Учётные данные в комплект не входят.

2. ГДЕ ЧТО ЛЕЖИТ

Основной каталог: /home/patratsky/expert_handoff_20261211
Инструкция: /home/patratsky/expert_handoff_20261211/README.txt
Настройки окружения: /home/patratsky/expert_handoff_20261211/env.sh
Запуск оценки: /home/patratsky/expert_handoff_20261211/evaluate.sh
Единый Python-вход: /home/patratsky/expert_handoff_20261211/code/ppo/evaluate_expert.py
Код экспертов, среды и PPO: /home/patratsky/expert_handoff_20261211/code/ppo
Описание воспроизведения обучения: /home/patratsky/expert_handoff_20261211/code/docs/reproduction.md
Реестр весов, путей и SHA-256: /home/patratsky/expert_handoff_20261211/code/ppo/evaluation_profiles/weights.json

Конфигурации выбранных замеров: /home/patratsky/expert_handoff_20261211/code/ppo/evaluation_profiles
В подкаталогах cola, nutella, barilla, milk, oreo, havregryn:
- scene.json — товар, полка и соседи;
- pose.json — исходная поза робота;
- experiment.json — параметры среды и политики для оценки.
Сетка 11 положений и повторов реализована в программах оценки:
- Coca-Cola и Nutella: code/ppo/runtime/evaluate_final_no_grad.py;
- остальные четыре: code/ppo/native/evaluation/score_grid.py.
Эти относительные пути отсчитываются от основного каталога.

Рецепты обучения и исходники: code/ppo/native/recipes, code/ppo/recorded, code/ppo/runtime.
Конфигурации оценки относятся к выбранным весам; не заменяйте их другими тренировочными сценами при воспроизведении результатов.

3. ШЕСТЬ ЧЕКПОИНТОВ

Coca-Cola: /home/patratsky/expert_handoff_20261211/checkpoints/cola/model_2023.pt
Nutella: /home/patratsky/expert_handoff_20261211/checkpoints/nutella/model_2393.pt
Barilla: /home/patratsky/expert_handoff_20261211/checkpoints/barilla/model_750.pt
Молоко: /home/patratsky/expert_handoff_20261211/checkpoints/milk/model_2000.pt
Oreo: /home/patratsky/expert_handoff_20261211/checkpoints/oreo/model_750.pt
HavreGryn: /home/patratsky/expert_handoff_20261211/checkpoints/havregryn/model_1600.pt

Это выбранные PPO-политики по состоянию симулятора, не VLA. На вход идут численные наблюдения среды; изображения для инференса этих экспертов не требуются. Код политики и среды входит в комплект. Число в имени файла — индекс сохранения, не единый сопоставимый бюджет обучения разных объектов.

4. АССЕТЫ И УСТАНОВЛЕННОЕ ОКРУЖЕНИЕ

Ассеты товаров и полки: /home/patratsky/grasp_out/g1_shelf_release_assets/native_archive_20261210/assets
Робот и интеграция Unitree: /home/patratsky/dexterious/unitree_sim_isaaclab
Python: /home/patratsky/miniconda3/envs/robobench/bin/python
Isaac Lab RL: /home/patratsky/miniconda3/envs/robobench/lib/python3.11/site-packages/isaaclab/source/isaaclab_rl

Окружение: Linux, Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2.post1, rsl-rl-lib 3.0.1, PyTorch 2.7.0+cu128, NumPy 1.26.0. env.sh задаёт эти пути и GPU 0 Декартеса. Датасет SFT для оценки не нужен.

5. КАК ЗАПУСТИТЬ

После SSH-подключения:
cd /home/patratsky/expert_handoff_20261211

Проверить файлы и SHA-256 без Isaac и GPU:
bash evaluate.sh cola --prepare-only

Провести физическую оценку одного объекта:
bash evaluate.sh cola
bash evaluate.sh nutella
bash evaluate.sh barilla
bash evaluate.sh milk
bash evaluate.sh oreo
bash evaluate.sh havregryn

Каждая команда запускает один полный замер. Для последовательной оценки всех шести:
for product in cola nutella barilla milk oreo havregryn; do
  bash evaluate.sh "$product" || break
done

Для запуска всех шести с сохранением работы после закрытия SSH:
tmux new -s experts-eval
cd /home/patratsky/expert_handoff_20261211
for product in cola nutella barilla milk oreo havregryn; do
  bash evaluate.sh "$product" || break
done

Отсоединение от tmux: Ctrl+B, затем D. Возврат: tmux attach -t experts-eval.

По умолчанию результат получает новый каталог runs/ТОВАР-ДАТА-ВРЕМЯ-PID. Для своего каталога:
bash evaluate.sh milk /home/patratsky/expert_handoff_20261211/runs/milk-check-01

Указанный каталог ещё не должен существовать. Проверка --prepare-only тоже создаёт каталог, поэтому не используйте его затем повторно для физической оценки.

Прямой запуск без shell-обёртки:
source /home/patratsky/expert_handoff_20261211/env.sh
"$PPO_PYTHON" "$EXPERT_ROOT/code/ppo/evaluate_expert.py" --product milk --checkpoint "$EXPERT_ROOT/checkpoints/milk/model_2000.pt" --output "$EXPERT_ROOT/runs/milk-direct-01"

6. ЧТО СЧИТАЕТ ОЦЕНКА

55 попыток на объект: 11 положений робота × 5 повторов. Положения: прямо; -30°, -15°, +15°, +30°; x -5 см, x +5 см, y -5 см, y +5 см; -20° со сдвигом (+4,+4) см; +20° со сдвигом (-4,-4) см.

Метрики: R — подвод; G — хват; L — подъём; SR — удержание. SR требует подтверждённого хвата, отсутствия опоры на полку, подъёма от 2 см и выполнения этих условий 10 последовательных тактов. Для молока, HavreGryn и Oreo высота учитывает поправку на наклон из их среды. Контактные условия задаются профилем объекта. Нарушения допуска соседей не являются дополнительным условием мягкого SR.

У Coca-Cola и Nutella три соседа; у Barilla 31, молока 51, Oreo 26, HavreGryn 41. Это разные сохранённые сцены, а не сравнение всех экспертов на единой трёхсоседней полке.

Ранее полученные результаты выбранных весов, SR из 55:
Coca-Cola 2023: 34/55.
Nutella 2393: 49/55.
Barilla 750: 47/55.
Молоко 2000: 39/55.
Oreo 750: 40/55.
HavreGryn 1600: 48/55; независимый повтор 49/55.

Новый физический прогон может немного отличаться. При сборке комплекта проверены контрольные суммы, пути к ассетам и подготовка запуска без GPU; полный новый физический замер не выполнялся.

7. ГДЕ ИСКАТЬ РЕЗУЛЬТАТЫ

Каталоги запусков: /home/patratsky/expert_handoff_20261211/runs
В каждом завершённом физическом замере:
- summary.json — trials и counts.R, counts.G, counts.L, counts.SR;
- eval.log — журнал;
- launch.json — фактическая команда и SHA-256;
- scene.json, pose.json, experiment.json — использованные конфигурации.

SR в процентах = 100 × counts.SR / trials.
Для Coca-Cola/Nutella подробности по позам: pose01.json ... pose11.json.
Для четырёх остальных: results.json, hold_trace.npz, summary_2cm.json.
Появление summary.json означает, что программа завершила замер и проверила полноту 55 попыток. В каталогах --prepare-only его нет.

8. ЧТО ПЕРЕДАТЬ КОЛЛЕГЕ

Для работы на Декартесе достаточно SSH-доступа и этой инструкции. Все файлы оценки, шесть весов, ассеты и установленное окружение уже на сервере. Исходные веса сохранены. Для переноса на другую машину дополнительно потребуются копии ассетов, интеграции Unitree и совместимое окружение Isaac; один каталог с чекпоинтами этого не заменяет.
