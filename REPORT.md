# Отчёт по финальному проекту Physical AI

Автор: Татаркин Иван. Архив `ap-physicalai-final-main`, распаковал 6 декабря 2026. Python 3.12.3, виртуальное окружение `.venv` в WSL2 Ubuntu. Зависимости ставил из `requirements-lock.txt`. PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, `torch.cuda` видит GPU. CPU Intel Core i5-10400F. GPU NVIDIA GeForce RTX 3060 Ti, 8192 МиБ. RAM 15.87 ГБ. Рендер: `MUJOCO_GL=egl`. Пробный запуск обучения на 64 шага с одной средой занял около 44 секунд.

## Выбранная пара и управление

Робот `ur5e`, задача `cup_plate`. Взял её, потому что это базовый перенос чашки в тарелку, без дополнительных условий поражения. Все дальнейшие эксперименты по этой паре.

BC получает картинку 84×84 с камеры `overview` и проприоцепцию: положения и скорости суставов руки и пальцев. В варианте только по картинке проприоцепция в наблюдение передаётся, но модель её не использует. RL получает полное состояние среды, в том числе положения предметов. Действие — вектор из 4 чисел в диапазоне [-1, 1]: три компоненты сдвига цели захвата и одна компонента пальцев. Успех: чашка устойчиво стоит в цели не меньше 8 шагов подряд, соседний предмет не сдвинут. Правила успеха в проверках сцены не менял.

## RL и демонстрации

Обычные проверки PPO: по 50 эпизодов, seed 50000, если ниже не сказано иначе.

Паспорт, этап 2. Вопрос: какой чекпоинт проходит обычную проверку и берётся экспертом. Гипотеза: эксперт — тот, у кого доля успехов не ниже порога 0.8. Критерий: 50 эпизодов и seed 50000, если в строке таблицы не сказано иначе.

| Чекпоинт | sha256 | Результат | Файл |
|---|---|---|---|
| `runs/ppo/experts/ur5e/cup_plate/last.zip`, рецепт `configs/ppo_calibrated.json`, скопирован со стадии `stage_027` 6 декабря | `57121c9f8013e70b221d835321346a261ec324eab38c74281dc99a254b5fdc37` | success_rate 0.0, 0 из 50, все 1000 шагов, failure `timeout`, 6 декабря 2026 | `runs/ur5e/cup_plate/rl_eval.json` |
| `runs/ppo/stage_008/last.zip` | `aaa45d8c7914cd2af0702f4e0169ea8320c16793bca2aa66695884350f511469` | success_rate 0.0, 0 из 10, timeout на шаге 1000, seed 50000 | `runs/ur5e/cup_plate/rl_eval_stage008_10.json` |
| `runs/ppo_ordinary_long/experts/ur5e/cup_plate/last.zip` | `f136d637346ee12e81212e2d70ecbe6b6e313d70cef05907c32605e17aaf2437` | success_rate 0.0, 0 из 50, timeout, 6 декабря 2026 | `runs/ur5e/cup_plate/rl_eval_ordinary_long.json` |
| `runs/ppo/stage_026/last.zip` | `2412ad51e252e58f0b139776c4952fb6e14882c103dde86bab6e320c4e83932c` | success_rate 0.0, 6 декабря 2026 | `runs/ur5e/cup_plate/rl_eval_stage026.json` |
| `runs/ppo_early_ordinary_2env/experts/ur5e/cup_plate/last.zip` | `16dbf64f3802b84daca925d7d27bbbcee262b35fa0eae66d37449dc04a97baa2` | success_rate 1.0, 50 из 50, 7 декабря 2026 | `runs/ur5e/cup_plate/rl_eval_early_ordinary_2env.json` |

Экспертом взял последний чекпоинт. Его обычная проверка дала 50 из 50, порог задания 0.8. У четырёх более ранних проверенных чекпоинтов обычная доля успехов была 0.0. Демонстрации ими не собирал.

В `runs/ppo/stage_027/progress.csv` учебный `rollout/success_rate` при `normal_fraction` 0.0, фазе 30 и `max_steps` 400 был от 0.53 до 0.67, последняя строка 0.65. В `runs/ppo/stage_008/progress.csv` последняя строка учебного `rollout/success_rate` равна 0.97. Это не обычные проверки. В рецепте `configs/ppo_ur5e_cup_plate_early_ordinary_2env.json` у стадии `stage_000` указано `n_envs` 2.

Сбор демонстраций экспертом sha256 `16dbf64f3802b84daca925d7d27bbbcee262b35fa0eae66d37449dc04a97baa2` закончился 7 декабря 2026. `data/ur5e/cup_plate/train`: 100 успешных эпизодов из 100 попыток, seed 1000, 6322 кадра. `data/ur5e/cup_plate/val`: 20 успешных эпизодов из 20 попыток, seed 10000, 1259 кадров. Записанные примеры: train seed 1000, 61 кадр, success; train seed 1001, 62 кадра, success; val seed 10000, 64 кадра, success. Формат LeRobot v3. Видео демонстраций лежат в `data/ur5e/cup_plate/train/videos/` и `data/ur5e/cup_plate/val/videos/`.

## BC и сравнения

Потеря — средний квадрат ошибки действия. 30 эпох, seed 0. Лучший чекпоинт — эпоха с наименьшей val_mse. У всех трёх обучений ниже лучшей оказалась эпоха 30.

Паспорт, этап 4. Вопрос: одна ли доля успехов у RL, baseline и proprio на seed 50000, и чей val_mse ниже на одном val. Гипотеза: долю успехов смотрю отдельно от val_mse. Критерий: 50 эпизодов, seed 50000. Обучение: seed 0, 30 эпох.

| Модель | Данные | val_mse | Обычная проверка, 50 эпизодов, seed 50000 |
|---|---|---|---|
| `runs/ur5e/cup_plate/baseline`, только изображение, 7 декабря 2026, sha256 `764d97bf7d85c4f86804316531fe1e5a30ac1ed3e0fb8b5f42426828995d48d7` | train 100, val 20 | эпоха 30: train_mse 0.040199, val_mse 0.039514 | success_rate 1.0, 50 из 50, `runs/ur5e/cup_plate/bc_eval_baseline.json` |
| `runs/ur5e/cup_plate/proprio`, `--use-proprio`, sha256 `ec7974ec05dc81fe2a9805deb6649bd9b30eeccbb4ff0797654b25db73411751` | те же train и val | эпоха 30: train_mse 0.005648, val_mse 0.006634 | success_rate 1.0, 50 из 50, `runs/ur5e/cup_plate/bc_eval.json` |
| RL-эксперт 2env, sha256 `16dbf64f3802b84daca925d7d27bbbcee262b35fa0eae66d37449dc04a97baa2` | — | — | success_rate 1.0, 50 из 50 |

На одном и том же seed 50000 доля успехов у RL, baseline и proprio совпала: 50 из 50. val_mse у proprio ниже, чем у baseline, на одном и том же val. Отдельных видео неудач нет. В этих трёх проверках неуспешных эпизодов не было. Повтор той же proprio на seed 60000, 7 декабря 2026: success_rate 1.0, 50 из 50, `runs/ur5e/cup_plate/bc_eval_proprio_seed60000.json`.

Паспорт абляции, тот же этап 4. Вопрос: меняется ли доля успехов, если обучающих эпизодов 25% вместо 100%. Гипотеза: меняю только число эпизодов. Критерий: seed 0, 30 эпох, `--use-proprio`, тот же каталог val, проверка 50 эпизодов, seed 50000.

Абляция объёма. Менял один фактор: число обучающих эпизодов. Одинаковыми оставил seed 0, 30 эпох, `--use-proprio` и каталог val. `data/ur5e/cup_plate/train_25` — первые 25 целых эпизодов train, seeds 1000–1024, 1575 кадров. `runs/ur5e/cup_plate/proprio_25` закончилось 7 декабря 2026. Эпоха 30: train_mse 0.022787, val_mse 0.021485, sha256 `6903d55d715350d38ffc4ab5f38bdfd0dabc8b122b6e6cdd14fdf8adc5c0a08d`. Проверка 50 эпизодов, seed 50000: success_rate 1.0, 50 из 50, `runs/ur5e/cup_plate/bc_eval_proprio_25.json`. На исходной сцене 25% и 100% дали одну долю успехов 1.0. val_mse у 25% выше, чем у полной proprio: 0.021485 против 0.006634.

## Робастность

Три типа изменений, которые измерил, по одному за раз. Правила успеха не менял. Группы заданы в `configs/robustness_split.json` до этих проверок.

Обучение, банк `configs/aug_train_scenes.json`: цвет стола rgba `[0.45, 0.48, 0.42, 1.0]`, трение стола `[0.6, 0.01, 0.001]`, камера `overview` fovy `[56]`.

Выбор настроек: цвет rgba `[0.22, 0.35, 0.42, 1.0]`, трение `[0.3, 0.01, 0.001]`, fovy `[64]`. На BC до аугментаций измерил цвет и трение. Fovy 64 на BC не проверял.

Итоговая локальная сцена, не входившая в обучающий банк: освещение, `key_light` diffuse `[0.15, 0.15, 0.15]`, `spotlight` diffuse `[0.2, 0.2, 0.2]`.

Паспорт, этап 5. Вопрос: какое одно изменение сцены роняет долю успехов у старой proprio. Гипотеза: правила успеха те же, за раз один тип изменения. Критерий: 50 эпизодов, seed 50000, сравнение с исходной сценой.

Старая proprio, sha256 `ec7974ec05dc81fe2a9805deb6649bd9b30eeccbb4ff0797654b25db73411751`, 50 эпизодов, seed 50000:

| Сцена | Результат | Файл |
|---|---|---|
| исходная | 1.0, 50 из 50 | `runs/ur5e/cup_plate/bc_eval.json` |
| цвет rgba `[0.22, 0.35, 0.42, 1.0]` | 0.46, 23 из 50 | `runs/ur5e/cup_plate/bc_eval_robust_table_color.json` |
| трение `[0.3, 0.01, 0.001]` | 1.0, 50 из 50 | `runs/ur5e/cup_plate/bc_eval_robust_table_friction.json` |
| освещение, как выше | 1.0, 50 из 50 | `runs/ur5e/cup_plate/bc_eval_robust_light.json` |

В проверке цвета 27 неуспешных эпизодов. У всех failure `timeout`, у всех 1000 шагов. У 23 успешных эпизодов той же проверки длина от 62 до 982 шагов. Отдельных видео этих неудач нет: оценка записывалась без `--video-dir`.

Потом записал ту же proprio ещё раз. sha256 `ec7974ec05dc81fe2a9805deb6649bd9b30eeccbb4ff0797654b25db73411751`, 50 эпизодов, seed 50000, сцена `configs/robustness_select_table_color.json`. Закончил 7 декабря 2026. Файл результата `runs/ur5e/cup_plate/bc_eval_robust_table_color_videos.json`. Старый `bc_eval_robust_table_color.json` не заменял. В `runs/ur5e/cup_plate/videos_table_color_failures` 50 роликов: 23 успеха и 27 неудач. success_rate 0.46, 23 из 50.

Эксперт sha256 `16dbf64f3802b84daca925d7d27bbbcee262b35fa0eae66d37449dc04a97baa2` на вариантах банка, 50 эпизодов, seed 50000. Везде success_rate 1.0, 50 из 50:

- цвет rgba `[0.45, 0.48, 0.42, 1.0]`, `runs/ur5e/cup_plate/rl_eval_aug_train_color.json`
- трение `[0.6, 0.01, 0.001]`, `runs/ur5e/cup_plate/rl_eval_aug_train_friction.json`
- fovy `[56]`, `runs/ur5e/cup_plate/rl_eval_aug_train_camera.json`
- проверочный цвет rgba `[0.52, 0.50, 0.40, 1.0]`, `runs/ur5e/cup_plate/rl_eval_aug_val_color.json`
- проверочное трение `[0.8, 0.01, 0.001]`, `runs/ur5e/cup_plate/rl_eval_aug_val_friction.json`
- проверочный fovy `[52]`, `runs/ur5e/cup_plate/rl_eval_aug_val_camera.json`

Сбор тем же экспертом закончился 7 декабря 2026. `data/ur5e/cup_plate/augmented_train`, банк `configs/aug_train_scenes.json`: 100 успешных эпизодов из 100 попыток, seed 20000, 6353 кадра. `data/ur5e/cup_plate/augmented_val`, банк `configs/aug_val_scenes.json`: 20 успешных эпизодов из 20 попыток, seed 30000, 1253 кадра. Число обучающих демонстраций совпадает с первой proprio: 100.

BC `runs/ur5e/cup_plate/proprio_aug`, seed 0, 30 эпох, `--use-proprio`. Закончил 7 декабря 2026. Эпоха 30: train_mse 0.005876, val_mse 0.008848. sha256 `0a2e5474a9b3ae9581ca5cd3d5ec1d22fd59a8a70b27b5cc8ebd66c48c7f3322`. Этот val_mse посчитан на `augmented_val`, не на исходном val.

Паспорт, этап 6. Вопрос: другая ли доля успехов у proprio_aug, чем у старой proprio, на исходной сцене и на отложенном свете. Гипотеза: обучающих демонстраций столько же, 100, сравниваю аугментации, не объём. Критерий: 50 эпизодов, seed 50000. На цвете, где у старой 23 из 50, новую не проверял.

Та же модель, 50 эпизодов, seed 50000:

| Сцена | Результат | Файл |
|---|---|---|
| исходная | 1.0, 50 из 50 | `runs/ur5e/cup_plate/bc_eval_proprio_aug.json` |
| отложенное освещение | 1.0, 50 из 50 | `runs/ur5e/cup_plate/bc_eval_proprio_aug_light.json` |

На исходной сцене и на отложенном освещении старая proprio и proprio_aug дали одну долю: 50 из 50. Новая модель на цвете rgba `[0.22, 0.35, 0.42, 1.0]`, где старая proprio получила 23 из 50, не проверялась.

## Выводы

Обычная проверка выбрала эксперта 2env: 50 из 50 при пороге 0.8. Более ранние проверенные чекпоинты PPO на обычных эпизодах дали 0. На исходной сцене, seed 50000, RL, baseline, proprio, proprio на 25% данных и proprio_aug дали 50 из 50. На том же val proprio имеет val_mse 0.006634, baseline 0.039514, proprio на 25% данных 0.021485. Доля успехов при этом не разошлась.

Из трёх изменений, которые измерил на старой proprio, цвет стола дал 23 из 50. Трение и освещение — 50 из 50. 27 неудач цвета — timeout на шаге 1000. После аугментаций на исходной сцене и на отложенном освещении доля успехов осталась 50 из 50. Снижение val_mse у proprio относительно baseline не шло вместе с разной долей успехов на исходной сцене. Обе проверки были 50 из 50.

Видео этой проверки цвета лежат в `runs/ur5e/cup_plate/videos_table_color_failures`: 23 успеха и 27 неудач.

## Воспроизведение

Обычная проверка эксперта:

`python -m physical_ai.evaluate --robot ur5e --task cup_plate --kind rl --checkpoint runs/ppo_early_ordinary_2env/experts/ur5e/cup_plate/last.zip --episodes 50 --seed 50000 --out runs/ur5e/cup_plate/rl_eval_early_ordinary_2env.json`

BC, seed 0, 30 эпох:

`python -m physical_ai.bc --train-dir data/ur5e/cup_plate/train --val-dir data/ur5e/cup_plate/val --out runs/ur5e/cup_plate/baseline --epochs 30 --seed 0`

`python -m physical_ai.bc --train-dir data/ur5e/cup_plate/train --val-dir data/ur5e/cup_plate/val --out runs/ur5e/cup_plate/proprio --epochs 30 --use-proprio --seed 0`

`python -m physical_ai.bc --train-dir data/ur5e/cup_plate/augmented_train --val-dir data/ur5e/cup_plate/augmented_val --out runs/ur5e/cup_plate/proprio_aug --epochs 30 --use-proprio --seed 0`

Контрольные суммы моделей:

- RL `last.zip`: `16dbf64f3802b84daca925d7d27bbbcee262b35fa0eae66d37449dc04a97baa2`, рядом `last.json`
- BC baseline `best.ts`: `764d97bf7d85c4f86804316531fe1e5a30ac1ed3e0fb8b5f42426828995d48d7`, рядом `best.json`
- BC proprio `best.ts`: `ec7974ec05dc81fe2a9805deb6649bd9b30eeccbb4ff0797654b25db73411751`, рядом `best.json`
- BC после аугментаций `best.ts`: `0a2e5474a9b3ae9581ca5cd3d5ec1d22fd59a8a70b27b5cc8ebd66c48c7f3322`, рядом `best.json`

`submission.json` содержит одну пару `ur5e` / `cup_plate` и четыре модели: RL, BC-baseline, BC с проприоцепцией, BC с аугментациями. Пути в нём указывают на эти файлы.
