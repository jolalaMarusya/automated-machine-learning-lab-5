# Лабораторная № 5. ML-процесс от мониторинга до A/B-теста

Проект воспроизводит цикл переобучения модели кредитного скоринга. Airflow проверяет сдвиг данных, PyCaret сравнивает модели, MLflow хранит эксперименты и версии. Flask направляет заявки на Production или Staging. Решение о продвижении принимается после проверки на независимой выборке по заранее заданным критериям.

Фактические результаты, отчёт о проверках и материалы для защиты сохранены в проекте. [Краткий отчёт](SUMMARY.md), [проверки](reports/verified/verification.json), [результаты и снимки интерфейсов](reports/verified), [текст выступления](PRESENTATION.md), [PowerPoint](Laba5_ML_pipeline.pptx)

## Архитектура

```mermaid
flowchart LR
    Ref[Reference] --> Base[Logistic Regression]
    Base --> A[MLflow Production A]
    Ref --> PSI[Airflow проверяет PSI]
    Cur[Current Normal или Drift] --> PSI
    PSI -->|PSI ≤ 0.2| Skip[Пропустить обучение]
    PSI -->|PSI > 0.2 и новый пакет| PC[PyCaret выбирает модель по F1]
    PC --> Val[Независимая Validation]
    Val -->|Критерии выполнены| B[MLflow Staging B]
    Val -->|Критерии не выполнены| Stop[Сохранить причины]
    A --> API[Flask]
    B --> API
    Holdout[Отложенные заявки A/B Test] -->|HTTP без меток| API
    API --> Log[SQLite с предсказаниями]
    Holdout -->|Присоединить метки по request_id| Log
    Log --> Report[Метрики, статистика, решение]
    Report -->|Критерии выполнены| Promotion[B в Production, A в Archived]
```

Airflow 2.10.5 использует LocalExecutor и PostgreSQL 16.11. В отдельном Python-окружении работают PyCaret 3.3.2, MLflow 2.17.2, Flask 3.0.3, pandas 2.1.4, NumPy 1.26.4, scikit-learn 1.4.2 и SciPy 1.11.4. Оба окружения собираются на Python 3.11.14. ML-окружение собирается из [requirements.txt](requirements.txt), Airflow собирается с версиями из официального файла constraints. MLflow 2.17.2 поддерживает стадии Staging, Production и Archived. [Airflow 2.10.5](https://airflow.apache.org/docs/apache-airflow/2.10.5/howto/docker-compose/index.html), [PyCaret 3.3.2](https://pypi.org/project/pycaret/3.3.2/), [MLflow 2.17.2](https://pypi.org/project/mlflow/2.17.2/)

### Данные и разделение

German Credit, он же `credit-g` v1 из OpenML, содержит 1 000 размеченных заявок и 20 признаков. Семь признаков числовые, 13 категориальные. Целевая переменная кодируется как `good = 1` и `bad = 0`. Идентификатор исходной строки используется для аудита и сопоставления ответов. Модель получает только 20 признаков. [OpenML, набор 31](https://www.openml.org/d/31)

| Набор | Строк | Как используется |
|---|---:|---|
| Reference | 300 | Обучение Logistic Regression и опорное распределение PSI |
| Current Normal | 100 | Обычная стратифицированная выборка для мониторинга |
| Current Drift | 190 | Взвешенная выборка из отдельного пула для обучения кандидата |
| Validation | 100 | Оценка обеих версий перед регистрацией кандидата |
| A/B Test | 200 | Одна HTTP-заявка на объект, один прогноз для каждой заявки |
| Резерв | 110 | Остаток пула Current Drift |

При seed 42 сначала выделяются A/B Test, Validation, Reference и Current Normal. Из оставшегося пула выбираются 190 строк без возвращения. При возрасте от 31 года вес отбора равен 30, для остальных заявок вес равен 1. Возраст, остальные значения и исходные метки остаются исходными. Порог веса выбран для демонстрации измеримого сдвига по возрасту. Разбиение проверяется на пересечение идентификаторов и одинаковых строк признаков. Архив в [assets](assets) содержит проверенный кеш ответов OpenML для `fetch_openml("credit-g", version=1, as_frame=True)`. Подготовленные CSV и контрольные суммы записываются при первом запуске. Подробности источника в [assets/README.md](assets/README.md).

Logistic Regression обучается на Reference. Числа проходят импутацию и стандартизацию, категории проходят импутацию и one-hot-кодирование. PyCaret строит собственную предобработку на Current Drift, сравнивает Logistic Regression, Random Forest, Extra Trees и Decision Tree на трёх стратифицированных фолдах, затем обучает победителя на всей выборке Current Drift. Validation и A/B Test исключены из настройки предобработки, выбора и обучения алгоритмов.

### Мониторинг и допуск в Staging

PSI по `age` вычисляется по пяти интервалам с границами на квантилях Reference. Крайние интервалы открыты до бесконечности. К каждому счётчику прибавляется 0,5, после чего частоты нормируются. Формула `Σ (current_share − reference_share) × ln(current_share / reference_share)`. При `PSI > 0.2` DAG выбирает переобучение. SHA-256 отсортированного пакета защищает от повторного обучения на тех же размеченных строках, в том числе после перезапуска контейнеров.

Первый запуск регистрирует базовую модель в Production. Кандидат проходит независимую проверку при F1 ≥ 0,70, снижении F1 относительно текущей Production не более 0,08 и ROC-AUC ≥ 0,60. В Staging регистрируется полный пайплайн предобработки и модели. У повторной инициализации используется уже существующая версия Production.

## Системные требования и запуск

Нужен Docker Desktop с Docker Compose v2 и Linux-контейнерами. На Windows 11 используйте Docker Desktop с WSL 2. На macOS установите сборку Docker Desktop для своего процессора. На Apple Silicon используются Linux-образы ARM64, включать эмуляцию x86 не нужно. Дайте Docker не менее 4 ГБ памяти, при наличии ресурсов выделите 6 ГБ. Для образов и сборочного кеша оставьте около 10 ГБ диска. Доступ к сети нужен для первой загрузки зависимостей и образов. Датасет входит в проект. [Docker Desktop для Windows](https://docs.docker.com/desktop/setup/install/windows-install/), [Docker Desktop для macOS](https://docs.docker.com/desktop/setup/install/mac-install/)

В терминале откройте папку `laba 5`. Команды для macOS

```bash
cp .env.example .env
docker compose build mlflow airflow-init
docker compose up -d --wait --wait-timeout 240
docker compose exec api python -m scripts.demo
```

Команды для Windows 11 в PowerShell

```powershell
Copy-Item .env.example .env
docker compose build mlflow airflow-init
docker compose up -d --wait --wait-timeout 240
docker compose exec api python -m scripts.demo
```

При первом `up` контейнер `bootstrap` подготавливает данные, обучает базовую модель и назначает Production, а `airflow-init` создаёт таблицы Airflow и пользователя. Для повторной инициализации можно выполнить `docker compose exec api python -m src.initialize_model`. Запуски DAG, модели, эксперименты и журнал API сохраняются в именованных томах. Графики и таблицы записываются в папку `reports/` на компьютере.

| Компонент | Адрес при стандартной конфигурации                                                                   |
| --------- | ---------------------------------------------------------------------------------------------------- |
| Airflow   | [http://localhost:8085](http://localhost:8085), логин и пароль `lab5`                                |
| MLflow    | [http://localhost:5005](http://localhost:5005)                                                       |
| Flask     | [http://localhost:8005/status](http://localhost:8005/status), [health](http://localhost:8005/health) |

Порты настраиваются в `.env`. Внутри Compose сервисы обращаются к `http://mlflow:5000`, `http://airflow-webserver:8080` и `http://api:8000`. Flask слушает порт 8000 внутри контейнера. Начальное распределение сохраняется в SQLite при первом запуске, затем меняется через API.

## Airflow и MLflow вручную

1. В Airflow откройте `ml_retraining_pipeline` и выберите **Trigger DAG w/ config**. Для проверки без сдвига укажите `{"scenario":"normal"}`, для сдвига укажите `{"scenario":"drift"}`. При форме параметров выберите соответствующее значение поля `scenario`.
2. В **Grid** или **Graph** выберите нужный Run. Откройте логи `detect_drift` и `branch_on_drift`. В Normal видны PSI и `no_drift`, задачи обучения и регистрации пропущены. В Drift откройте дополнительно `train_candidate`, `validate_candidate` и `stage_candidate`.
3. DAG запускается ежедневно в 00:00 UTC. Для автоматического запуска применяется `DEFAULT_SCENARIO` из `.env`. Повторный запуск с тем же Drift-пакетом покажет `already_processed`.
4. В MLflow на вкладке **Experiments** откройте **Lab 5 / PyCaret**. В запусках `compare_models` доступны метрики и гиперпараметры алгоритмов. В **Candidate / refitted pipeline** есть таблица сравнения, артефакт модели и метрики Validation. На вкладке **Models** откройте **credit_scoring_model**, чтобы увидеть стадии. Выключите переключатель **New model registry UI** над таблицей **Versions** и подтвердите **Disable**, чтобы увидеть столбец **Stage**. [Снимок реестра](reports/verified/mlflow_registry.png)

Команды для macOS

```bash
docker compose exec airflow-scheduler airflow dags trigger --run-id manual-normal --conf '{"scenario":"normal"}' ml_retraining_pipeline
docker compose exec airflow-scheduler airflow dags trigger --run-id manual-drift --conf '{"scenario":"drift"}' ml_retraining_pipeline
```

Команды для PowerShell

```powershell
docker --% compose exec airflow-scheduler airflow dags trigger --run-id manual-normal --conf "{\"scenario\":\"normal\"}" ml_retraining_pipeline
docker --% compose exec airflow-scheduler airflow dags trigger --run-id manual-drift --conf "{\"scenario\":\"drift\"}" ml_retraining_pipeline
```

При повторном ручном запуске через CLI используйте новый `--run-id`. Для уже обработанного пакета Drift сработает защита от повторного обучения. Если проверка Validation завершилась отказом, скрипт `demo` покажет результаты проверок и завершится до начала основного A/B-теста.

## Flask и переключение трафика

| Метод | URL        | Назначение                                                      |
| ----- | ---------- | --------------------------------------------------------------- |
| GET   | `/health`  | Проверка загрузки модели Production                             |
| GET   | `/status`  | Версии A и B, заданные и действующие доли, активный эксперимент |
| POST  | `/predict` | Прогноз по `user_id` и объекту `features`                       |
| POST  | `/traffic` | Запись доли B, целое `b_percent` от 0 до 100                    |

Файл [predict.example.json](assets/predict.example.json) содержит готовый корректный запрос из Current Normal. Ответ прогноза содержит `request_id`, группу, номер версии, метку `good` или `bad`, вероятность класса `good` и идентификатор эксперимента, если запрос входит в эксперимент. Маршрут пользователя определяется по SHA-256 от `user_id`. Пайплайны кешируются по номеру версии, стадии реестра перепроверяются раз в три секунды по умолчанию. При пустой Staging действуют 100/0.

Команды для macOS

```bash
curl -fsS http://localhost:8005/status
curl -fsS http://localhost:8005/predict -H 'Content-Type: application/json' --data-binary @assets/predict.example.json
curl -fsS http://localhost:8005/traffic -H 'Content-Type: application/json' --data '{"b_percent":50}'
curl -fsS http://localhost:8005/traffic -H 'Content-Type: application/json' --data '{"b_percent":30}'
```

Команды для PowerShell

```powershell
Invoke-RestMethod http://localhost:8005/status
Invoke-RestMethod http://localhost:8005/predict -Method Post -ContentType 'application/json' -InFile 'assets/predict.example.json'
Invoke-RestMethod http://localhost:8005/traffic -Method Post -ContentType 'application/json' -Body (@{b_percent=50} | ConvertTo-Json)
Invoke-RestMethod http://localhost:8005/traffic -Method Post -ContentType 'application/json' -Body (@{b_percent=30} | ConvertTo-Json)
```

Для схем A/B 100/0, 70/30, 50/50, 30/70, 0/100 передайте `b_percent` соответственно 0, 30, 50, 70, 100. Ошибки формата возвращают JSON и HTTP 400, конфликты идентификатора или активного эксперимента дают 409, сбой модели даёт 503. В SQLite таблица `http_requests` сохраняет обращения ко всем маршрутам, таблица `predictions` сохраняет признаки, предсказания, использованные версии, группу, время, длительность и эксперимент. Повтор того же запроса с прежним `request_id` возвращает записанный результат.

## Проведение и интерпретация A/B-теста

Можно запустить шаги отдельно после появления версии Staging. Сначала установите долю 50/50 через `POST /traffic`. Затем выполните команды на любой из двух ОС.

```bash
docker compose exec api python -m scripts.simulate_traffic --experiment-id lab5-credit-ab
docker compose exec api python -m src.ab_analysis lab5-credit-ab
docker compose exec api python -m src.promotion lab5-credit-ab
```

Симулятор отправляет 200 уникальных запросов по сети, фиксирует версии и доли в таблице `experiments` и присоединяет истинный класс по идентификатору запроса после прогноза. Во время эксперимента изменение доли возвращает 409. Технические примеры для 50/50 и 70/30 в `demo` используют Current Normal и не входят в эти 200 заявок. При прерывании повтор команды с тем же идентификатором продолжает сбор. Один пакет A/B Test можно использовать для одного эксперимента в этом экземпляре SQLite. После завершения трафик возвращается к 100/0. При окончательной остановке незавершённого эксперимента используйте `docker compose exec api python -m scripts.simulate_traffic --experiment-id lab5-credit-ab --abort`.

В `reports/ab/lab5-credit-ab/` сохраняются `ab_metrics.csv`, `ab_metrics.json` и три PNG. Метрики положительного класса рассчитаны для `good`. ROC-AUC использует вероятности. Матрицы ошибок читаются в порядке `bad`, `good` по обеим осям. Задержка измеряется внутри Flask до записи результата в SQLite, включая проверку входа, маршрутизацию и вычисление прогноза. Постоянные накладные расходы HTTP на стороне клиента в эту величину не входят.

- Доля одобрений показывает частоту предсказания `good` по формуле `(TP + FP) / N`.
- Доля корректных заявок равна Accuracy, то есть `(TP + TN) / N`.
- Частота ошибочных одобрений среди реально плохих заявок равна `FP / (FP + TN)`. Recall для `bad` равен `TN / (TN + FP)`.
- Доля плохих заявок среди предсказанных одобрений равна `FP / (TP + FP)`.

Проверка Accuracy сравнивает таблицу «верно/ошибка» в группах A и B. Применяется двусторонний χ²-тест Пирсона без поправки при всех ожидаемых частотах от 5. При малых частотах применяется точный тест Фишера. В отчёте есть интервалы Уилсона для Accuracy и Recall класса `bad`, интервал Ньюкомба для разности Accuracy B − A и, при достаточной вариации задержки, p-value теста Уэлча для среднего времени. Основной уровень значимости α = 0,05.

Для promotion требуется минимум 40 объектов в каждой группе, отсутствие ошибок API в эксперименте, F1(B) > F1(A), Accuracy(B) > Accuracy(A) и `p < 0.05`. Дополнительно допустимо снижение Recall класса `bad` и увеличение доли плохих среди одобрений максимум на 5 процентных пунктов каждое. Политика сохраняется в момент старта эксперимента. `decision.json` фиксирует выполненное действие и причины. При promotion MLflow архивирует старую Production, Flask обновляет кеш и использует новую Production для 100% трафика. Версия в Archived остаётся доступной в Registry для отката через интерфейс MLflow.

Проверка представляет собой офлайн-имитацию на размеченных данных с настоящими HTTP-запросами. У сравнения около 100 наблюдений на группу, поэтому интервал разности может быть широким. Применение выводов ограничено учебным датасетом и способом имитации дрифта.

## Структура

| Путь | Содержимое |
|---|---|
| `dags/ml_retraining_pipeline.py` | Расписание и условные ветви Airflow |
| `src/prepare_data.py`, `src/initialize_model.py` | Кеш, разбиения, базовая модель |
| `src/drift_detection.py`, `src/retraining.py`, `src/automl_train.py` | PSI, переобучение и проверка кандидата |
| `src/model_registry.py` | Регистрация, загрузка версий и стадии |
| `app.py`, `src/ab_store.py` | Flask, кеш и SQLite |
| `scripts/simulate_traffic.py`, `scripts/demo.py` | HTTP-заявки и полный сценарий |
| `src/ab_analysis.py`, `src/promotion.py`, `tests/` | Статистика, решение и проверки |
| `reports/verified/` | Сохранённые результаты проверенного прогона |

## Проверки, остановка и типичные ошибки

```bash
docker compose config -q
docker compose ps -a
docker compose exec airflow-scheduler airflow dags list-import-errors
docker compose exec airflow-scheduler airflow dags list
docker compose exec airflow-scheduler /opt/airflow-venv/bin/python -m pip check
docker compose exec api python -m pip check
docker compose exec api python -m pytest -q
```

- Если порт занят, измените `AIRFLOW_PORT`, `MLFLOW_PORT` или `API_PORT` в `.env` и повторите `docker compose up -d`.
- Если сервис не готов, проверьте `docker compose logs bootstrap mlflow airflow-init airflow-scheduler api`. Контейнеры `bootstrap` и `airflow-init` завершаются с кодом 0 после инициализации.
- Если MLflow показывает прежнюю стадию, обновите страницу **Models**. Для немедленной перепроверки в Flask откройте `/status?refresh=1`.
- Если в DAG есть отложенный retry или провал, откройте лог конкретной задачи. Повторно запущенный DAG использует уже сохранённое обучение для совпавшего пакета. Для нового разбиения измените `RANDOM_STATE` только в отдельном эксперименте с отдельными томами.
- Если первый запуск Docker медленный, увеличьте лимит памяти и дождитесь появления статуса healthy. На рабочей станции с занятыми портами можно использовать другие порты хоста без изменений межконтейнерных адресов.

Выполните `docker compose down`, чтобы остановить стек с сохранением состояния. Повторно запустите стек командой `docker compose up -d --wait --wait-timeout 240`. Для чистого прогона остановите старый стек, откройте отдельную копию проекта и запустите `docker compose -p lab5-repeat up -d --wait`. Новое имя отделит тома, а отдельная папка сохранит вывод каждого прогона. Снимок в `reports/verified/` можно открывать отдельно.

## Как продемонстрировать лабораторную преподавателю

1. Поднимите стек, запустите `docker compose exec api python -m scripts.demo`. Покажите `docker compose ps -a`.
2. Откройте Airflow. В Normal покажите зелёные задачи загрузки и анализа, ветку переобучения в состоянии skipped. В Drift покажите PSI в логе, результаты сравнения моделей, проверку кандидата и номер зарегистрированной версии.
3. Откройте MLflow **Experiments**, затем **Models**. Покажите четыре алгоритма, таблицу сравнения, `validation.json` и версии со стадиями.
4. В Flask вызовите `POST /traffic` с 50 и с 30, посмотрите `/status` и запросите прогноз с одним `user_id` несколько раз при фиксированной доле.
5. Откройте таблицу A/B и PNG из `reports/ab/lab5-credit-ab/`. Назовите фактическое число заявок в каждой группе, F1, Accuracy, Recall для `bad`, p-value и интервал разности. Завершите файлом `decision.json`. Для защиты можно использовать готовые слайды и текст выступления.

## Git и публичный репозиторий

Заведите отдельный репозиторий GitHub для лабораторной. Локальные тома Docker, `.env`, логи запросов, модели и кеш подготовленных таблиц исключены из Git. В репозитории сохраняется публичный 22-КБ снимок OpenML и агрегированные результаты. При необходимости перед первым запуском передайте `GIT_COMMIT` через окружение или `.env`. При отсутствии доступного Git-хэша эксперимент получает SHA-256 исходных модулей.

```bash
git init -b main
git add .
git status --short
git commit -m "Complete ML retraining and A/B testing lab"
git remote add origin https://github.com/<account>/<repository>.git
git push -u origin main
```

Выполняйте последние две команды после создания публичного репозитория в своём аккаунте GitHub.

## Чек-лист задания

| Критерий | Где проверить |
|---|---|
| Переобучение лишь при превышении порога | В Airflow сравнить Normal, Drift и повтор Drift |
| Автоматические setup, compare_models, save_model | Лог `train_candidate`, таблица CV, артефакт `model` |
| Метрики, гиперпараметры, модели и стадии | MLflow **Experiments** и **Models** |
| Деление трафика и журнал с версиями | Flask `/status`, `/traffic`, SQLite и `ab_metrics.json` |
| Сравнение качества, статистика и контроль качества скоринга | `ab_metrics.csv`, PNG и `decision.json` |
| Обе ветки promotion | Тесты с отдельным SQLite Registry |
| Управление кодом и настройками | Git, `.gitignore`, `.env.example` |
| Материалы для защиты | `PRESENTATION.md` и готовый PowerPoint |
| Публичный репозиторий | Раздел «Git и публичный репозиторий» |
