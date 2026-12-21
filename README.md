# AUTOBAHN / SEARCH

Тема: «Реализация векторного поиска ближайших соседей (pgvector, HNSW) для семантического поиска по эмбеддингам в PostgreSQL».

## Реализация

PostgreSQL 17 + pgvector, multilingual-e5-small (384 координаты, L2-нормализация, passage:/query:), косинусное расстояние `<=>`, точный поиск и HNSW. Flask/HTML/CSS/JS. Каталог: 200 модификаций шести марок. Текст всегда преобразуется в вектор; SQL-фильтры задаются вручную. Пустой запрос — обычный каталог. Сортировка непустого запроса переставляет только найденный top-K.

## Запуск исходников

1. Установите Python 3.11 x64, PostgreSQL 17 и серверное расширение pgvector (https://github.com/pgvector/pgvector). Python-пакет pgvector не заменяет расширение PostgreSQL.
2. Создайте пустую БД german_car_search. Импортируйте схему и каталог: `psql -h 127.0.0.1 -U postgres -d german_car_search -v ON_ERROR_STOP=1 -f database.sql`. Не импортируйте поверх существующей БД.
3. PowerShell: `py -3.11 -m venv .venv`; `& .\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Версии из исходного Windows x64 окружения; на других платформах установка PyTorch может отличаться. Первоначально нужна сеть.
4. `& .\.venv\Scripts\python.exe load_benchmark.py` — создаёт 30 000 тестовых векторов (seed 42) в пустой тестовой таблице. `& .\.venv\Scripts\python.exe benchmark.py` — повтор эксперимента (seed 2026), сохраняет новый CSV. Исходные замеры — results/benchmark_original.csv.
5. `& .\.venv\Scripts\python.exe app.py`, введите пароль, откройте http://127.0.0.1:5000. После загрузки модели можно выставить HF_HUB_OFFLINE=1. AUTOBAHN_DB_HOST/PORT/NAME/USER задают параметры подключения (по умолчанию localhost/5432/german_car_search/postgres), AUTOBAHN_MODEL — локальную папку модели.

## Эксперимент

30 запросов на режим, 3 прогревочных; клиентская задержка получения ID без работы модели. Exact — эталон top-10; HNSW подтверждается EXPLAIN. Recall@10 — доля общих ID в двух top-10; не мера смысловой релевантности. Медиана, P95 и ускорение вычисляются из CSV. На высоких ef_search преимущество по скорости может исчезать; случайные векторы не моделируют распределение автомобильных эмбеддингов. results/catalog_check.json — проверка каталога. results/corpus_final_summary.json и corpus_final_trials.csv — дополнительная диагностика формата описаний на 27 запросах, с редакционными метками, не независимый тест.

## Данные

Источники: source_url, semantic_source_url, performance_source_url, performance_note в БД. Исходный каталог: https://github.com/gor3a/vehicle-makes-models/releases/tag/v1.0.3 и страницы производителей. Не все характеристики независимо проверены; неизвестные значения NULL. Фото: static/images/ATTRIBUTION.txt. Модель: https://huggingface.co/intfloat/multilingual-e5-small. Семантический поиск не гарантирует строгие условия и числовой максимум. Используйте ручные фильтры. После изменения embedding_text выполните embed_cars.py --all для пересчёта векторов.

## Лицензия данных

Адаптированный автомобильный каталог распространяется по ODbL 1.0. Источник, изменения, лицензии и атрибуция: [DATA_LICENSE.md](DATA_LICENSE.md).
