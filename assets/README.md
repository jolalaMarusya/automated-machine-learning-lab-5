# Источник данных

`credit-g-openml-cache.zip` содержит публичный снимок German Credit, OpenML dataset 31, версия 1. OpenML помечает набор как Public. Данные подготовлены Хансом Хофманном и опубликованы в UCI. Архив содержит ARFF и четыре небольших JSON-ответа API OpenML в gzip-формате кеша scikit-learn. Модуль подготовки распаковывает их в локальный кеш и вызывает `fetch_openml`. [Карточка OpenML](https://www.openml.org/d/31), [карточка UCI Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)

SHA-256 исходного ARFF после распаковки: `768be84ef749110d5fcac109a6541f2df190e8c6987e1dc432c0a4f29d0642f5`. MD5 совпадает с метаданными OpenML: `9a475053fed0c26ee95cd4525e50074c`.

`predict.example.json` содержит одну заявку из Current Normal для проверки контракта Flask.
