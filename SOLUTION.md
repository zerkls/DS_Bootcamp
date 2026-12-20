# Запуск решения

Положите `train.csv.gz` и `test.csv.gz` в корень проекта.

Создайте окружение и установите зависимости:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Запустите финальное обучение и формирование ответа:

```bash
python make_submission.py
```

После выполнения появятся файлы `submission.csv` и `submission-top10.txt`.

Для запуска тестов используйте:

```bash
python -m unittest discover -s tests -v
```

Для повторной проверки модели на временной выборке используйте:

```bash
python train_model.py
```
