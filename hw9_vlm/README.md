# ДЗ9. Анекдот по картинке

В ноутбуке ответы на два вопроса про архитектуру и три заполненных блока кода. Есть выводы обучения и анекдоты до и после LoRA на кадре из фильма и кадре из аниме. [02_Домашняя_работа.ipynb](02_Домашняя_работа.ipynb)

Qwen3.5-0.8B обучалась один проход по 540 картинкам, батч 2, всего 270 шагов. LoRA с рангом 16 подключена к 48 проекциям MLP языковой части, это 3 538 944 обучаемых параметра. Запуск выполнен на H100 MIG с 9,75 GiB.

Для повтора распакуйте [материалы задания](https://drive.google.com/file/d/1kogS39kO_tKGnZ-2Xd9kZeuZL7G9wnjB/view) и замените исходный ноутбук выполненным из этой папки. Команды запускаются на Linux с NVIDIA GPU в папке, где лежат ноутбук и `materials/`.

```bash
python3.12 -m venv .venv
UV_LOCK_TIMEOUT=1800 uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m ipykernel install --user --name vlm-homework-23-11 --display-name "VLM homework"
```

Если `uv` недоступен, подойдёт `.venv/bin/python -m pip install -r requirements.txt`. В Jupyter выберите ядро **VLM homework** и выполните все ячейки.
