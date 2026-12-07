# Computer Graphics Course

Лабораторные работы по курсу «Компьютерная графика» (ФПМИ БГУ, 2026).

**Студент:** Гавриленко Матвей Андреевич, группа 3  
**Преподаватель:** Кулинкович Виктория Александровна, старший преподаватель кафедры компьютерных технологий и систем

---

## Лабораторные работы

| № | Тема | Технологии |
|---|---|---|
| 1 | [Цветовые модели: CMYK ↔ RGB ↔ HLS](./lab-01-color-models) | HTML, CSS, JavaScript |
| 2 | [Обработка изображений: контраст и порядковые статистики](./lab-02-image-processing) | Python, Tkinter, OpenCV |
| 3 | [Базовые растровые алгоритмы: ЦДА, Брезенхем, Кастла–Питвея, Ву](./lab-03-rasterization) | HTML, CSS, JavaScript (Canvas) |
| 4 | [Отсечение: Лианг–Барски, Сазерленд–Ходжман](./lab-04-clipping) | HTML, CSS, JavaScript (Canvas) |

Веб-версии (GitHub Pages):
[Lab 1](https://m-gavr.github.io/Computer-Graphics-Course/lab-01-color-models/lab-01-color-models.html) ·
[Lab 3](https://m-gavr.github.io/Computer-Graphics-Course/lab-03-rasterization/lab-03-rasterization.html) ·
[Lab 4](https://m-gavr.github.io/Computer-Graphics-Course/lab-04-clipping/lab-04-clipping.html)

---

## Лекционные материалы

Полные конспекты лекций — в папке [`docs/`](./docs).  
Оглавление с описанием тем — в [`docs/README.md`](./docs/README.md).

---

## Структура репозитория

```
lab-NN-<тема>/
├── README.md                    — описание, формулы, запуск
├── lab-NN-<тема>.pdf            — текст задания
├── lab-NN-<тема>.html | .py     — приложение
├── requirements.txt             — зависимости Python (Lab 2)
├── *.jpeg | *.png               — тестовые изображения (Lab 2)
├── report-lab-NN-<тема>.tex     — исходник отчёта (LaTeX)
├── img/                         — иллюстрации к отчёту
├── examples/                    — примеры входных данных (Lab 4)
└── report-lab-NN-<тема>.pdf     — отчёт
docs/                            — конспекты лекций
```

Инструкции по запуску, описание методов и формулы — в `README.md` внутри каждой папки.
