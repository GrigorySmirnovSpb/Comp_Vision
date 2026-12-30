"""Интерактивный интерфейс для Google Colab на ipywidgets.

В Colab нельзя надёжно использовать input() после вывода картинки, поэтому
выбор функции и действия с результатом выполняются кнопками и списками.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import clear_output, display

import opencv_tasks as tasks
from main import OPERATIONS, comparison_figure, output_path_next_to


def _parameter_controls(number: int, image: np.ndarray):
    """Создаёт виджеты параметров для выбранной операции."""
    height, width = image.shape[:2]
    items: list[widgets.Widget] = []
    getters: dict[str, Callable[[], Any]] = {}

    def add(widget: widgets.Widget, key: str, converter: Callable[[Any], Any] = lambda value: value):
        items.append(widget)
        getters[key] = lambda: converter(widget.value)

    if number in (1, 2):
        add(widgets.IntSlider(value=1000, min=100, max=5000, step=100,
                              description="Точек:"), "n_features")
    elif number == 3:
        add(widgets.IntSlider(value=50, min=0, max=255, description="Нижний:"), "low")
        add(widgets.IntSlider(value=150, min=0, max=255, description="Верхний:"), "high")
    elif number == 9:
        add(widgets.IntText(value=width // 2, description="X точки:"), "x")
        add(widgets.IntText(value=height // 2, description="Y точки:"), "y")
    elif number == 11:
        add(widgets.IntSlider(value=40, min=-255, max=255, description="Яркость:"), "value")
    elif number == 12:
        add(widgets.FloatSlider(value=1.4, min=0.1, max=5.0, step=0.1,
                                description="Контраст:"), "factor")
    elif number == 13:
        add(widgets.FloatSlider(value=1.5, min=0.1, max=5.0, step=0.1,
                                description="Гамма:"), "gamma")
    elif number in (15, 16):
        add(widgets.FloatSlider(value=1.15, min=0.5, max=2.0, step=0.05,
                                description="Сила:"), "amount")
    elif number == 17:
        add(widgets.Dropdown(
            options=["JET", "HSV", "RAINBOW", "AUTUMN", "COOL", "HOT", "OCEAN", "WINTER"],
            value="JET", description="Палитра:",
        ), "palette")
        add(widgets.Text(value="", description="Шаблон:", placeholder="путь к картинке (необязательно)"),
            "template")
    elif number == 18:
        add(widgets.IntSlider(value=127, min=0, max=255, description="Порог:"), "threshold")
        add(widgets.Dropdown(options=["binary", "binary_inv", "otsu"], value="binary",
                             description="Метод:"), "method")
    elif number == 19:
        add(widgets.IntSlider(value=127, min=0, max=255, description="Порог:"), "threshold")
    elif number == 20:
        add(widgets.Dropdown(options=["sobel", "laplacian"], value="sobel",
                             description="Фильтр:"), "method")
    elif number == 21:
        add(widgets.IntSlider(value=7, min=1, max=31, step=2, description="Ядро:"), "kernel")
        add(widgets.Dropdown(options=["gaussian", "median", "average"], value="gaussian",
                             description="Метод:"), "method")
    elif number in (22, 23):
        add(widgets.FloatSlider(value=0.1, min=0.01, max=0.49, step=0.01,
                                description="Радиус:"), "cutoff")
    elif number in (24, 25):
        add(widgets.IntSlider(value=5, min=1, max=31, step=2, description="Ядро:"), "kernel_size")
        add(widgets.IntSlider(value=1, min=1, max=10, description="Итераций:"), "iterations")

    if not items:
        items.append(widgets.HTML("<i>У этой функции нет параметров.</i>"))

    def get_kwargs() -> dict[str, Any]:
        values = {key: getter() for key, getter in getters.items()}
        if number == 9:
            values = {"angle": 30, "center": (values.pop("x"), values.pop("y"))}
        if number == 17 and values.get("template", "").strip():
            values["palette"] = tasks.read_image(Path(values["template"].strip()))
            values.pop("template", None)
        else:
            values.pop("template", None)
        if number == 3 and values["high"] < values["low"]:
            raise ValueError("Верхний порог должен быть не меньше нижнего")
        return values

    return widgets.VBox(items), get_kwargs


def run_colab_ui(initial_path: Path) -> Path:
    """Показывает интерфейс обработки и возвращает путь итогового PNG."""
    original_path = Path(initial_path)
    current = tasks.read_image(original_path)
    destination = output_path_next_to(original_path)
    state: dict[str, Any] = {"current": current, "result": None, "title": ""}

    operation = widgets.Dropdown(
        options=[(f"{item.number}. {item.title}", item.number) for item in OPERATIONS],
        value=1,
        description="Функция:",
        layout=widgets.Layout(width="100%"),
    )
    parameters = widgets.VBox([])
    preview = widgets.Output()
    status = widgets.HTML()
    apply_button = widgets.Button(description="Применить функцию", button_style="primary")
    actions = widgets.HBox([], layout=widgets.Layout(display="none"))

    def rebuild_parameters(*_):
        controls, get_kwargs = _parameter_controls(operation.value, state["current"])
        parameters.children = (controls,)
        parameters._get_kwargs = get_kwargs  # type: ignore[attr-defined]

    operation.observe(rebuild_parameters, names="value")
    rebuild_parameters()

    def reset(message: str) -> None:
        with preview:
            clear_output(wait=True)
        actions.layout.display = "none"
        operation.disabled = False
        apply_button.disabled = False
        status.value = f"<b>{message}</b>"

    def show_result() -> None:
        figure = comparison_figure(state["current"], state["result"], state["title"])
        try:
            with preview:
                clear_output(wait=True)
                display(figure)
        finally:
            plt.close(figure)

    def apply_operation(_=None) -> None:
        selected = next(item for item in OPERATIONS if item.number == operation.value)
        try:
            kwargs = parameters._get_kwargs()  # type: ignore[attr-defined]
            result = selected.function(state["current"], **kwargs)
            tasks.validate_image(result)
        except Exception as error:
            status.value = f"<b style='color:#b00020'>Ошибка: {error}</b>"
            return
        state["result"] = result
        state["title"] = selected.title
        show_result()
        actions.layout.display = "flex"
        operation.disabled = True
        apply_button.disabled = True
        status.value = "<b>Сравнение выше. Выберите, что сделать с результатом.</b>"

    def accept_and_continue(_=None) -> None:
        state["current"] = state["result"]
        reset("Результат применён. Выберите следующую функцию.")

    def revert_and_continue(_=None) -> None:
        reset("Оставлено предыдущее изображение. Выберите другую функцию.")

    def save_and_continue(_=None) -> None:
        state["current"] = state["result"]
        tasks.save_image(destination, state["current"])
        reset(f"Сохранено в {destination.name}. Можно продолжать.")

    def finish(apply_result: bool) -> None:
        if apply_result:
            state["current"] = state["result"]
        tasks.save_image(destination, state["current"])
        with preview:
            clear_output(wait=True)
        actions.layout.display = "none"
        operation.disabled = True
        apply_button.disabled = True
        status.value = f"<b>Готово: {destination}</b>"
        download = widgets.Button(description="Скачать PNG", button_style="success")

        def download_file(_=None):
            from google.colab import files

            files.download(str(destination))

        download.on_click(download_file)
        display(download)

    apply_button.on_click(apply_operation)
    buttons = [
        widgets.Button(description="Применить и продолжить", button_style="success"),
        widgets.Button(description="Оставить и продолжить"),
        widgets.Button(description="Сохранить и продолжить", button_style="info"),
        widgets.Button(description="Применить и завершить", button_style="success"),
        widgets.Button(description="Оставить и завершить"),
    ]
    buttons[0].on_click(accept_and_continue)
    buttons[1].on_click(revert_and_continue)
    buttons[2].on_click(save_and_continue)
    buttons[3].on_click(lambda _: finish(True))
    buttons[4].on_click(lambda _: finish(False))
    actions.children = tuple(buttons)

    display(widgets.VBox([
        widgets.HTML(f"<b>Исходное изображение:</b> {original_path}"),
        operation, parameters, apply_button, status, preview, actions,
    ]))
    return destination
