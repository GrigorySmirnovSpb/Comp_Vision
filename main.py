from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

import opencv_tasks as tasks


Image = np.ndarray
Reader = Callable[[str], str]
Emitter = Callable[[str], None]
Preview = Callable[[np.ndarray, np.ndarray, str, Path], None]


@dataclass(frozen=True)
class Operation:
    """Одна функция меню и способ запроса её параметров."""

    number: int
    title: str
    function: Callable[..., np.ndarray]
    configure: Callable[[Reader, Image], dict[str, Any]] | None = None

    def apply(self, image: Image, ask: Reader) -> Image:
        parameters = self.configure(ask, image) if self.configure else {}
        return self.function(image, **parameters)


def ask_int(
    ask: Reader,
    prompt: str,
    default: int,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Запрашивает целое число, повторяя попытку при ошибке."""
    while True:
        raw = ask(f"{prompt} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Введите целое число.")
            continue
        if minimum is not None and value < minimum:
            print(f"Значение должно быть не меньше {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"Значение должно быть не больше {maximum}.")
            continue
        return value


def ask_float(
    ask: Reader,
    prompt: str,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
    *,
    exclusive_minimum: bool = False,
) -> float:
    """Запрашивает число с плавающей точкой."""
    while True:
        raw = ask(f"{prompt} [{default:g}]: ").strip()
        if not raw:
            return default
        try:
            value = float(raw.replace(",", "."))
        except ValueError:
            print("Введите число.")
            continue
        too_small = minimum is not None and (
            value <= minimum if exclusive_minimum else value < minimum
        )
        if minimum is not None and too_small:
            comparison = "больше" if exclusive_minimum else "не меньше"
            print(f"Значение должно быть {comparison} {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"Значение должно быть не больше {maximum}.")
            continue
        return value


def ask_choice(ask: Reader, prompt: str, choices: tuple[str, ...], default: str) -> str:
    """Запрашивает один из вариантов без учёта регистра."""
    normalized = {choice.lower(): choice for choice in choices}
    while True:
        raw = ask(f"{prompt} [{'/'.join(choices)}; по умолчанию {default}]: ").strip().lower()
        value = raw or default.lower()
        if value in normalized:
            return normalized[value]
        print(f"Доступные варианты: {', '.join(choices)}.")


def int_parameter(name: str, prompt: str, default: int, minimum: int = 1) -> Callable:
    def configure(ask: Reader, image: Image) -> dict[str, Any]:
        return {name: ask_int(ask, prompt, default, minimum=minimum)}

    return configure


def float_parameter(
    name: str,
    prompt: str,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> Callable:
    def configure(ask: Reader, image: Image) -> dict[str, Any]:
        return {
            name: ask_float(ask, prompt, default, minimum=minimum, maximum=maximum)
        }

    return configure


def configure_rotation(ask: Reader, image: Image) -> dict[str, Any]:
    height, width = image.shape[:2]
    print(f"Размер изображения: {width}×{height}. Центр: ({width / 2:g}, {height / 2:g}).")
    raw_x = ask("X точки поворота [центр]: ").strip()
    raw_y = ask("Y точки поворота [центр]: ").strip()
    if not raw_x and not raw_y:
        return {"angle": 30, "center": None}
    while True:
        try:
            x = float(raw_x.replace(",", ".")) if raw_x else width / 2
            y = float(raw_y.replace(",", ".")) if raw_y else height / 2
        except ValueError:
            print("Координаты должны быть числами.")
            raw_x = ask("X точки поворота [центр]: ").strip()
            raw_y = ask("Y точки поворота [центр]: ").strip()
            continue
        return {"angle": 30, "center": (x, y)}


def configure_brightness(ask: Reader, image: Image) -> dict[str, Any]:
    value = ask_int(ask, "Изменение яркости", 40, minimum=-255, maximum=255)
    return {"value": value}


def configure_canny(ask: Reader, image: Image) -> dict[str, Any]:
    low = ask_int(ask, "Нижний порог Canny", 50, minimum=0, maximum=255)
    high = ask_int(ask, "Верхний порог Canny", 150, minimum=low, maximum=255)
    return {"low": low, "high": high}


def configure_palette(ask: Reader, image: Image) -> dict[str, Any]:
    raw = ask("Палитра (JET, HSV, RAINBOW...) или путь к изображению-шаблону [JET]: ").strip()
    if not raw:
        return {"palette": "JET"}
    path = Path(raw.strip('"').strip("'")).expanduser()
    if path.is_file():
        return {"palette": tasks.read_image(path)}
    return {"palette": raw}


def configure_binarize(ask: Reader, image: Image) -> dict[str, Any]:
    method = ask_choice(ask, "Метод", ("binary", "binary_inv", "otsu"), "binary")
    threshold = ask_int(ask, "Порог", 127, minimum=0, maximum=255)
    return {"threshold": threshold, "method": method}


def configure_filtered_contours(ask: Reader, image: Image) -> dict[str, Any]:
    method = ask_choice(ask, "Фильтр", ("sobel", "laplacian"), "sobel")
    return {"method": method}


def configure_blur(ask: Reader, image: Image) -> dict[str, Any]:
    method = ask_choice(ask, "Размытие", ("gaussian", "median", "average"), "gaussian")
    kernel = ask_int(ask, "Размер ядра", 7, minimum=1)
    return {"kernel": kernel, "method": method}


def configure_morphology(ask: Reader, image: Image) -> dict[str, Any]:
    kernel = ask_int(ask, "Размер ядра", 5, minimum=1)
    iterations = ask_int(ask, "Число итераций", 1, minimum=1)
    return {"kernel_size": kernel, "iterations": iterations}


def configure_fourier(ask: Reader, image: Image) -> dict[str, Any]:
    cutoff = ask_float(
        ask, "Радиус фильтра", 0.1, minimum=0.0, maximum=0.49,
        exclusive_minimum=True,
    )
    return {"cutoff": cutoff}


def apply_palette_or_template(image: Image, palette: str | np.ndarray) -> Image:
    """Применяет палитру или переносит цвета из изображения-шаблона."""
    if isinstance(palette, np.ndarray) and palette.ndim == 3:
        return tasks.transfer_palette_from_template(image, palette)
    return tasks.apply_palette(image, palette)


OPERATIONS = [
    Operation(1, "ORB — ключевые точки", tasks.orb_features,
              int_parameter("n_features", "Максимум точек ORB", 1000)),
    Operation(2, "SIFT — ключевые точки", tasks.sift_features,
              int_parameter("n_features", "Максимум точек SIFT", 1000)),
    Operation(3, "Кэнни — границы", tasks.canny_edges, configure_canny),
    Operation(4, "Оттенки серого", tasks.grayscale),
    Operation(5, "Цветовая модель HSV", tasks.to_hsv),
    Operation(6, "Отразить относительно правой границы", tasks.flip_right),
    Operation(7, "Отразить относительно нижней границы", tasks.flip_bottom),
    Operation(8, "Повернуть на 45°", tasks.rotate_45),
    Operation(9, "Повернуть на 30° вокруг заданной точки", tasks.rotate_about,
              configure_rotation),
    Operation(10, "Сместить на 10 пикселей вправо", tasks.shift_right_10),
    Operation(11, "Изменить яркость", tasks.adjust_brightness,
              configure_brightness),
    Operation(12, "Изменить контраст", tasks.adjust_contrast,
              float_parameter("factor", "Множитель контраста", 1.4, 0, 5)),
    Operation(13, "Гамма-преобразование", tasks.gamma_correction,
              float_parameter("gamma", "Гамма", 1.5, 0.01, 10)),
    Operation(14, "Эквализация гистограммы", tasks.equalize_histogram),
    Operation(15, "Тёплый баланс белого", tasks.warm_white_balance,
              float_parameter("amount", "Сила эффекта", 1.15, 0.01, 5)),
    Operation(16, "Холодный баланс белого", tasks.cold_white_balance,
              float_parameter("amount", "Сила эффекта", 1.15, 0.01, 5)),
    Operation(17, "Палитра или перенос цвета по шаблону", apply_palette_or_template,
              configure_palette),
    Operation(18, "Бинаризация", tasks.binarize, configure_binarize),
    Operation(19, "Контуры бинарного изображения", tasks.find_contours_binary,
              int_parameter("threshold", "Порог", 127)),
    Operation(20, "Контуры после Собеля/Лапласиана", tasks.find_contours_filtered,
              configure_filtered_contours),
    Operation(21, "Размытие", tasks.blur_image, configure_blur),
    Operation(22, "Фурье — только быстрые частоты", tasks.fourier_high_frequencies,
              configure_fourier),
    Operation(23, "Фурье — только медленные частоты", tasks.fourier_low_frequencies,
              configure_fourier),
    Operation(24, "Эрозия", tasks.erode, configure_morphology),
    Operation(25, "Дилатация", tasks.dilate, configure_morphology),
]


def print_menu(emit: Emitter = print) -> None:
    emit("\nВыберите функцию:")
    for operation in OPERATIONS:
        emit(f"{operation.number:2d}. {operation.title}")
    emit(" 0. Завершить и сохранить рядом с исходным изображением")


def prepare_preview_image(image: Image, max_side: int = 1400) -> Image:
    """Уменьшает копию изображения для быстрого предпросмотра."""
    result = tasks.to_bgr(image)
    height, width = result.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        result = cv2.resize(
            result, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    return result


def comparison_figure(current: Image, result: Image, title: str):
    """Строит фигуру matplotlib с текущим изображением и результатом."""
    import matplotlib.pyplot as plt

    before = prepare_preview_image(current)
    after = prepare_preview_image(result)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=100)
    for axis, image, label in (
        (axes[0], before, "Текущее изображение"),
        (axes[1], after, f"Результат: {title}"),
    ):
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(label, fontsize=12)
        axis.axis("off")
    figure.tight_layout()
    return figure


def open_preview_file(path: Path) -> None:
    """Пытается открыть картинку системным просмотрщиком."""
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    except (OSError, AttributeError, ValueError):
        pass


def _is_inline_backend() -> bool:
    try:
        import matplotlib.pyplot as plt

        backend = plt.get_backend().lower()
        return "inline" in backend or "ipympl" in backend
    except Exception:
        return False


def show_comparison(current: Image, result: Image, title: str, working_path: Path) -> None:
    """Показывает текущее и изменённое изображение рядом."""
    import matplotlib.pyplot as plt

    figure = comparison_figure(current, result, title)
    preview_path = working_path.parent / "opencv_preview.png"
    figure.savefig(preview_path, format="png", dpi=120, bbox_inches="tight")
    try:
        backend = plt.get_backend().lower()
        if "inline" in backend or "ipympl" in backend:
            from IPython.display import clear_output, display

            clear_output(wait=True)
            display(figure)
        else:
            open_preview_file(preview_path)
            print(f"Предпросмотр сохранён рядом с изображением: {preview_path}")
            print("Откройте/закройте окно предпросмотра и выберите действие в терминале.")
    finally:
        plt.close(figure)


def clear_preview_output() -> None:
    """Убирает предпросмотр из вывода Colab после выбора действия."""
    if _is_inline_backend():
        try:
            from IPython.display import clear_output

            clear_output(wait=True)
        except Exception:
            pass


def choose_preview_action(ask: Reader, emit: Emitter = print) -> tuple[bool, bool, bool]:
    """Возвращает (применить_результат, завершить_работу, сохранить_сейчас)."""
    emit("\nЧто сделать с результатом?")
    emit("  1. Применить и продолжить обработку")
    emit("  2. Оставить предыдущее изображение и выбрать другую функцию")
    emit("  3. Применить результат и завершить")
    emit("  4. Оставить предыдущее изображение и завершить")
    emit("  5. Сохранить текущий результат и продолжить обработку")
    actions = {
        "1": (True, False, False),
        "2": (False, False, False),
        "3": (True, True, False),
        "4": (False, True, False),
        "5": (True, False, True),
    }
    while True:
        raw = ask("Ваш выбор [1–5]: ").strip()
        if raw in actions:
            return actions[raw]
        emit("Введите число от 1 до 5.")


def output_path_next_to(original: Path) -> Path:
    """Возвращает свободное имя photo_edited.png рядом с исходником."""
    candidate = original.with_name(f"{original.stem}_edited.png")
    counter = 2
    while candidate.exists():
        candidate = original.with_name(f"{original.stem}_edited_{counter}.png")
        counter += 1
    return candidate


def ask_image_path(ask: Reader, emit: Emitter = print) -> tuple[Path, Image]:
    """Запрашивает путь к изображению до успешной загрузки."""
    while True:
        raw = ask("Введите путь к изображению: ").strip().strip('"').strip("'")
        if not raw:
            emit("Путь не может быть пустым.")
            continue
        path = Path(raw).expanduser()
        try:
            return path, tasks.read_image(path)
        except (OSError, ValueError) as error:
            emit(f"Ошибка загрузки: {error}")


def interactive_session(
    initial_path: Path | None = None,
    *,
    ask: Reader = input,
    emit: Emitter = print,
    preview: Preview = show_comparison,
) -> Path:
    """Запускает интерактивный конвейер и возвращает путь к сохранённому PNG."""
    if initial_path is None:
        original_path, current = ask_image_path(ask, emit)
    else:
        original_path = Path(initial_path).expanduser()
        current = tasks.read_image(original_path)

    destination = output_path_next_to(original_path)
    while True:
        print_menu(emit)
        raw = ask("Номер функции (0 — сохранить и выйти): ").strip()
        if raw == "0":
            break
        try:
            number = int(raw)
        except ValueError:
            emit("Введите номер функции от 0 до 25.")
            continue
        operation = next((item for item in OPERATIONS if item.number == number), None)
        if operation is None:
            emit("Введите номер функции от 0 до 25.")
            continue

        try:
            result = operation.apply(current, ask)
            tasks.validate_image(result)
        except (OSError, TypeError, ValueError, cv2.error) as error:
            emit(f"Не удалось выполнить функцию: {error}")
            continue

        preview(current, result, operation.title, original_path)
        apply_result, finish, save_now = choose_preview_action(ask, emit)
        clear_preview_output()
        if apply_result:
            current = result
        if save_now:
            tasks.save_image(destination, current)
            emit(f"Промежуточный результат сохранён: {destination}")
        if finish:
            break

    tasks.save_image(destination, current)
    emit(f"\nГотово. Изображение сохранено: {destination}")
    return destination


def main() -> None:
    try:
        interactive_session()
    except (EOFError, KeyboardInterrupt):
        print("\nРабота прервана.")


if __name__ == "__main__":
    main()
