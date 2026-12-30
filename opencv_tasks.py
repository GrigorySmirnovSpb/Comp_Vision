from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


Image = np.ndarray


def validate_image(image: Image) -> None:
    """Проверяет, что изображение — непустой numpy-массив."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image должен быть numpy.ndarray")
    if image.size == 0:
        raise ValueError("изображение не должно быть пустым")
    if image.ndim not in (2, 3):
        raise ValueError("изображение должно быть 2D или 3D")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError("поддерживаются изображения с 1, 3 или 4 каналами")


def to_bgr(image: Image) -> Image:
    """Приводит серое, BGR или BGRA-изображение к трёхканальному BGR."""
    validate_image(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def to_gray(image: Image) -> Image:
    """Переводит цветное изображение в оттенки серого."""
    validate_image(image)
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.shape[2] == 1:
        return image[:, :, 0].copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def read_image(path: str | Path, grayscale: bool = False) -> Image:
    """Читает изображение с диска; кидает понятную ошибку при неудаче."""
    path = Path(path)
    # imread не поддерживает пути с кириллицей в Windows, поэтому читаем байты.
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imdecode(data, flag)
    if image is None:
        raise ValueError(f"Неподдерживаемый или повреждённый файл: {path}")
    return image


def save_image(path: str | Path, image: Image) -> Path:
    """Сохраняет изображение, поддерживая пути с кириллицей и пробелами."""
    validate_image(image)
    path = Path(path)
    if not path.suffix:
        raise ValueError("укажите расширение файла, например .png")
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"Не удалось сохранить изображение в формате {path.suffix}")
    encoded.tofile(path)
    return path


def orb_features(image: Image, n_features: int = 1000) -> Image:
    """1. Находит ключевые точки ORB и рисует их на копии изображения."""
    if n_features < 1:
        raise ValueError("n_features должен быть больше нуля")
    result = to_bgr(image)
    gray = to_gray(result)
    detector = cv2.ORB_create(nfeatures=n_features)
    keypoints, _ = detector.detectAndCompute(gray, None)
    return cv2.drawKeypoints(
        result, keypoints, None, color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )


def sift_features(image: Image, n_features: int = 1000) -> Image:
    """2. Находит ключевые точки SIFT и рисует их на копии изображения."""
    if n_features < 1:
        raise ValueError("n_features должен быть больше нуля")
    result = to_bgr(image)
    gray = to_gray(result)
    detector = cv2.SIFT_create(nfeatures=n_features)
    keypoints, _ = detector.detectAndCompute(gray, None)
    return cv2.drawKeypoints(
        result, keypoints, None, color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )


def canny_edges(image: Image, low: int = 50, high: int = 150) -> Image:
    """3. Находит границы алгоритмом Кэнни (серое изображение на выходе)."""
    if not 0 <= low <= high <= 255:
        raise ValueError("пороги должны удовлетворять 0 <= low <= high <= 255")
    return cv2.Canny(to_gray(image), low, high)


def grayscale(image: Image) -> Image:
    """4. Переводит изображение в оттенки серого."""
    return to_gray(image)


def to_hsv(image: Image) -> Image:
    """5. Переводит BGR-изображение в HSV (H: 0–179, S/V: 0–255)."""
    return cv2.cvtColor(to_bgr(image), cv2.COLOR_BGR2HSV)


def flip_right(image: Image) -> Image:
    """6. Отражает изображение относительно правой границы (слева направо)."""
    return cv2.flip(to_bgr(image), 1)


def flip_bottom(image: Image) -> Image:
    """7. Отражает изображение относительно нижней границы (сверху вниз)."""
    return cv2.flip(to_bgr(image), 0)


def rotate_45(image: Image) -> Image:
    """8. Поворачивает изображение на 45° вокруг центра без обрезки."""
    return rotate_about(image, angle=45)


def rotate_about(image: Image, angle: float, center: tuple[float, float] | None = None) -> Image:
    """9. Поворачивает изображение на заданный угол вокруг заданной точки.
    По умолчанию центр — центр изображения. Пустые области заполняются цветом
    фона. Размер холста расширяется, чтобы не обрезать углы.
    """
    source = to_bgr(image)
    height, width = source.shape[:2]
    if center is None:
        center = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    corners = np.float32([
        [0, 0], [width, 0], [width, height], [0, height]
    ])
    rotated_corners = cv2.transform(corners.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    min_x, min_y = rotated_corners.min(axis=0)
    max_x, max_y = rotated_corners.max(axis=0)
    new_width = max(1, int(np.ceil(max_x - min_x)))
    new_height = max(1, int(np.ceil(max_y - min_y)))

    matrix[0, 2] -= min_x
    matrix[1, 2] -= min_y
    return cv2.warpAffine(
        source, matrix, (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def shift_right_10(image: Image) -> Image:
    """10. Смещает изображение ровно на 10 пикселей вправо."""
    return translate(image, dx=10, dy=0)


def translate(image: Image, dx: int, dy: int, border_value: tuple[int, int, int] = (0, 0, 0)) -> Image:
    """Смещает изображение на dx пикселей вправо и dy пикселей вниз."""
    source = to_bgr(image)
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        source, matrix, (source.shape[1], source.shape[0]),
        borderMode=cv2.BORDER_CONSTANT, borderValue=border_value,
    )


def adjust_brightness(image: Image, value: int = 40) -> Image:
    """11. Изменяет яркость: value положительное — светлее, отрицательное — темнее."""
    if not -255 <= value <= 255:
        raise ValueError("value должен быть в диапазоне [-255, 255]")
    source = to_bgr(image).astype(np.int16)
    return np.clip(source + value, 0, 255).astype(np.uint8)


def adjust_contrast(image: Image, factor: float = 1.4) -> Image:
    """12. Изменяет контраст: factor > 1 усиливает, factor < 1 ослабляет."""
    if factor < 0:
        raise ValueError("factor должен быть неотрицательным")
    return cv2.convertScaleAbs(to_bgr(image), alpha=factor, beta=0)


def gamma_correction(image: Image, gamma: float = 1.5) -> Image:
    """13. Гамма-преобразование: gamma < 1 светлее, gamma > 1 темнее."""
    if gamma <= 0:
        raise ValueError("gamma должен быть больше нуля")
    lut = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(to_bgr(image), lut)


def equalize_histogram(image: Image) -> Image:
    """14. Эквализация гистограммы яркости без сильного искажения цвета."""
    source = to_bgr(image)
    yuv = cv2.cvtColor(source, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def warm_white_balance(image: Image, amount: float = 1.15) -> Image:
    """15. Делает картину теплее: усиливает красный и ослабляет синий канал."""
    if amount <= 0:
        raise ValueError("amount должен быть больше нуля")
    result = to_bgr(image).astype(np.float32)
    result[:, :, 0] /= amount  # B
    result[:, :, 2] *= amount  # R
    return np.clip(result, 0, 255).astype(np.uint8)


def cold_white_balance(image: Image, amount: float = 1.15) -> Image:
    """16. Делает картину холоднее: усиливает синий и ослабляет красный канал."""
    if amount <= 0:
        raise ValueError("amount должен быть больше нуля")
    result = to_bgr(image).astype(np.float32)
    result[:, :, 2] /= amount  # R
    result[:, :, 0] *= amount  # B
    return np.clip(result, 0, 255).astype(np.uint8)


_PALETTES = {
    "AUTUMN": cv2.COLORMAP_AUTUMN,
    "BONE": cv2.COLORMAP_BONE,
    "COOL": cv2.COLORMAP_COOL,
    "HOT": cv2.COLORMAP_HOT,
    "HSV": cv2.COLORMAP_HSV,
    "JET": cv2.COLORMAP_JET,
    "OCEAN": cv2.COLORMAP_OCEAN,
    "PARULA": cv2.COLORMAP_PARULA,
    "PINK": cv2.COLORMAP_PINK,
    "RAINBOW": cv2.COLORMAP_RAINBOW,
    "SPRING": cv2.COLORMAP_SPRING,
    "SUMMER": cv2.COLORMAP_SUMMER,
    "TWILIGHT": cv2.COLORMAP_TWILIGHT,
    "WINTER": cv2.COLORMAP_WINTER,
}


def apply_palette(image: Image, palette: str | np.ndarray = "JET") -> Image:
    """17. Меняет цветовую палитру по заданному шаблону.
    palette: название встроенной палитры (JET, HSV, RAINBOW, ...) либо массив
    цветов BGR формы (N, 3). Массив автоматически интерполируется до 256 цветов.
    """
    gray = to_gray(image)
    if isinstance(palette, str):
        name = palette.upper()
        if name not in _PALETTES:
            raise ValueError(f"Неизвестная палитра. Доступны: {', '.join(_PALETTES)}")
        return cv2.applyColorMap(gray, _PALETTES[name])

    colors = np.asarray(palette)
    if colors.ndim != 2 or colors.shape[1] != 3 or len(colors) == 0:
        raise ValueError("пользовательская палитра должна иметь форму (N, 3)")
    colors = np.clip(colors, 0, 255).astype(np.float32)
    if len(colors) == 256:
        lut = colors.astype(np.uint8)
    else:
        positions = np.linspace(0, len(colors) - 1, 256)
        lut = np.column_stack([
            np.interp(positions, np.arange(len(colors)), colors[:, channel])
            for channel in range(3)
        ]).astype(np.uint8)
    return cv2.applyColorMap(gray, lut.reshape(256, 1, 3))


def transfer_palette_from_template(image: Image, template: Image, strength: float = 1.0) -> Image:
    """17 (вариант с шаблоном). Переносит цветовую статистику из изображения-шаблона.
    Сравнение выполняется в LAB, поэтому переносятся именно оттенки и баланс
    цвета, а не яркость отдельных пикселей. strength=0 оставляет исходные цвета.
    """
    if not 0 <= strength <= 1:
        raise ValueError("strength должен быть в диапазоне [0, 1]")
    source = to_bgr(image)
    if strength == 0:
        return source
    reference = to_bgr(template)
    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    reference_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
    source_mean, source_std = source_lab.mean(axis=(0, 1)), source_lab.std(axis=(0, 1))
    reference_mean, reference_std = reference_lab.mean(axis=(0, 1)), reference_lab.std(axis=(0, 1))
    safe_std = np.where(source_std < 1.0, 1.0, source_std)
    target = (source_lab - source_mean) * (reference_std / safe_std) + reference_mean
    target = source_lab * (1 - strength) + target * strength
    return cv2.cvtColor(np.clip(target, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def binarize(image: Image, threshold: int = 127, method: str = "binary") -> Image:
    """18. Бинаризует изображение. method: binary, binary_inv, otsu."""
    if not 0 <= threshold <= 255:
        raise ValueError("threshold должен быть в диапазоне [0, 255]")
    flags = {
        "binary": cv2.THRESH_BINARY,
        "binary_inv": cv2.THRESH_BINARY_INV,
        "otsu": cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    }
    if method not in flags:
        raise ValueError("method должен быть binary, binary_inv или otsu")
    gray = to_gray(image)
    if method == "otsu":
        threshold = 0
    _, result = cv2.threshold(gray, threshold, 255, flags[method])
    return result


def find_contours_binary(image: Image, threshold: int = 127) -> Image:
    """19. Находит контуры на бинаризованном изображении и рисует их."""
    binary = binarize(to_bgr(image), threshold)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(to_bgr(image))
    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)
    return result


def find_contours_filtered(image: Image, method: str = "sobel") -> Image:
    """20. Находит контуры после фильтра Собеля или Лапласиана."""
    gray = to_gray(image)
    if method == "sobel":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        edges = np.clip(magnitude, 0, 255).astype(np.uint8)
    elif method == "laplacian":
        laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        edges = cv2.convertScaleAbs(laplacian)
    else:
        raise ValueError("method должен быть sobel или laplacian")
    _, binary = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(to_bgr(image))
    cv2.drawContours(result, contours, -1, (0, 255, 0), 1)
    return result


def blur_image(image: Image, kernel: int = 7, method: str = "gaussian") -> Image:
    """21. Размывает изображение Гауссом, медианой или усреднением."""
    if kernel < 1:
        raise ValueError("kernel должен быть больше нуля")
    source = to_bgr(image)
    if method == "gaussian":
        size = kernel if kernel % 2 else kernel + 1
        return cv2.GaussianBlur(source, (size, size), 0)
    if method == "median":
        size = kernel if kernel % 2 else kernel + 1
        return cv2.medianBlur(source, size)
    if method == "average":
        return cv2.blur(source, (kernel, kernel))
    raise ValueError("method должен быть gaussian, median или average")


def fourier_filter(image: Image, frequencies: str = "low", cutoff: float = 0.1) -> Image:
    """22–23. Оставляет низкие (медленные) или высокие (быстрые) частоты.
    cutoff — радиус маски в долях меньшей стороны изображения, 0 < cutoff < 0.5.
    """
    if frequencies not in ("low", "high"):
        raise ValueError("frequencies должен быть low или high")
    if not 0 < cutoff < 0.5:
        raise ValueError("cutoff должен быть в интервале (0, 0.5)")
    gray = to_gray(image).astype(np.float32) / 255.0
    height, width = gray.shape
    shifted = np.fft.fftshift(np.fft.fft2(gray))
    yy, xx = np.ogrid[:height, :width]
    distance = np.sqrt((yy - height // 2) ** 2 + (xx - width // 2) ** 2)
    low_pass = distance <= cutoff * min(height, width)
    mask = low_pass if frequencies == "low" else ~low_pass
    filtered = np.fft.ifft2(np.fft.ifftshift(shifted * mask)).real
    if frequencies == "high":
        result = np.clip(filtered * 255.0 + 127.5, 0, 255).astype(np.uint8)
    else:
        result = np.clip(filtered * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)


def fourier_low_frequencies(image: Image, cutoff: float = 0.1) -> Image:
    """23. Оставляет только медленные (низкие) частоты."""
    return fourier_filter(image, "low", cutoff)


def fourier_high_frequencies(image: Image, cutoff: float = 0.1) -> Image:
    """22. Оставляет только быстрые (высокие) частоты."""
    return fourier_filter(image, "high", cutoff)


def morph_kernel(size: int = 5) -> Image:
    """Создаёт квадратный structuring element для морфологических операций."""
    if size < 1:
        raise ValueError("size должен быть больше нуля")
    return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))


def erode(image: Image, kernel_size: int = 5, iterations: int = 1) -> Image:
    """24. Применяет эрозию (сужает светлые области)."""
    if iterations < 1:
        raise ValueError("iterations должен быть больше нуля")
    binary = binarize(to_bgr(image))
    return cv2.erode(binary, morph_kernel(kernel_size), iterations=iterations)


def dilate(image: Image, kernel_size: int = 5, iterations: int = 1) -> Image:
    """25. Применяет дилатацию (расширяет светлые области)."""
    if iterations < 1:
        raise ValueError("iterations должен быть больше нуля")
    binary = binarize(to_bgr(image))
    return cv2.dilate(binary, morph_kernel(kernel_size), iterations=iterations)