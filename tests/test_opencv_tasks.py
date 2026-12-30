from __future__ import annotations

import cv2
import numpy as np
import pytest

import opencv_tasks as tasks


@pytest.fixture
def image() -> np.ndarray:
    """Цветное тестовое изображение с фигурами и текстурой."""
    height, width = 180, 240
    yy, xx = np.mgrid[0:height, 0:width]
    result = np.stack(
        [xx % 256, yy % 256, (xx + yy) % 256], axis=-1
    ).astype(np.uint8)
    cv2.rectangle(result, (25, 25), (100, 100), (255, 255, 255), -1)
    cv2.circle(result, (175, 120), 40, (0, 0, 0), -1)
    cv2.putText(result, "OpenCV", (55, 155), cv2.FONT_HERSHEY_SIMPLEX, 1, (20, 180, 30), 2)
    return result


def test_validate_image_rejects_bad_input():
    with pytest.raises(TypeError):
        tasks.validate_image(None)
    with pytest.raises(ValueError):
        tasks.validate_image(np.empty((0, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        tasks.validate_image(np.zeros((3, 3, 2), dtype=np.uint8))


def test_grayscale_and_hsv(image):
    gray = tasks.grayscale(image)
    hsv = tasks.to_hsv(image)
    assert gray.shape == image.shape[:2]
    assert gray.dtype == np.uint8
    assert hsv.shape == image.shape
    assert hsv.dtype == np.uint8
    expected = cv2.cvtColor(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2HSV)
    np.testing.assert_array_equal(tasks.to_hsv(gray), expected)


def test_features_and_canny(image):
    rng = np.random.default_rng(42)
    textured = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    for function in (tasks.orb_features, tasks.sift_features):
        result = function(textured)
        assert result.shape == textured.shape
        assert not np.array_equal(result, textured)
    edges = tasks.canny_edges(image)
    assert edges.shape == image.shape[:2]
    assert set(np.unique(edges)).issubset({0, 255})
    assert np.count_nonzero(edges) > 0
    with pytest.raises(ValueError):
        tasks.canny_edges(image, 200, 100)


def test_flips(image):
    np.testing.assert_array_equal(tasks.flip_right(image), image[:, ::-1])
    np.testing.assert_array_equal(tasks.flip_bottom(image), image[::-1])


def test_rotation_and_shift(image):
    assert tasks.rotate_45(image).shape[0] > 0
    rotated = tasks.rotate_about(np.zeros((20, 20, 3), np.uint8), 30, center=(10, 10))
    assert rotated.shape[0] > 20 and rotated.shape[1] > 20
    shifted = tasks.shift_right_10(image)
    assert shifted.shape == image.shape
    assert not shifted[:, :10].any()
    np.testing.assert_array_equal(shifted[:, 10:], image[:, :-10])


def test_brightness_contrast_and_gamma():
    source = np.full((10, 10, 3), 100, dtype=np.uint8)
    assert tasks.adjust_brightness(source, 40).min() == 140
    assert tasks.adjust_brightness(source, -150).max() == 0
    assert tasks.adjust_contrast(source, 2).min() == 200
    assert tasks.gamma_correction(source, 1)[0, 0, 0] == 100
    assert tasks.gamma_correction(source, 2)[0, 0, 0] == pytest.approx(39, abs=1)
    with pytest.raises(ValueError):
        tasks.adjust_brightness(source, 300)
    with pytest.raises(ValueError):
        tasks.adjust_contrast(source, -1)
    with pytest.raises(ValueError):
        tasks.gamma_correction(source, 0)


def test_histogram_and_white_balance(image):
    equalized = tasks.equalize_histogram(image)
    assert equalized.shape == image.shape
    assert not np.array_equal(equalized, image)
    warm = tasks.warm_white_balance(image)
    cold = tasks.cold_white_balance(image)
    mean_warm = warm.mean(axis=(0, 1))
    mean_cold = cold.mean(axis=(0, 1))
    assert mean_warm[2] > mean_warm[0]  # R > B
    assert mean_cold[0] > mean_cold[2]  # B > R


def test_palette_and_template(image):
    gray = tasks.grayscale(image)
    palette = tasks.apply_palette(gray)
    assert palette.shape == image.shape
    assert not np.array_equal(palette, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    custom = tasks.apply_palette(gray, np.array([[0, 0, 255], [255, 0, 0]], dtype=np.uint8))
    assert custom.shape == image.shape
    transferred = tasks.transfer_palette_from_template(image, image)
    np.testing.assert_allclose(
        transferred.mean(axis=(0, 1)), image.mean(axis=(0, 1)), atol=1
    )
    np.testing.assert_array_equal(
        tasks.transfer_palette_from_template(image, image, strength=0), image
    )
    with pytest.raises(ValueError):
        tasks.apply_palette(gray, "UNKNOWN")
    with pytest.raises(ValueError):
        tasks.apply_palette(gray, np.zeros((3, 2), dtype=np.uint8))


def test_binarization_and_contours():
    source = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.rectangle(source, (20, 20), (60, 60), (255, 255, 255), -1)
    binary = tasks.binarize(source)
    assert set(np.unique(binary)) == {0, 255}
    assert binary[40, 40] == 255
    assert tasks.binarize(source, method="binary_inv")[40, 40] == 0
    otsu = tasks.binarize(source, method="otsu")
    assert set(np.unique(otsu)) == {0, 255}
    contours = tasks.find_contours_binary(source)
    assert contours.shape == source.shape
    assert np.count_nonzero(contours[:, :, 1]) > 0
    filtered = tasks.find_contours_filtered(source, "sobel")
    assert filtered.shape == source.shape
    assert np.count_nonzero(filtered) > 0
    with pytest.raises(ValueError):
        tasks.find_contours_filtered(source, "unknown")


def test_blur(image):
    blurred = tasks.blur_image(image, kernel=7)
    assert blurred.shape == image.shape
    assert blurred.astype(float).var() < image.astype(float).var()
    for method in ("median", "average"):
        assert tasks.blur_image(image, 5, method).shape == image.shape
    with pytest.raises(ValueError):
        tasks.blur_image(image, 0)


def test_fourier_filters():
    yy, xx = np.mgrid[0:128, 0:128]
    checkerboard = (((xx + yy) % 2) * 255).astype(np.uint8)
    source = cv2.cvtColor(checkerboard, cv2.COLOR_GRAY2BGR)
    low = tasks.fourier_low_frequencies(source, cutoff=0.1)
    high = tasks.fourier_high_frequencies(source, cutoff=0.1)
    assert low.shape == high.shape == source.shape
    assert low.var() < high.var()
    with pytest.raises(ValueError):
        tasks.fourier_filter(source, "unknown")
    with pytest.raises(ValueError):
        tasks.fourier_filter(source, "low", cutoff=0.7)


def test_erosion_and_dilation():
    source = np.zeros((80, 80), dtype=np.uint8)
    cv2.rectangle(source, (20, 20), (60, 60), 255, -1)
    binary = tasks.binarize(source)
    eroded = tasks.erode(source, 5)
    dilated = tasks.dilate(source, 5)
    assert np.count_nonzero(eroded) < np.count_nonzero(binary)
    assert np.count_nonzero(dilated) > np.count_nonzero(binary)
    assert eroded.shape == dilated.shape == source.shape
    with pytest.raises(ValueError):
        tasks.erode(source, 0)
    with pytest.raises(ValueError):
        tasks.dilate(source, 5, iterations=0)