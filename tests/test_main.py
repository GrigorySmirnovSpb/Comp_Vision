from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import main
import opencv_tasks as tasks


def make_input(answers: list[str]):
    iterator = iter(answers)

    def ask(_prompt: str) -> str:
        return next(iterator)

    return ask


def no_preview(_current, _result, _title, _working_path=None):
    return None


def test_operation_menu_contains_all_assignments():
    assert len(main.OPERATIONS) == 25
    assert [operation.number for operation in main.OPERATIONS] == list(range(1, 26))
    assert all(callable(operation.function) for operation in main.OPERATIONS)


def test_preview_actions():
    assert main.choose_preview_action(make_input(["1"]), lambda _: None) == (True, False, False)
    assert main.choose_preview_action(make_input(["2"]), lambda _: None) == (False, False, False)
    assert main.choose_preview_action(make_input(["3"]), lambda _: None) == (True, True, False)
    assert main.choose_preview_action(make_input(["4"]), lambda _: None) == (False, True, False)
    assert main.choose_preview_action(make_input(["5"]), lambda _: None) == (True, False, True)


def test_comparison_figure_contains_both_images():
    current = np.zeros((30, 40, 3), dtype=np.uint8)
    result = np.full((30, 40, 3), 255, dtype=np.uint8)
    figure = main.comparison_figure(current, result, "тест")
    assert len(figure.axes) == 2
    assert figure.axes[0].get_title() == "Текущее изображение"
    assert figure.axes[1].get_title() == "Результат: тест"
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_preview_creates_one_file_next_to_input(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "get_backend", lambda: "agg")
    opened = []
    monkeypatch.setattr(main, "open_preview_file", opened.append)
    image = np.zeros((20, 20, 3), dtype=np.uint8)

    main.show_comparison(image, 255 - image, "тест", tmp_path / "photo.png")

    preview = tmp_path / "opencv_preview.png"
    assert opened == [preview]
    assert preview.is_file()
    assert cv2.imread(str(preview)) is not None


def test_interactive_accept_and_chain(tmp_path: Path):
    source = np.full((40, 60, 3), 100, dtype=np.uint8)
    original = tmp_path / "photo.jpg"
    tasks.save_image(original, source)
    answers = [
        "4",    # grayscale
        "1",    # применить и продолжить
        "11",   # brightness
        "40",   # +40
        "1",    # применить и продолжить
        "0",    # сохранить и выйти
    ]
    destination = main.interactive_session(
        original,
        ask=make_input(answers),
        emit=lambda _: None,
        preview=no_preview,
    )
    assert destination.parent == tmp_path
    assert destination.name == "photo_edited.png"
    result = tasks.read_image(destination)
    assert result.shape == source.shape
    assert np.all(result == 140)
    np.testing.assert_array_equal(tasks.read_image(original), source)


def test_interactive_revert_keeps_previous_image(tmp_path: Path):
    source = np.full((20, 30, 3), 90, dtype=np.uint8)
    original = tmp_path / "image.png"
    tasks.save_image(original, source)
    answers = ["11", "50", "2", "0"]
    destination = main.interactive_session(
        original,
        ask=make_input(answers),
        emit=lambda _: None,
        preview=no_preview,
    )
    np.testing.assert_array_equal(tasks.read_image(destination), source)


def test_intermediate_save_updates_same_output_file(tmp_path: Path):
    source = np.full((20, 30, 3), 90, dtype=np.uint8)
    original = tmp_path / "image.png"
    tasks.save_image(original, source)
    answers = [
        "11", "50", "5",  # сохранить 140 и продолжить
        "11", "20", "3",  #.apply +20 и завершить
    ]
    destination = main.interactive_session(
        original,
        ask=make_input(answers),
        emit=lambda _: None,
        preview=no_preview,
    )
    assert destination.name == "image_edited.png"
    assert len(list(tmp_path.glob("image_edited*.png"))) == 1
    assert np.all(tasks.read_image(destination) == 160)


def test_interactive_apply_and_finish(tmp_path: Path):
    yy, xx = np.mgrid[0:20, 0:30]
    source = np.stack([xx * 8, yy * 12, xx + yy], axis=-1).astype(np.uint8)
    original = tmp_path / "image.png"
    tasks.save_image(original, source)
    destination = main.interactive_session(
        original,
        ask=make_input(["6", "3"]),
        emit=lambda _: None,
        preview=no_preview,
    )
    np.testing.assert_array_equal(tasks.read_image(destination), source[:, ::-1])


def test_interactive_invalid_choice_and_unique_output(tmp_path: Path):
    source = np.zeros((10, 10, 3), dtype=np.uint8)
    original = tmp_path / "image.png"
    tasks.save_image(original, source)
    (tmp_path / "image_edited.png").write_bytes(b"already exists")
    answers = ["не число", "99", "4", "1", "0"]
    destination = main.interactive_session(
        original,
        ask=make_input(answers),
        emit=lambda _: None,
        preview=no_preview,
    )
    assert destination.name == "image_edited_2.png"
    assert tasks.read_image(destination).shape == (10, 10, 3)


def test_ask_image_path_handles_quotes_and_cyrillic(tmp_path: Path):
    source = np.full((8, 8, 3), 20, dtype=np.uint8)
    path = tmp_path / "моё фото.png"
    tasks.save_image(path, source)
    loaded_path, loaded = main.ask_image_path(
        make_input([f'"{path}"']), lambda _: None
    )
    assert loaded_path == path
    np.testing.assert_array_equal(loaded, source)


def test_save_image_supports_unicode_path(tmp_path: Path):
    source = np.full((5, 7, 3), 33, dtype=np.uint8)
    path = tmp_path / "результат с пробелом.png"
    assert tasks.save_image(path, source) == path
    np.testing.assert_array_equal(cv2.imread(str(path)), source)
    with np.testing.assert_raises(ValueError):
        tasks.save_image(tmp_path / "without_extension", source)


def test_preview_after_rejection_uses_last_accepted_image(tmp_path):
    path = tmp_path / "image.png"
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    tasks.save_image(path, image)
    pairs = []

    def record(before, after, title, source):
        pairs.append((before.copy(), after.copy()))

    saved = main.interactive_session(path, ask=make_input(["6", "1", "7", "2", "4", "3"]),
                                     preview=record, emit=lambda _: None)
    assert len(pairs) == 3
    np.testing.assert_array_equal(pairs[0][0], image)
    np.testing.assert_array_equal(pairs[1][0], image[:, ::-1])
    np.testing.assert_array_equal(pairs[2][0], pairs[1][0])
    np.testing.assert_array_equal(tasks.read_image(saved, grayscale=True), pairs[2][1])


def test_main_starts_interactive_session_without_path(monkeypatch):
    from unittest.mock import Mock

    session = Mock()
    monkeypatch.setattr(main, "interactive_session", session)
    main.main()
    session.assert_called_once_with()