"""页面背景：选图优先级、下载触发、播放范围与主题色。下载线程用替身，不访问网络。"""

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QFrame, QWidget

from zzz_od.gui import page_backdrop
from zzz_od.gui.page_backdrop import PageBackdrop, choose_background_media


class _Downloader(QObject):
    image_downloaded = Signal(bool)
    download_starting = Signal()
    finished = Signal()

    def __init__(self, _ctx, background_type: str, parent: QObject) -> None:
        super().__init__(parent)
        self.background_type = background_type
        self.starts = 0

    def isRunning(self) -> bool:
        return False

    def start(self) -> None:
        self.starts += 1

    def stop(self) -> None:
        pass


def _save(path, color: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = QImage(64, 36, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    assert image.save(str(path), 'PNG')


@pytest.fixture
def env(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        page_backdrop, 'os_utils',
        SimpleNamespace(get_path_under_work_dir=lambda *parts: str(tmp_path.joinpath(*parts))),
    )
    applied: list[tuple[int, int, int]] = []
    monkeypatch.setattr(page_backdrop, 'ThemeManager', SimpleNamespace(set_theme_color=applied.append))
    _save(tmp_path / 'assets/ui/index.png', '#c03030')
    ctx = SimpleNamespace(
        custom_config=SimpleNamespace(
            custom_banner=False, background_type='static_background',
            custom_theme_color=False, theme_color=(1, 2, 3),
        ),
        signal=SimpleNamespace(reload_banner=False),
    )
    area = QWidget()
    stacked = QFrame(area)
    stacked.setObjectName('StackedWidget')
    area.resize(400, 300)
    area.show()
    created: list[_Downloader] = []

    def create(*args) -> _Downloader:
        created.append(_Downloader(*args))
        return created[-1]

    backdrop = PageBackdrop(ctx, area, stacked, create)
    yield SimpleNamespace(app=app, ctx=ctx, root=tmp_path, backdrop=backdrop, created=created, applied=applied, area=area)
    area.close()


def test_missing_background_downloads_only_on_backdrop_pages(env):
    env.backdrop.set_active(False)
    assert env.created == []

    env.backdrop.set_active(True)
    assert [(item.background_type, item.starts) for item in env.created] == [('static_background', 1)]
    assert env.backdrop._path.endswith('index.png')

    _save(env.root / 'assets/ui/static_background.webp', '#3060c0')
    env.created[0].image_downloaded.emit(True)
    env.app.processEvents()
    assert env.backdrop._path.endswith('static_background.webp')
    assert not env.ctx.signal.reload_banner


def test_custom_background_wins(env):
    env.ctx.custom_config.custom_banner = True
    assert choose_background_media(env.ctx).endswith('index.png')
    _save(env.root / 'custom/assets/ui/banner', '#30c030')
    assert choose_background_media(env.ctx).endswith('banner')


def test_theme_color_follows_background_unless_customized(env):
    followed = env.backdrop._banner.theme_color
    assert env.applied[-1] == env.ctx.custom_config.theme_color == followed != (1, 2, 3)

    env.ctx.custom_config.custom_theme_color = True
    env.ctx.custom_config.theme_color = (9, 8, 7)
    env.backdrop.set_active(True)
    assert env.applied[-1] == env.ctx.custom_config.theme_color == (9, 8, 7)
