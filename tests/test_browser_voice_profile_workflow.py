"""Local browser smoke tests for the AutoVoice web UI on a real X display.

Runs a real Chromium on the X/VNC display :99 against a locally running
AutoVoice stack and asserts only what this host can observe:

* over HTTP, that the frontend serves the app document and proxies the API
  (``/health`` and ``/api/v1/voice/profiles``) to the backend;
* through xdotool, that a fresh Chromium window reaches the AutoVoice document
  (its window title), i.e. not a connection-refused or certificate error page;
* through an ImageMagick ``import`` screenshot, that the app actually painted
  UI on top of the flat ``bg-gray-900`` page background.

Feature workflows (profile creation, training, diarization, YouTube ingest,
karaoke) are covered with ``data-testid`` selectors by the Playwright specs in
``frontend/e2e`` (``npm run test:e2e`` / ``npm run test:e2e:live``), not here.
The project is local-only: these tests never load an external URL.

Target: ``AUTOVOICE_APP_URL`` (default ``http://localhost:3443``), the Vite
frontend a user opens. It proxies ``/api``, ``/health`` and ``/socket.io`` to
the backend (dev port 10600); the backend itself serves no UI. Under
``scripts/local_https_dev.sh`` use ``AUTOVOICE_APP_URL=https://localhost:3443``;
the self-signed certificate is accepted for loopback hosts only.

VNC Display: :99 (accessible at http://192.168.1.64:16080/vnc.html)

Host prerequisites (environment tooling, not product behaviour): an X/VNC
display on :99 reachable via ``xdpyinfo``, ``xdotool``, ``chromium-browser``
and ImageMagick ``import``. When any is missing the whole module is skipped
with the missing pieces named in the skip reason. Set
``AUTOVOICE_BROWSER_TESTS=1`` on a host that is meant to run this lane: the
skip is then disabled and missing tooling (or a stack that is not running)
fails the tests loudly.
"""

import os
import shutil
import subprocess
import time
from urllib.parse import urlsplit

import numpy as np
import pytest
import requests

# ============================================================================
# Configuration
# ============================================================================

VNC_DISPLAY = ':99'
APP_URL = os.environ.get('AUTOVOICE_APP_URL', 'http://localhost:3443').rstrip('/')
APP_TITLE = 'AutoVoice - Voice Conversion'  # <title> in frontend/index.html
HTTP_TIMEOUT = 15  # seconds per request
WINDOW_TIMEOUT = 60  # seconds for the Chromium window to reach the app document
RENDER_TIMEOUT = 60  # seconds for the app to paint UI after the window appears
# Grey-level standard deviation of the page region of the app window. The page
# background is a flat bg-gray-900, so a document where React never mounted
# scores ~0; nav text, icons and panels push it well above this floor.
MIN_RENDERED_STDDEV = 2.0
# Chromium can draw light info bars (e.g. the --no-sandbox warning) above the
# page, which alone would satisfy the std-dev check. The dark-themed page
# starts at the first pixel row whose median grey is below this value.
PAGE_ROW_MAX_MEDIAN = 100

_LOOPBACK_HOSTS = {'localhost', '127.0.0.1', '::1'}
_APP_URL_PARTS = urlsplit(APP_URL)
# Self-signed dev certificates (scripts/local_https_dev.sh) are accepted only
# for a loopback target; anything else keeps normal certificate checks.
_TRUST_LOOPBACK_TLS = (
    _APP_URL_PARTS.scheme == 'https' and _APP_URL_PARTS.hostname in _LOOPBACK_HOSTS
)

REQUIRED_BINARIES = ('xdpyinfo', 'xdotool', 'chromium-browser', 'import')
BROWSER_TESTS_REQUIRED = os.environ.get('AUTOVOICE_BROWSER_TESTS') == '1'


def _display_env() -> dict:
    return {**os.environ, 'DISPLAY': VNC_DISPLAY}


def _probe_display(display: str) -> subprocess.CompletedProcess:
    """Run ``xdpyinfo`` against ``display`` (list args: no shell semantics)."""
    return subprocess.run(
        ['xdpyinfo'],
        env={**os.environ, 'DISPLAY': display},
        capture_output=True,
        text=True,
        timeout=10,
    )


def _display_reachable(display: str) -> bool:
    if shutil.which('xdpyinfo') is None:
        return False
    try:
        return _probe_display(display).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _missing_browser_tooling() -> list:
    missing = [name for name in REQUIRED_BINARIES if shutil.which(name) is None]
    if 'xdpyinfo' not in missing and not _display_reachable(VNC_DISPLAY):
        missing.append(f'X display {VNC_DISPLAY}')
    return missing


_MISSING_TOOLING = [] if BROWSER_TESTS_REQUIRED else _missing_browser_tooling()

pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(
        bool(_MISSING_TOOLING),
        reason=(
            'browser automation tooling unavailable: ' + ', '.join(_MISSING_TOOLING)
            + ' (set AUTOVOICE_BROWSER_TESTS=1 to require it)'
        ),
    ),
]


# ============================================================================
# Helpers
# ============================================================================

def _http_get(path: str) -> requests.Response:
    return requests.get(
        f'{APP_URL}{path}', timeout=HTTP_TIMEOUT, verify=not _TRUST_LOOPBACK_TLS
    )


def _xdotool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['xdotool', *args], env=_display_env(), capture_output=True, text=True, timeout=15
    )


def _window_name(window_id: str) -> str:
    result = _xdotool('getwindowname', window_id)
    return result.stdout.strip() if result.returncode == 0 else ''


def _visible_windows() -> dict:
    """Map visible, named top-level window ids on the display to their titles."""
    # xdotool exits 1 when nothing matches; an empty stdout covers that case.
    result = _xdotool('search', '--onlyvisible', '--name', '.')
    return {wid: _window_name(wid) for wid in result.stdout.split()}


def _wait_for_app_window(preexisting: set, timeout: float) -> str:
    """Return the id of a window opened after ``preexisting`` titled APP_TITLE."""
    deadline = time.monotonic() + timeout
    seen = {}
    while time.monotonic() < deadline:
        for wid, title in _visible_windows().items():
            if wid in preexisting:
                continue
            seen[wid] = title
            if title.startswith(APP_TITLE):
                return wid
        time.sleep(1)
    pytest.fail(
        f'no new window titled {APP_TITLE!r} within {timeout:.0f}s for {APP_URL}; '
        f'new windows seen: {seen or "none"}'
    )


def _parse_pgm(data: bytes) -> np.ndarray:
    """Decode a binary PGM (P5) image into a (height, width) array."""
    tokens = []
    pos = 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b'#':  # header comment
            pos = data.index(b'\n', pos) + 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    pos += 1  # exactly one whitespace byte separates maxval from the raster
    magic, width, height, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    assert magic == b'P5', f'expected binary PGM, got {magic!r}'
    dtype = np.uint8 if maxval < 256 else np.dtype('>u2')
    return np.frombuffer(data, dtype=dtype, count=width * height, offset=pos).reshape(
        height, width
    )


def _grab_window_grey(window_id: str) -> np.ndarray:
    """Screenshot one window via ImageMagick ``import`` as an 8-bit grey array."""
    result = subprocess.run(
        ['import', '-window', window_id, '-colorspace', 'Gray', '-depth', '8', 'pgm:-'],
        env=_display_env(),
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr.decode(errors='replace')[:500]
    return _parse_pgm(result.stdout)


def _page_region(grey: np.ndarray):
    """Rows of the window from where the dark app page starts, or None."""
    dark_rows = np.flatnonzero(np.median(grey, axis=1) < PAGE_ROW_MAX_MEDIAN)
    return grey[dark_rows[0]:] if dark_rows.size else None


def _launch_chromium(url: str, profile_dir) -> subprocess.Popen:
    """Start an isolated Chromium app window (throwaway profile, no browser UI)."""
    args = [
        'chromium-browser',
        f'--user-data-dir={profile_dir}',
        '--no-first-run',
        '--no-default-browser-check',
        '--disable-gpu',
        '--window-position=0,0',
        '--window-size=1280,800',
        # App mode: the window holds only the page (no tab strip/omnibox), so
        # the screenshot measures the app and the title is the document title.
        f'--app={url}',
    ]
    if os.geteuid() == 0:
        args.append('--no-sandbox')  # Chromium refuses to start as root otherwise
    if _TRUST_LOOPBACK_TLS:
        args.append('--ignore-certificate-errors')
    return subprocess.Popen(
        args, env=_display_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def chromium_app(tmp_path):
    """Launch Chromium on APP_URL; yield the window ids that existed before it."""
    # Absent tooling is handled by the module-level skip (or is a hard failure
    # under AUTOVOICE_BROWSER_TESTS=1). A display that vanished after
    # collection is a real failure, not a skip.
    if not _display_reachable(VNC_DISPLAY):
        pytest.fail(f'X display {VNC_DISPLAY} not reachable via xdpyinfo')

    preexisting = set(_visible_windows())
    proc = _launch_chromium(APP_URL, tmp_path / 'chromium-profile')
    try:
        yield preexisting
    finally:
        # Stop only the instance this test started; never kill other windows
        # on the shared display by name.
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


# ============================================================================
# Test Cases
# ============================================================================

class TestFrontendServing:
    """The frontend a user opens serves the app and reaches the backend."""

    def test_frontend_serves_app_and_proxies_api(self):
        index = _http_get('/')
        assert index.status_code == 200, f'{APP_URL}/ -> {index.status_code}'
        assert f'<title>{APP_TITLE}</title>' in index.text
        assert 'id="root"' in index.text

        health = _http_get('/health')
        assert health.status_code == 200, health.text[:300]
        assert health.json()['status'] in ('healthy', 'degraded')

        profiles = _http_get('/api/v1/voice/profiles')
        assert profiles.status_code == 200, profiles.text[:300]
        assert isinstance(profiles.json(), list)


@pytest.mark.slow
class TestAppInChromium:
    """A real Chromium on the X display loads and paints the AutoVoice app."""

    def test_app_window_loads_and_renders(self, chromium_app):
        window_id = _wait_for_app_window(chromium_app, WINDOW_TIMEOUT)

        def rendered(page):
            return page is not None and float(page.std()) > MIN_RENDERED_STDDEV

        deadline = time.monotonic() + RENDER_TIMEOUT
        grey = _grab_window_grey(window_id)
        page = _page_region(grey)
        while not rendered(page) and time.monotonic() < deadline:
            time.sleep(1)
            grey = _grab_window_grey(window_id)
            page = _page_region(grey)

        height, width = grey.shape
        assert width >= 640 and height >= 400, f'unexpected window size {width}x{height}'
        assert page is not None, 'no dark app page in the window (light/error page shown)'
        assert page.shape[0] >= height // 2, f'page region only {page.shape[0]}/{height} rows'
        assert rendered(page), (
            f'app page still a flat background after {RENDER_TIMEOUT}s '
            f'(grey std {page.std():.2f}); React did not render'
        )
        # Still on the app document after rendering (no redirect/error page).
        assert _window_name(window_id).startswith(APP_TITLE)


# ============================================================================
# Utility Tests
# ============================================================================

class TestBrowserSetup:
    """Verify browser automation tooling is installed and actually runs."""

    def test_vnc_display_available(self):
        """Check VNC display is accessible."""
        assert shutil.which('xdpyinfo'), "xdpyinfo not installed"
        result = _probe_display(VNC_DISPLAY)
        assert result.returncode == 0, f"VNC display {VNC_DISPLAY} not running"
        assert 'screen #0' in result.stdout, result.stdout[:500]

    def test_xdotool_available(self):
        """Check xdotool is installed and executes."""
        assert shutil.which('xdotool'), "xdotool not installed"
        result = subprocess.run(['xdotool', 'version'], capture_output=True, text=True,
                                timeout=30)
        assert result.returncode == 0, result.stderr
        assert 'xdotool' in result.stdout.lower()

    def test_chromium_available(self):
        """Check Chromium is installed and executes."""
        assert shutil.which('chromium-browser'), "chromium-browser not installed"
        result = subprocess.run(['chromium-browser', '--version'], capture_output=True,
                                text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        assert 'chromium' in result.stdout.lower()


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-m', 'browser'])
