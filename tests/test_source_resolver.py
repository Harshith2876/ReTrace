"""Unit tests for the 5-layer universal source resolver and upgraded source_jump."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from ghosttrace.extractors.source_resolver import (
    SourceResolver,
    parse_lnk_target,
    to_file_uri,
)
from ghosttrace.extractors.uia_windows import WindowsUIAProvider, clean_ui_text_lines
from ghosttrace.recall.source_jump import (
    execute_jump,
    resolve_jump_target,
    reveal_in_explorer,
)
from ghosttrace.ui.hotkey_bar import middle_truncate_link


def _build_synthetic_lnk(target_path: str) -> bytes:
    """Construct a minimal valid MS-SHLLINK binary payload pointing to ``target_path``."""
    header = bytearray(76)
    struct.pack_into("<I", header, 0, 0x4C)  # HeaderSize
    struct.pack_into("<I", header, 20, 0x02)  # HasLinkInfo

    uni_bytes = (target_path + "\x00").encode("utf-16-le")
    link_info_header_size = 0x24
    link_info_size = link_info_header_size + len(uni_bytes)
    link_info = bytearray(link_info_size)
    struct.pack_into("<III", link_info, 0, link_info_size, link_info_header_size, 0x01)
    struct.pack_into("<II", link_info, 28, link_info_header_size, 0)
    link_info[link_info_header_size:] = uni_bytes
    return bytes(header) + bytes(link_info)


def test_layer1_browser_and_explorer_folder_resolution(tmp_path) -> None:
    folder = tmp_path / "Projects" / "traceback"
    folder.mkdir(parents=True)
    local_pdf = folder / "paper.pdf"
    local_pdf.write_bytes(b"%PDF-1.4")

    resolver = SourceResolver(
        recent_dirs=[],
        user_dirs=[],
        vscode_storage_paths=[],
        explorer_com_lookup=lambda _hwnd: str(folder),
    )

    # Web URL and local file:/// opened in browser are preserved
    res_web = resolver.resolve(
        app_name="chrome.exe",
        window_title="Docs - Google Chrome",
        browser_source_uri="https://docs.python.org/3/",
    )
    assert res_web.source_uri == "https://docs.python.org/3/"
    assert res_web.layer == "uia_browser"

    res_pdf_browser = resolver.resolve(
        app_name="chrome.exe",
        window_title="paper.pdf - Page 4 of 10",
        browser_source_uri=to_file_uri(local_pdf),
    )
    assert res_pdf_browser.source_uri == local_pdf.resolve().as_uri()
    assert res_pdf_browser.source_locator == "page=4"
    assert res_pdf_browser.layer == "uia_browser"

    # Explorer folder resolved via Shell.Application COM matching HWND
    res_exp = resolver.resolve(
        app_name="explorer.exe",
        window_title="traceback",
        hwnd=12345,
    )
    assert res_exp.source_uri == folder.resolve().as_uri()
    assert res_exp.layer == "uia_explorer"


def test_layer2_process_cmdline_and_open_files(tmp_path) -> None:
    pdf_file = tmp_path / "Quarterly_Report.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    img_file = tmp_path / "architecture_diagram.png"
    img_file.write_bytes(b"\x89PNG")
    sys_dll = tmp_path / "Windows" / "System32" / "helper.dll"
    sys_dll.parent.mkdir(parents=True)
    sys_dll.write_bytes(b"dll")

    # 2a: cmdline match
    resolver_cmd = SourceResolver(
        recent_dirs=[],
        user_dirs=[],
        vscode_storage_paths=[],
        process_inspector=lambda _pid: (
            ["--flag", str(sys_dll), str(pdf_file)],
            [],
        ),
    )
    res_cmd = resolver_cmd.resolve(
        app_name="AcroRd32.exe",
        window_title="Quarterly_Report.pdf - Page 3 of 12 - Adobe Acrobat Reader",
        pid=999,
    )
    assert res_cmd.source_uri == pdf_file.resolve().as_uri()
    assert res_cmd.source_locator == "page=3"
    assert res_cmd.layer == "process_cmdline"

    # 2b: open_files fallback when cmdline is empty
    resolver_open = SourceResolver(
        recent_dirs=[],
        user_dirs=[],
        vscode_storage_paths=[],
        process_inspector=lambda _pid: (
            [],
            [str(sys_dll), str(img_file)],
        ),
    )
    res_open = resolver_open.resolve(
        app_name="Photos.exe",
        window_title="architecture_diagram.png - Photos",
        pid=1001,
    )
    assert res_open.source_uri == img_file.resolve().as_uri()
    assert res_open.layer == "process_open_files"


def test_layer3_recent_lnk_binary_parser_and_stem_matching(tmp_path) -> None:
    docs_dir = tmp_path / "MyDocs"
    docs_dir.mkdir()
    docx_file = docs_dir / "Notes.docx"
    docx_file.write_bytes(b"PK\x03\x04")

    recent_dir = tmp_path / "Recent"
    recent_dir.mkdir()
    lnk_file = recent_dir / "Notes.docx.lnk"
    lnk_file.write_bytes(_build_synthetic_lnk(str(docx_file)))

    assert parse_lnk_target(lnk_file) == str(docx_file)

    resolver = SourceResolver(
        recent_dirs=[recent_dir],
        user_dirs=[],
        vscode_storage_paths=[],
        process_inspector=lambda _pid: ([], []),
    )
    res = resolver.resolve(
        app_name="WINWORD.EXE",
        window_title="Notes - Word",
        pid=2222,
    )
    assert res.source_uri == docx_file.resolve().as_uri()
    assert res.layer == "recent_lnk"


def test_layer4_neighbor_dir_cache_resolves_swiped_adjacent_photo(tmp_path) -> None:
    album_dir = tmp_path / "VacationPhotos"
    album_dir.mkdir()
    photo1 = album_dir / "IMG_001.jpg"
    photo2 = album_dir / "IMG_002.jpg"
    photo1.write_bytes(b"jpg1")
    photo2.write_bytes(b"jpg2")

    recent_dir = tmp_path / "Recent"
    recent_dir.mkdir()
    (recent_dir / "IMG_001.jpg.lnk").write_bytes(_build_synthetic_lnk(str(photo1)))

    screenshots_dir = tmp_path / "Pictures" / "Screenshots"
    screenshots_dir.mkdir(parents=True)
    shot = screenshots_dir / "Screenshot_99.png"
    shot.write_bytes(b"png")

    resolver = SourceResolver(
        recent_dirs=[recent_dir],
        user_dirs=[screenshots_dir],
        vscode_storage_paths=[],
        process_inspector=lambda _pid: ([], []),
    )

    # First image resolved via recent_lnk records album_dir in LRU cache
    res1 = resolver.resolve(app_name="Photos.exe", window_title="IMG_001.jpg - Photos")
    assert res1.source_uri == photo1.resolve().as_uri()
    assert res1.layer == "recent_lnk"

    # Swiping to IMG_002.jpg (not in Recent) resolves instantly via neighbor_dir
    res2 = resolver.resolve(app_name="Photos.exe", window_title="IMG_002.jpg - Photos")
    assert res2.source_uri == photo2.resolve().as_uri()
    assert res2.layer == "neighbor_dir"

    # Newly saved screenshot in Pictures/Screenshots resolves via user_dirs
    res3 = resolver.resolve(app_name="ScreenSketch.exe", window_title="Screenshot_99.png - Snipping Tool")
    assert res3.source_uri == shot.resolve().as_uri()
    assert res3.layer == "user_dirs"


def test_layer5_vscode_storage_json_workspace_and_breadcrumb_resolution(tmp_path) -> None:
    ws_root = tmp_path / "traceback"
    target_file = ws_root / "src" / "ghosttrace" / "capture" / "media_filter.py"
    target_file.parent.mkdir(parents=True)
    target_file.write_text("def evaluate_media_filter(): pass\n", encoding="utf-8")

    storage_json = tmp_path / "storage.json"
    storage_json.write_text(
        json.dumps(
            {
                "windowsState": {
                    "lastActiveWindow": {"folder": ws_root.resolve().as_uri()}
                }
            }
        ),
        encoding="utf-8",
    )

    resolver = SourceResolver(
        recent_dirs=[],
        user_dirs=[],
        vscode_storage_paths=[storage_json],
        process_inspector=lambda _pid: ([], []),
    )

    # Unsaved marker + breadcrumb resolves exact file
    res_file = resolver.resolve(
        app_name="code.exe",
        window_title="● media_filter.py - traceback - Visual Studio Code",
        extracted_text="src > ghosttrace > capture > media_filter.py\ndef evaluate_media_filter():",
    )
    assert res_file.source_uri == target_file.resolve().as_uri()
    assert res_file.layer == "vscode_workspace"

    # Non-file tab (Settings) falls back to workspace folder URI
    res_folder = resolver.resolve(
        app_name="code.exe",
        window_title="Settings - traceback - Visual Studio Code",
        extracted_text="User Settings",
    )
    assert res_folder.source_uri == ws_root.resolve().as_uri()
    assert res_folder.layer == "vscode_folder"

    # VS Code menu bar noise is stripped cleanly from UI text
    cleaned_ide_text = clean_ui_text_lines(
        ["File", "Edit", "Selection", "File Edit Selection View Go Run Terminal Help", "def evaluate_media_filter():"],
        is_ide=True,
    )
    assert cleaned_ide_text == "def evaluate_media_filter():"


def test_source_jump_ide_reuse_window_and_reveal_in_explorer(tmp_path, monkeypatch) -> None:
    sample_py = tmp_path / "media_filter.py"
    sample_py.write_text("# code\n", encoding="utf-8")
    sample_uri = sample_py.resolve().as_uri()

    # VS Code capture launches `code --reuse-window <local_path>`
    monkeypatch.setattr("shutil.which", lambda name: r"C:\VSCode\bin\code.cmd" if "code" in name else None)
    ran_cmds: list[list[str]] = []
    act_ide = resolve_jump_target(sample_uri, app_name="code.exe")
    assert act_ide.kind == "local_file"
    assert execute_jump(act_ide, ide_runner=ran_cmds.append) is True
    assert ran_cmds == [[r"C:\VSCode\bin\code.cmd", "--reuse-window", act_ide.target]]

    # Non-IDE file uses OS file opener
    opened_files: list[str] = []
    act_pdf = resolve_jump_target(sample_uri, app_name="AcroRd32.exe")
    assert execute_jump(act_pdf, file_opener=opened_files.append) is True
    assert opened_files == [act_pdf.target]

    # reveal_in_explorer runs explorer /select,<path> for files and explorer <dir> for folders
    reveal_cmds: list[list[str]] = []
    assert reveal_in_explorer(sample_uri, runner=reveal_cmds.append) is True
    assert reveal_cmds[0] == ["explorer", f"/select,{act_ide.target}"]

    assert reveal_in_explorer(tmp_path.resolve().as_uri(), runner=reveal_cmds.append) is True
    assert reveal_cmds[1] == ["explorer", str(tmp_path.resolve())]

    # middle_truncate_link strips file:/// cleanly for single-line display
    formatted = middle_truncate_link(sample_uri, max_len=48)
    assert formatted.startswith("↗ ")
    assert "file:///" not in formatted


def test_non_explorer_apps_never_return_bare_drive_root_and_route_to_desktop_jump(tmp_path) -> None:
    from ghosttrace.ui.hotkey_bar import shorten_source_link

    recent_dir = tmp_path / "Recent"
    recent_dir.mkdir()
    # Even if a .lnk points to bare drive root D:\, non-Explorer apps must never resolve to file:///D:/
    (recent_dir / "WhatsApp.lnk").write_bytes(_build_synthetic_lnk("D:\\"))

    resolver = SourceResolver(
        recent_dirs=[recent_dir],
        user_dirs=[],
        vscode_storage_paths=[],
        process_inspector=lambda _pid: ([], []),
    )

    wa_chat = resolver.resolve(
        app_name="whatsapp.root.exe",
        window_title="Shilpa - WhatsApp",
    )
    assert wa_chat.source_uri == "whatsapp://chat?name=Shilpa"
    assert not (wa_chat.source_uri or "").startswith("file:///D:")

    wa_home = resolver.resolve(
        app_name="whatsapp.root.exe",
        window_title="WhatsApp",
    )
    assert wa_home.source_uri == "app://whatsapp.root.exe"

    sp_res = resolver.resolve(
        app_name="spotify.exe",
        window_title="Spotify Premium",
    )
    assert sp_res.source_uri == "app://spotify.exe"

    ag_res = resolver.resolve(
        app_name="antigravity.exe",
        window_title="Antigravity Workspace",
    )
    assert ag_res.source_uri == "app://antigravity.exe"

    # Link formatting & Reveal suppression
    act_wa_chat = resolve_jump_target(wa_chat.source_uri, app_name="whatsapp.root.exe")
    assert shorten_source_link(act_wa_chat, wa_chat.source_uri) == "↗ WhatsApp • Shilpa"
    assert reveal_in_explorer(wa_chat.source_uri, app_name="whatsapp.root.exe") is False

    act_wa_home = resolve_jump_target(wa_home.source_uri, app_name="whatsapp.root.exe")
    assert shorten_source_link(act_wa_home, wa_home.source_uri) == "↗ Open WhatsApp"
    assert reveal_in_explorer(wa_home.source_uri, app_name="whatsapp.root.exe") is False

    act_sp = resolve_jump_target(sp_res.source_uri, app_name="spotify.exe")
    assert shorten_source_link(act_sp, sp_res.source_uri) == "↗ Open Spotify"
    assert reveal_in_explorer(sp_res.source_uri, app_name="spotify.exe") is False

    # Legacy file:///D:/ row on non-Explorer app must hide Reveal and display Open <App>
    act_legacy_ag = resolve_jump_target("file:///D:/", app_name="antigravity.exe")
    assert act_legacy_ag.kind == "app_focus"
    assert shorten_source_link(act_legacy_ag, "file:///D:/") == "↗ Open Antigravity"
    assert reveal_in_explorer("file:///D:/", app_name="antigravity.exe") is False

    # Explorer bare drive root remains local_file and revealable
    act_explorer = resolve_jump_target("file:///D:/", app_name="explorer.exe")
    assert act_explorer.kind == "local_file"
