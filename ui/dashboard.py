"""DearPyGui modern sidebar-navigated head tracking dashboard."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import dearpygui.dearpygui as dpg
import numpy as np

from core.filters import AXES
from core.profiles import ProfileManager, TrackingProfile
from core.tracker import HeadTracker, PREVIEW_HEIGHT, PREVIEW_WIDTH
from ui.hotkey_tray import GlobalHotkeyManager, SystemTrayManager, set_window_visible

VIEWPORT_TITLE = "HeadTrack Studio"
SIDEBAR_W = 240
AVATAR_W = 420
AVATAR_H = 300
OUTPUT_MODE_LABELS = {
    "freetrack": "Direct FreeTrack (No OpenTrack)",
    "opentrack_udp": "OpenTrack UDP (127.0.0.1:4242)",
}
LABEL_TO_OUTPUT_MODE = {v: k for k, v in OUTPUT_MODE_LABELS.items()}

# Stylized 3D wireframe racing helmet / head vertices (x: right, y: up, z: forward)
_AVATAR_VERTS = np.array(
    [
        (-0.85,  0.95, -0.60),
        ( 0.85,  0.95, -0.60),
        ( 0.78,  0.95,  0.65),
        (-0.78,  0.95,  0.65),
        (-0.95, -0.25, -0.75),
        ( 0.95, -0.25, -0.75),
        ( 0.85, -0.15,  0.85),
        (-0.85, -0.15,  0.85),
        (-0.65, -0.95, -0.50),
        ( 0.65, -0.95, -0.50),
        ( 0.55, -0.90,  0.95),
        (-0.55, -0.90,  0.95),
        (-0.68,  0.42,  0.92),
        ( 0.68,  0.42,  0.92),
        ( 0.62, -0.08,  1.00),
        (-0.62, -0.08,  1.00),
        ( 0.00,  0.18,  0.95),
        ( 0.00,  0.18,  1.85),
    ],
    dtype=np.float64,
)

_AVATAR_EDGES: List[Tuple[int, int, Tuple[int, int, int, int], float]] = [
    (0, 1, (130, 145, 170, 220), 1.6),
    (1, 2, (130, 145, 170, 220), 1.6),
    (2, 3, (130, 145, 170, 220), 1.6),
    (3, 0, (130, 145, 170, 220), 1.6),
    (4, 5, (110, 125, 150, 200), 1.6),
    (5, 6, (150, 165, 190, 220), 1.6),
    (6, 7, (150, 165, 190, 220), 1.6),
    (7, 4, (110, 125, 150, 200), 1.6),
    (8, 9, (100, 115, 135, 180), 1.6),
    (9, 10, (140, 155, 180, 210), 1.6),
    (10, 11, (140, 155, 180, 210), 1.6),
    (11, 8, (100, 115, 135, 180), 1.6),
    (0, 4, (110, 125, 150, 190), 1.6),
    (1, 5, (110, 125, 150, 190), 1.6),
    (2, 6, (160, 175, 200, 230), 1.9),
    (3, 7, (160, 175, 200, 230), 1.9),
    (4, 8, (100, 115, 135, 180), 1.6),
    (5, 9, (100, 115, 135, 180), 1.6),
    (6, 10, (150, 165, 190, 220), 1.9),
    (7, 11, (150, 165, 190, 220), 1.9),
    # Glowing visor (blue accent)
    (12, 13, (65, 150, 255, 255), 2.8),
    (13, 14, (65, 150, 255, 255), 2.8),
    (14, 15, (65, 150, 255, 255), 2.8),
    (15, 12, (65, 150, 255, 255), 2.8),
    # Forward gaze vector (off-white)
    (16, 17, (235, 242, 255, 255), 3.0),
]

_NAV_PAGES: Tuple[Tuple[str, str], ...] = (
    ("page_tracker", "Live Tracker"),
    ("page_tuning", "Tuning & Curve"),
    ("page_axes", "Axes & Output"),
)


class HeadTrackDashboard:
    """Modern sidebar-navigated DearPyGui dashboard with 3D avatar, tray & hotkeys."""

    def __init__(self, profile_manager: ProfileManager, tracker: HeadTracker, initial_profile: TrackingProfile) -> None:
        self.profile_manager = profile_manager
        self.tracker = tracker
        self.profile = initial_profile
        self._quit_requested = False
        self._active_page = "page_tracker"
        self._nav_themes: Dict[str, int] = {}
        self._large_font: int | None = None

        self._hotkeys = GlobalHotkeyManager(
            on_calibrate=self.tracker.request_calibrate,
            on_toggle_pause=self.tracker.toggle_pause,
        )
        self._tray = SystemTrayManager(
            on_show=self._restore_from_tray,
            on_calibrate=self.tracker.request_calibrate,
            on_toggle_pause=self.tracker.toggle_pause,
            on_quit=self._request_quit,
        )

    def _restore_from_tray(self) -> None:
        set_window_visible(VIEWPORT_TITLE, True)

    def _request_quit(self) -> None:
        self._quit_requested = True

    def _switch_page(self, page_tag: str) -> None:
        self._active_page = page_tag
        for tag, _label in _NAV_PAGES:
            is_active = tag == page_tag
            if is_active:
                dpg.show_item(tag)
            else:
                dpg.hide_item(tag)
            dpg.bind_item_theme(f"nav_{tag}", self._nav_themes["active" if is_active else "idle"])

    def _sync_profile_from_ui(self) -> None:
        self.profile.min_cutoff = dpg.get_value("slider_min_cutoff")
        self.profile.beta = dpg.get_value("slider_beta")
        self.profile.use_response_curve = dpg.get_value("chk_use_curve")
        self.profile.deadzone = dpg.get_value("slider_deadzone")
        self.profile.yaw_limit = dpg.get_value("slider_yaw_limit")
        self.profile.max_yaw_angle = dpg.get_value("slider_max_yaw")
        self.profile.curve_exponent = dpg.get_value("slider_exponent")
        self.profile.yaw_sensitivity = dpg.get_value("slider_linear_sens")
        self.profile.eye_gaze_enabled = dpg.get_value("chk_eye_gaze")
        self.profile.eye_gaze_max_angle = dpg.get_value("slider_gaze_angle")
        self.profile.eye_gaze_deadzone = dpg.get_value("slider_gaze_deadzone")
        self.profile.show_landmarks = dpg.get_value("chk_landmarks")
        self.profile.show_axes = dpg.get_value("chk_axes")
        mode_label = dpg.get_value("combo_output_mode")
        self.profile.output_mode = LABEL_TO_OUTPUT_MODE.get(mode_label, "freetrack")
        self.profile.opentrack_ip = dpg.get_value("input_ip")
        self.profile.opentrack_port = int(dpg.get_value("input_port"))

        for axis in AXES:
            self.profile.axes_enabled[axis] = dpg.get_value(f"chk_en_{axis}")
            self.profile.axes_inverted[axis] = dpg.get_value(f"chk_inv_{axis}")

        self.tracker.apply_profile(self.profile)

    def _apply_profile_to_ui(self, profile: TrackingProfile) -> None:
        self.profile = profile
        dpg.set_value("slider_min_cutoff", profile.min_cutoff)
        dpg.set_value("slider_beta", profile.beta)
        dpg.set_value("chk_use_curve", profile.use_response_curve)
        dpg.set_value("slider_deadzone", profile.deadzone)
        dpg.set_value("slider_yaw_limit", profile.yaw_limit)
        dpg.set_value("slider_max_yaw", profile.max_yaw_angle)
        dpg.set_value("slider_exponent", profile.curve_exponent)
        dpg.set_value("slider_linear_sens", profile.yaw_sensitivity)
        dpg.set_value("chk_eye_gaze", profile.eye_gaze_enabled)
        dpg.set_value("slider_gaze_angle", profile.eye_gaze_max_angle)
        dpg.set_value("slider_gaze_deadzone", profile.eye_gaze_deadzone)
        dpg.set_value("chk_landmarks", profile.show_landmarks)
        dpg.set_value("chk_axes", profile.show_axes)
        dpg.set_value("combo_output_mode", OUTPUT_MODE_LABELS.get(profile.output_mode, OUTPUT_MODE_LABELS["freetrack"]))
        dpg.set_value("input_ip", profile.opentrack_ip)
        dpg.set_value("input_port", profile.opentrack_port)

        for axis in AXES:
            dpg.set_value(f"chk_en_{axis}", profile.axes_enabled.get(axis, False))
            dpg.set_value(f"chk_inv_{axis}", profile.axes_inverted.get(axis, False))

        self.tracker.apply_profile(profile)

    def _on_profile_selected(self, _sender, app_data: str) -> None:
        loaded = self.profile_manager.load(app_data)
        self._apply_profile_to_ui(loaded)
        dpg.set_value("txt_save_status", f"Loaded '{loaded.name}'")

    def _on_save_profile(self) -> None:
        self.profile_manager.save(self.profile)
        dpg.set_value("txt_save_status", f"Saved '{self.profile.name}'")

    def _setup_theme(self) -> None:
        for font_path in (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\arial.ttf")):
            if font_path.is_file():
                with dpg.font_registry():
                    default_font = dpg.add_font(str(font_path), 20)
                    self._large_font = dpg.add_font(str(font_path), 25)
                dpg.bind_font(default_font)
                break

        with dpg.theme() as global_theme:
            with dpg.theme_component(dpg.mvAll):
                # Deeper Neutral Dark Gray + Off-White with Blue Accent (No Borders)
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (16, 16, 16))
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (24, 24, 24))
                dpg.add_theme_color(dpg.mvThemeCol_PopupBg, (28, 28, 28))
                dpg.add_theme_color(dpg.mvThemeCol_Border, (24, 24, 24))
                dpg.add_theme_color(dpg.mvThemeCol_Text, (240, 240, 240))
                dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (36, 36, 36))
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (46, 46, 46))
                dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (56, 56, 56))
                dpg.add_theme_color(dpg.mvThemeCol_Button, (43, 127, 255))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (68, 145, 255))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (30, 102, 220))
                dpg.add_theme_color(dpg.mvThemeCol_Header, (42, 42, 42))
                dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (43, 127, 255))
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (75, 150, 255))
                dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (110, 175, 255))
                dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (75, 150, 255))
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 14, 14)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 10, 8)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 8, 6)
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
                dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 8)
                dpg.add_theme_style(dpg.mvStyleVar_ChildBorderSize, 0)
                dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 0)
        dpg.bind_theme(global_theme)

        with dpg.theme() as nav_active_theme:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (43, 127, 255))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (68, 145, 255))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (30, 102, 220))
        with dpg.theme() as nav_idle_theme:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (32, 32, 32))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (44, 44, 44))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (54, 54, 54))
        self._nav_themes = {"active": nav_active_theme, "idle": nav_idle_theme}

    def _build_ui(self) -> None:
        blank_tex = np.zeros(PREVIEW_WIDTH * PREVIEW_HEIGHT * 4, dtype=np.float32)
        with dpg.texture_registry(show=False):
            dpg.add_raw_texture(
                width=PREVIEW_WIDTH,
                height=PREVIEW_HEIGHT,
                default_value=blank_tex,
                format=dpg.mvFormat_Float_rgba,
                tag="cam_texture",
            )

        profiles: List[str] = self.profile_manager.list_profiles()

        with dpg.window(tag="main_window", no_title_bar=True, no_resize=True, no_move=True):
            with dpg.group(horizontal=True):
                # Left Sidebar Navigation
                with dpg.child_window(width=SIDEBAR_W, height=-1, border=False):
                    dpg.add_text("INITIALIZING", tag="txt_status", color=(255, 200, 60))
                    dpg.add_separator()
                    dpg.add_spacer(height=4)

                    dpg.add_text("NAVIGATION", color=(140, 150, 170))
                    for page_tag, label in _NAV_PAGES:
                        dpg.add_button(
                            label=f"  {label}",
                            width=-1,
                            height=40,
                            tag=f"nav_{page_tag}",
                            user_data=page_tag,
                            callback=lambda _s, _a, page: self._switch_page(page),
                        )

                    dpg.add_spacer(height=12)
                    dpg.add_separator()
                    dpg.add_spacer(height=4)
                    dpg.add_text("PROFILE", color=(130, 140, 165))
                    dpg.add_combo(
                        items=profiles,
                        default_value=self.profile.name,
                        width=-1,
                        tag="combo_profile",
                        callback=self._on_profile_selected,
                    )
                    dpg.add_button(label="Save Profile", width=-1, callback=self._on_save_profile)
                    dpg.add_text("", tag="txt_save_status", color=(70, 235, 175))

                    dpg.add_spacer(height=12)
                    dpg.add_separator()
                    dpg.add_spacer(height=4)
                    dpg.add_text("QUICK ACTIONS", color=(130, 140, 165))
                    dpg.add_button(
                        label="Calibrate (F9)",
                        width=-1,
                        height=38,
                        callback=lambda: self.tracker.request_calibrate(),
                    )
                    dpg.add_button(
                        label="Pause / Resume (F10)",
                        width=-1,
                        height=38,
                        callback=lambda: self.tracker.toggle_pause(),
                    )
                    dpg.add_button(
                        label="Minimize",
                        width=-1,
                        height=38,
                        callback=lambda: dpg.minimize_viewport(),
                    )

                dpg.add_spacer(width=10)

                # Main Content Area
                with dpg.child_window(width=-1, height=-1, border=False):
                    # PAGE 1: LIVE TRACKER
                    with dpg.child_window(tag="page_tracker", width=-1, height=-1, border=False, show=True):
                        with dpg.group(horizontal=True):
                            # Camera Feed Card
                            with dpg.child_window(width=675, height=-1, border=False):
                                dpg.add_text("LIVE CAMERA", color=(240, 240, 240))
                                dpg.add_image("cam_texture", width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
                                dpg.add_spacer(height=8)
                                with dpg.group(horizontal=True):
                                    dpg.add_text("FPS: 0", tag="txt_fps", color=(238, 241, 246))
                                    dpg.add_spacer(width=20)
                                    dpg.add_text("Latency: 0.0 ms", tag="txt_latency", color=(75, 150, 255))
                                    dpg.add_spacer(width=20)
                                    dpg.add_text("MP: 0.0 | PnP: 0.0 ms", tag="txt_stage_ms", color=(185, 195, 210))
                                    dpg.add_spacer(width=20)
                                    dpg.add_text("SHM: 0", tag="txt_packets", color=(185, 195, 210))

                            # Right Card: 3D Game Output Avatar + Pose Readout
                            with dpg.child_window(width=-1, height=-1, border=False):
                                dpg.add_text("GAME OUTPUT AVATAR", color=(220, 228, 240))
                                with dpg.drawlist(width=AVATAR_W, height=AVATAR_H, tag="avatar_canvas"):
                                    cx, cy = AVATAR_W / 2.0, AVATAR_H / 2.0
                                    dpg.draw_circle((cx, cy), 92, color=(48, 54, 68, 140), thickness=1.2)
                                    dpg.draw_line((cx - 110, cy), (cx + 110, cy), color=(48, 54, 68, 110), thickness=1.0)
                                    dpg.draw_line((cx, cy - 100), (cx, cy + 100), color=(48, 54, 68, 110), thickness=1.0)
                                    for idx, (_u, _v, color, thickness) in enumerate(_AVATAR_EDGES):
                                        dpg.draw_line((cx, cy), (cx, cy), color=color, thickness=thickness, tag=f"av_edge_{idx}")

                                dpg.add_spacer(height=10)
                                dpg.add_text("Output:", tag="txt_out_header", color=(255, 255, 255))
                                dpg.add_spacer(height=4)
                                with dpg.group(horizontal=True):
                                    with dpg.group():
                                        for axis in ("x", "y", "z"):
                                            dpg.add_text(
                                                f"{axis.upper():<2}: Disabled",
                                                tag=f"txt_out_{axis}",
                                                color=(255, 255, 255),
                                            )
                                    dpg.add_spacer(width=24)
                                    with dpg.group():
                                        for axis in ("yaw", "pitch", "roll"):
                                            dpg.add_text(
                                                f"{axis.upper():<5}: Disabled",
                                                tag=f"txt_out_{axis}",
                                                color=(255, 255, 255),
                                            )
                                if self._large_font is not None:
                                    dpg.bind_item_font("txt_out_header", self._large_font)
                                    for axis in AXES:
                                        dpg.bind_item_font(f"txt_out_{axis}", self._large_font)

                    # PAGE 2: TUNING & CURVE
                    with dpg.child_window(tag="page_tuning", width=-1, height=-1, border=False, show=False):
                        with dpg.child_window(width=-1, height=310, border=False):
                            dpg.add_text("RESPONSE CURVE & SENSITIVITY", color=(240, 240, 240))
                            dpg.add_spacer(height=4)
                            dpg.add_checkbox(
                                label="Enable Non-Linear Response Curve",
                                default_value=self.profile.use_response_curve,
                                tag="chk_use_curve",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_spacer(height=6)
                            dpg.add_slider_float(
                                label="Deadzone (deg)",
                                min_value=0.0,
                                max_value=5.0,
                                default_value=self.profile.deadzone,
                                width=460,
                                tag="slider_deadzone",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_slider_float(
                                label="Yaw Limit (deg)  [Lower = faster turn]",
                                min_value=3.0,
                                max_value=35.0,
                                default_value=self.profile.yaw_limit,
                                width=460,
                                tag="slider_yaw_limit",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_slider_float(
                                label="Max Game Angle (deg)",
                                min_value=20.0,
                                max_value=140.0,
                                default_value=self.profile.max_yaw_angle,
                                width=460,
                                tag="slider_max_yaw",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_slider_float(
                                label="Curve Exponent  [1.0=Linear, >1=Smooth center]",
                                min_value=0.5,
                                max_value=3.0,
                                default_value=self.profile.curve_exponent,
                                width=460,
                                tag="slider_exponent",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_slider_float(
                                label="Linear Sensitivity  [Used when curve disabled]",
                                min_value=0.5,
                                max_value=8.0,
                                default_value=self.profile.yaw_sensitivity,
                                width=460,
                                tag="slider_linear_sens",
                                callback=lambda: self._sync_profile_from_ui(),
                            )

                        dpg.add_spacer(height=10)
                        with dpg.child_window(width=-1, height=160, border=False):
                            dpg.add_text("ADAPTIVE ONE-EURO FILTER", color=(240, 240, 240))
                            dpg.add_spacer(height=4)
                            dpg.add_slider_float(
                                label="Min Cutoff (Hz)  [Lower = less jitter at rest]",
                                min_value=0.1,
                                max_value=5.0,
                                default_value=self.profile.min_cutoff,
                                width=460,
                                tag="slider_min_cutoff",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_slider_float(
                                label="Beta (Speed)  [Higher = less lag on fast turns]",
                                min_value=0.0,
                                max_value=0.3,
                                default_value=self.profile.beta,
                                width=460,
                                tag="slider_beta",
                                callback=lambda: self._sync_profile_from_ui(),
                            )

                        dpg.add_spacer(height=10)
                        with dpg.child_window(width=-1, height=190, border=False):
                            dpg.add_text("EYE GAZE ASSIST (MIRROR LOOK)", color=(240, 240, 240))
                            dpg.add_checkbox(
                                label="Enable Eye Gaze Assist",
                                default_value=self.profile.eye_gaze_enabled,
                                tag="chk_eye_gaze",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_slider_float(
                                label="Gaze Max Angle (deg)",
                                min_value=2.0,
                                max_value=30.0,
                                default_value=self.profile.eye_gaze_max_angle,
                                width=460,
                                tag="slider_gaze_angle",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_slider_float(
                                label="Gaze Deadzone",
                                min_value=0.05,
                                max_value=0.45,
                                default_value=self.profile.eye_gaze_deadzone,
                                width=460,
                                tag="slider_gaze_deadzone",
                                callback=lambda: self._sync_profile_from_ui(),
                            )

                    # PAGE 3: AXES & OUTPUT
                    with dpg.child_window(tag="page_axes", width=-1, height=-1, border=False, show=False):
                        with dpg.child_window(width=-1, height=340, border=False):
                            dpg.add_text("6-DoF AXIS CONFIGURATION", color=(240, 240, 240))
                            dpg.add_spacer(height=4)
                            for axis in AXES:
                                with dpg.group(horizontal=True):
                                    dpg.add_text(f"{axis.upper():<6}")
                                    dpg.add_checkbox(
                                        label="Enable",
                                        default_value=self.profile.axes_enabled.get(axis, False),
                                        tag=f"chk_en_{axis}",
                                        callback=lambda: self._sync_profile_from_ui(),
                                    )
                                    dpg.add_spacer(width=20)
                                    dpg.add_checkbox(
                                        label="Invert",
                                        default_value=self.profile.axes_inverted.get(axis, False),
                                        tag=f"chk_inv_{axis}",
                                        callback=lambda: self._sync_profile_from_ui(),
                                    )

                        dpg.add_spacer(height=10)
                        with dpg.child_window(width=-1, height=-1, border=False):
                            dpg.add_text("AR OVERLAY & OUTPUT PROTOCOL", color=(240, 240, 240))
                            dpg.add_spacer(height=4)
                            with dpg.group(horizontal=True):
                                dpg.add_checkbox(
                                    label="AR Face Mesh",
                                    default_value=self.profile.show_landmarks,
                                    tag="chk_landmarks",
                                    callback=lambda: self._sync_profile_from_ui(),
                                )
                                dpg.add_spacer(width=20)
                                dpg.add_checkbox(
                                    label="3D Head Axes",
                                    default_value=self.profile.show_axes,
                                    tag="chk_axes",
                                    callback=lambda: self._sync_profile_from_ui(),
                                )

                            dpg.add_spacer(height=8)
                            dpg.add_combo(
                                items=list(OUTPUT_MODE_LABELS.values()),
                                default_value=OUTPUT_MODE_LABELS.get(
                                    self.profile.output_mode, OUTPUT_MODE_LABELS["freetrack"]
                                ),
                                width=380,
                                tag="combo_output_mode",
                                callback=lambda: self._sync_profile_from_ui(),
                            )
                            dpg.add_text("NPClient DLL: Checking...", tag="txt_dll_status", color=(185, 195, 210))
                            dpg.add_spacer(height=6)
                            with dpg.group(horizontal=True):
                                dpg.add_input_text(
                                    label="UDP IP",
                                    default_value=self.profile.opentrack_ip,
                                    width=180,
                                    tag="input_ip",
                                    callback=lambda: self._sync_profile_from_ui(),
                                )
                                dpg.add_spacer(width=16)
                                dpg.add_input_int(
                                    label="Port",
                                    default_value=self.profile.opentrack_port,
                                    width=140,
                                    tag="input_port",
                                    callback=lambda: self._sync_profile_from_ui(),
                                )

        self._switch_page("page_tracker")

    def _update_frame(self) -> None:
        snap = self.tracker.get_snapshot()

        if snap.frame_rgba is not None:
            dpg.set_value("cam_texture", snap.frame_rgba)

        if snap.camera_error:
            dpg.set_value("txt_status", "CAMERA ERROR")
            dpg.configure_item("txt_status", color=(255, 80, 80))
        elif snap.paused:
            dpg.set_value("txt_status", "PAUSED (F10)")
            dpg.configure_item("txt_status", color=(255, 200, 60))
        elif snap.tracking_active:
            dpg.set_value("txt_status", "TRACKING ACTIVE")
            dpg.configure_item("txt_status", color=(70, 235, 175))
        else:
            dpg.set_value("txt_status", "SEARCHING FACE...")
            dpg.configure_item("txt_status", color=(255, 180, 70))

        lat = snap.latency
        dpg.set_value("txt_fps", f"FPS: {snap.fps:.0f}")
        dpg.set_value("txt_latency", f"Latency: {lat['total_ms']:.1f} ms")
        dpg.set_value("txt_stage_ms", f"MP: {lat['inference_ms']:.1f} | Out: {lat['pnp_udp_ms']:.1f} ms")
        out_label = "SHM" if snap.output_mode == "freetrack" else "UDP"
        dpg.set_value("txt_packets", f"{out_label}: {snap.packets_sent}")
        if snap.freetrack_dll_found:
            dpg.set_value("txt_dll_status", "NPClient64.dll: Found (Ready for Direct FreeTrack)")
            dpg.configure_item("txt_dll_status", color=(70, 235, 175))
        else:
            dpg.set_value("txt_dll_status", "NPClient64.dll: Missing (Place in ./libs or install OpenTrack)")
            dpg.configure_item("txt_dll_status", color=(255, 180, 70))

        self._update_avatar(snap.pose_out)
        self._update_output_readout(snap.pose_out)

    @staticmethod
    def _project_avatar(pout: dict) -> np.ndarray:
        """Project 3D helmet vertices using the exact game-output 6-DoF pose."""
        yaw = math.radians(pout.get("yaw", 0.0))
        pitch = math.radians(pout.get("pitch", 0.0))
        roll = math.radians(pout.get("roll", 0.0))

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)

        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
        rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        rot = rz @ rx @ ry
        verts = _AVATAR_VERTS @ rot.T

        tx = max(-0.6, min(0.6, pout.get("x", 0.0) * 0.04))
        ty = max(-0.6, min(0.6, pout.get("y", 0.0) * 0.04))
        verts[:, 0] += tx
        verts[:, 1] += ty

        cx, cy_c = AVATAR_W / 2.0, AVATAR_H / 2.0
        cam_dist = 4.2
        scale = 235.0
        z_denom = np.maximum(cam_dist - verts[:, 2], 1.2)
        px = cx + (verts[:, 0] / z_denom) * scale
        py = cy_c - (verts[:, 1] / z_denom) * scale
        return np.column_stack((px, py))

    def _update_avatar(self, pout: dict) -> None:
        pts = self._project_avatar(pout)
        for idx, (u, v, _color, _thickness) in enumerate(_AVATAR_EDGES):
            dpg.configure_item(
                f"av_edge_{idx}",
                p1=(float(pts[u, 0]), float(pts[u, 1])),
                p2=(float(pts[v, 0]), float(pts[v, 1])),
            )

    def _update_output_readout(self, pout: dict) -> None:
        enabled = self.profile.axes_enabled
        for axis in AXES:
            tag = f"txt_out_{axis}"
            label = f"{axis.upper():<2}" if axis in ("x", "y", "z") else f"{axis.upper():<5}"
            if enabled.get(axis, False):
                unit = "deg" if axis in ("yaw", "pitch", "roll") else "cm"
                dpg.set_value(tag, f"{label}: {pout.get(axis, 0.0):+.1f} {unit}")
                dpg.configure_item(tag, color=(255, 255, 255))
            else:
                dpg.set_value(tag, f"{label}: Disabled")
                dpg.configure_item(tag, color=(150, 150, 150))

    def run(self) -> None:
        if sys.platform == "win32":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass
        dpg.create_context()
        self._setup_theme()
        self._build_ui()

        dpg.create_viewport(title=VIEWPORT_TITLE, width=1440, height=760, min_width=1280, min_height=700)
        dpg.setup_dearpygui()
        dpg.set_primary_window("main_window", True)
        dpg.show_viewport()

        self.tracker.start()
        self._hotkeys.start()
        self._tray.start()

        try:
            while dpg.is_dearpygui_running() and not self._quit_requested:
                self._update_frame()
                dpg.render_dearpygui_frame()
        finally:
            self._tray.stop()
            self._hotkeys.stop()
            self.tracker.stop()
            dpg.destroy_context()
