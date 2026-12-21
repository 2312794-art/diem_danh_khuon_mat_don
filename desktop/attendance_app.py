"""
Desktop = Monolithic AI Edge
- Toàn bộ: camera → detect → anti-spoof → SFace match chạy LOCAL (CPU)
- Chỉ gọi Central Server để: (1) tải gallery session (2) ghi kết quả (3) upload ảnh spoof
- Mục tiêu: E2E ≤150ms, video ≥25 FPS, cold-start <3s, RAM kiểm soát
"""
from __future__ import annotations

import time

t_start = time.perf_counter()

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from collections import deque

import numpy as np
import psutil
import requests

proc = psutil.Process(os.getpid())


def ram_mb() -> float:
    return proc.memory_info().rss / (1024 * 1024)


try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import customtkinter as ctk
    USE_CTK = True
except ImportError:
    import tkinter as ctk
    USE_CTK = False

# Edge AI monolithic
sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_ai import process_frame, warm_up, EdgeResult, ActiveLiveness, train_templates

API_BASE = os.getenv("FACE_API", "http://127.0.0.1:8000").rstrip("/")
try:
    import platform
    _host = platform.node() or "pc"
except Exception:
    _host = "pc"
DEVICE_INFO = f"edge-{_host}"
COLOR_PRIMARY = "#6046CA"
COLOR_PRIMARY_DARK = "#5037B5"
COLOR_TEXT = "#202534"
COLOR_MUTED = "#586174"
COLOR_SUCCESS = "#116743"
COLOR_ERROR = "#A32335"
COLOR_PENDING = "#884600"
COLOR_PAGE = "#F7F8FB"
COLOR_BORDER = "#E2E5ED"
COLOR_SELECTED = "#F0EDFF"


def ui_font(size=14, strong=False):
    # Negative Tk font sizes are pixels, matching the web scale.
    return ("Segoe UI Semibold" if strong else "Segoe UI", -size)


class StatusLabel(tk.Label):
    def configure(self, cnf=None, **options):
        if "fg" in options:
            options["bg"] = {
                COLOR_SUCCESS: "#E7F7EF",
                COLOR_PENDING: "#FFF3D9",
                COLOR_ERROR: "#FDECEF",
            }.get(options["fg"], COLOR_PAGE)
        return super().configure(cnf, **options)


# Xử lý nhận diện mỗi N frame để giữ ≥25 FPS hiển thị
PROCESS_EVERY_N_FRAMES = 2
MATCH_COOLDOWN_SEC = 2.0  # tránh điểm danh trùng liên tục cùng người


class FaceAttendanceApp:
    def __init__(self):
        if USE_CTK:
            ctk.set_appearance_mode("light")
            ctk.set_default_color_theme(str(Path(__file__).resolve().with_name("lavender.json")))
            self.root = ctk.CTk()
        else:
            self.root = tk.Tk()
        self.root.title("AI Edge — Điểm danh Gương mặt")
        self.root.geometry("1120x720")
        self.root.minsize(900, 720)
        if USE_CTK:
            self.root.configure(fg_color=COLOR_PAGE)
        else:
            self.root.configure(bg=COLOR_PAGE)
        self.root.option_add("*Font", ui_font())

        self.cap = None
        self.running = False
        self.session_id = None
        self.session_start_time = None
        self.late_after_seconds = 15 * 60
        self.countdown_after_id = None
        self.room = None
        self.class_name = ""
        self.gallery = []  # [(id, name, emb np)]
        self._gallery_empty_message = "Gallery rỗng — chưa có sinh viên đủ điều kiện nhận diện"
        self.students_by_id = {}
        self.attendance_rows = {}
        self.unknown_rows = 0
        self._unknown_active_iid = None
        self._unknown_embedding = None
        self._unknown_frame = None
        self._unknown_candidate = None
        self._candidate_query_embedding = None
        self._lookup_in_progress = False
        self._sent_request_student_ids = set()
        self._request_in_progress_ids = set()
        self.last_match_uid = None
        self.last_match_time = 0.0
        self.frame_i = 0
        self.fps_times = deque(maxlen=30)
        self._metric_frame_count = 0
        self._metric_latencies_ms = []
        self._metric_fps = []
        self._metric_ram_peak_mb = ram_mb()
        self._metric_last_log = 0.0
        self.last_result: Optional[EdgeResult] = None
        self._active_liveness = ActiveLiveness()
        self._lock = threading.Lock()
        self._ui_thread_id = threading.get_ident()
        self._sync_generation = 0
        self._syncing = False
        self._closing = False
        self._heartbeat_stop = threading.Event()
        self._heartbeat_api_base = API_BASE

        self._build_ui()
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()
        # Cold-start models trên thread phụ
        threading.Thread(target=self._cold_start, daemon=True).start()

    def _camera_status(self):
        if not HAS_CV2:
            return "unavailable"
        return "running" if self.running else "stopped"

    def _heartbeat_loop(self):
        while not self._heartbeat_stop.is_set():
            try:
                requests.post(
                    f"{self._heartbeat_api_base}/api/desktop/heartbeat",
                    json={"station_id": DEVICE_INFO, "camera_status": self._camera_status()},
                    timeout=2,
                )
            except requests.RequestException:
                pass
            self._heartbeat_stop.wait(12)

    def _cold_start(self):
        try:
            warm_up()
        except Exception as e:
            self.log(f"Warm-up lỗi: {e}")
            return
        self.log(f"Cold-start: {time.perf_counter() - t_start:.2f} s")
        if not self.running:
            self.log(f"RAM Idle: {ram_mb():.1f} MB")
        else:
            self.log("RAM Idle: skipped (camera started before model warm-up finished)")

    def _build_ui(self):
        header = tk.Frame(self.root, bg="white", highlightthickness=1, highlightbackground=COLOR_BORDER)
        header.pack(fill="x", padx=24, pady=(24, 16))
        controls = tk.Frame(header, bg="white")
        controls.pack(fill="x", padx=16, pady=12)
        controls.columnconfigure(2, weight=1)
        tk.Label(controls, text="Face Attendance", font=ui_font(24, True),
                 fg=COLOR_TEXT, bg="white").grid(row=0, column=0, padx=(0, 24))

        def field(column, title, width):
            tk.Label(controls, text=title, font=ui_font(13, True), fg=COLOR_MUTED,
                     bg="white").grid(row=0, column=column, padx=(0, 8))
            if USE_CTK:
                entry = ctk.CTkEntry(controls, width=width, height=40)
            else:
                entry = tk.Entry(controls, width=width // 9, relief="flat", highlightthickness=1,
                                 highlightbackground=COLOR_BORDER, highlightcolor=COLOR_PRIMARY)
            entry.grid(row=0, column=column + 1, sticky="nsew", padx=(0, 16))
            return entry

        def button(parent, title, command, primary=False):
            bg = COLOR_PRIMARY if primary else COLOR_SELECTED
            fg = "white" if primary else COLOR_PRIMARY_DARK
            if USE_CTK:
                return ctk.CTkButton(parent, text=title, command=command, height=40,
                                     font=("Segoe UI Semibold", 14), fg_color=bg,
                                     text_color=fg, text_color_disabled=COLOR_SELECTED if primary else COLOR_MUTED,
                                     hover_color=COLOR_PRIMARY_DARK if primary else COLOR_BORDER)
            return tk.Button(parent, text=title, command=command, bg=bg, fg=fg,
                             activebackground=COLOR_PRIMARY_DARK, activeforeground="white",
                             font=ui_font(14, True), relief="flat", padx=12, pady=8)

        self.api_entry = field(1, "API", 120)
        self.api_entry.insert(0, API_BASE)
        self.room_entry = field(3, "Phòng", 88)
        self.connect_btn = button(controls, "Đồng bộ buổi học", self.connect_session, True)
        self.connect_btn.grid(row=0, column=5, padx=(0, 8))
        self.start_btn = button(controls, "Bắt đầu camera", self.toggle_camera)
        self.start_btn.configure(state="disabled")
        self.start_btn.grid(row=0, column=6)
        self.status_label = tk.Label(controls, width=1, text="● Chưa kết nối", fg=COLOR_MUTED,
                                     bg="white", anchor="w", font=ui_font())
        self.status_label.grid(row=1, column=0, columnspan=5, sticky="ew", pady=(8, 0))
        self.fps_label = tk.Label(controls, text="FPS: — | Latency: —", fg=COLOR_MUTED,
                                  bg="white", font=ui_font(13))
        self.fps_label.grid(row=1, column=5, columnspan=2, sticky="e", pady=(8, 0))

        body = tk.Frame(self.root, bg=COLOR_PAGE)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 24))
        body.columnconfigure(0, weight=2, uniform="panel")
        body.columnconfigure(1, weight=1, uniform="panel")
        body.rowconfigure(1, weight=1)

        def card():
            return tk.Frame(body, bg="white", highlightthickness=1, highlightbackground=COLOR_BORDER)

        camera = card()
        camera.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 8))
        camera.pack_propagate(False)
        self.camera_hint = tk.Label(camera, text="Đồng bộ buổi học để bật camera",
                                    bg=COLOR_SELECTED, fg=COLOR_PRIMARY_DARK,
                                    font=ui_font(22, True), pady=12, wraplength=500)
        self.camera_hint.pack(side="bottom", fill="x", padx=16, pady=(8, 16))
        self.camera_hint.bind("<Configure>", lambda e: self.camera_hint.configure(
            wraplength=max(200, e.width - 24)))
        self.video_label = tk.Label(camera, text="Camera chưa bật", fg="white", bg="#151821",
                                    font=ui_font(18, True), borderwidth=0)
        self.video_label.pack(fill="both", expand=True, padx=16, pady=(16, 0))

        info = card()
        info.grid(row=0, column=1, sticky="nsew", padx=(8, 0), pady=(0, 16))
        tk.Label(info, text="Hạn điểm danh", font=ui_font(13, True), fg=COLOR_MUTED,
                 bg="white").pack(pady=(12, 0))
        self.attendance_countdown_label = tk.Label(info, text="Chưa đồng bộ buổi học",
                                                   fg=COLOR_MUTED, bg="white", font=ui_font(18, True))
        self.attendance_countdown_label.pack(fill="x", padx=16)
        self.student_status_label = StatusLabel(info, text="Nhìn thẳng vào camera", fg=COLOR_MUTED,
                                                bg=COLOR_PAGE, font=ui_font(14, True), pady=8, justify="center")
        self.student_status_label.pack(fill="x", padx=16, pady=8)

        def detail(text, name=False):
            label = tk.Label(info, text=text, bg="white", anchor="w", justify="left",
                             fg=COLOR_TEXT if name else COLOR_MUTED,
                             font=ui_font(22, True) if name else ui_font())
            label.pack(fill="x", padx=16, pady=(0, 4))
            return label

        self.student_name_label = detail("Chưa nhận diện", True)
        self.student_code_label = detail("Mã sinh viên: —")
        self.student_class_label = detail("Lớp: —")
        self.student_time_label = detail("Thời gian: —")
        self.student_time_label.pack_configure(pady=(0, 12))
        self.lookup_button = button(info, "Tìm sinh viên trong toàn hệ thống", self.lookup_unknown_student)
        self.approve_button = button(info, "Gửi yêu cầu giảng viên thêm vào lớp", self.send_student_request)
        for action in (self.lookup_button, self.approve_button):
            action.configure(state="disabled")

        def wrap_details(event):
            for label in (self.student_status_label, self.student_name_label, self.student_class_label,
                          self.student_time_label):
                label.configure(wraplength=max(180, event.width - 40))

        info.bind("<Configure>", wrap_details)
        list_card = card()
        list_card.grid(row=1, column=1, sticky="nsew", padx=(8, 0))
        list_card.pack_propagate(False)
        list_header = tk.Frame(list_card, bg="white")
        list_header.pack(fill="x", padx=16, pady=(12, 8))
        tk.Label(list_header, text="Danh sách điểm danh", fg=COLOR_TEXT, bg="white",
                 font=ui_font(18, True)).pack(side="left")
        self.attendance_count_label = tk.Label(list_header, text="0", fg=COLOR_PRIMARY_DARK,
                                               bg=COLOR_SELECTED, font=ui_font(14, True), padx=8)
        self.attendance_count_label.pack(side="right")

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TNotebook", background="white", borderwidth=0)
        style.configure("TNotebook.Tab", font=ui_font(13, True), padding=(8, 4),
                        background=COLOR_PAGE, foreground=COLOR_MUTED)
        style.map("TNotebook.Tab", background=[("selected", COLOR_SELECTED)],
                  foreground=[("selected", COLOR_PRIMARY_DARK)])
        style.configure("Attendance.Treeview", rowheight=40, font=ui_font(), foreground=COLOR_TEXT,
                        background="white", fieldbackground="white", bordercolor=COLOR_BORDER)
        style.map("Attendance.Treeview", background=[("selected", COLOR_SELECTED)],
                  foreground=[("selected", COLOR_PRIMARY_DARK)])
        style.configure("Attendance.Treeview.Heading", font=ui_font(13, True), background=COLOR_PAGE,
                        foreground=COLOR_MUTED, bordercolor=COLOR_BORDER, padding=4)
        self.attendance_tabs = ttk.Notebook(list_card)
        self.attendance_tabs.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        def make_table(title, fields):
            tab = tk.Frame(self.attendance_tabs, bg="white")
            self.attendance_tabs.add(tab, text=title)
            tab.rowconfigure(0, weight=1)
            tab.columnconfigure(0, weight=1)
            table = ttk.Treeview(tab, columns=[key for key, _, _ in fields], show="headings",
                                 style="Attendance.Treeview", height=3)
            for key, heading, width in fields:
                table.heading(key, text=heading, anchor="w")
                table.column(key, width=width, minwidth=width, anchor="w")
            vertical = ttk.Scrollbar(tab, command=table.yview)
            horizontal = ttk.Scrollbar(tab, orient="horizontal", command=table.xview)
            table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
            table.grid(row=0, column=0, sticky="nsew")
            vertical.grid(row=0, column=1, sticky="ns")
            horizontal.grid(row=1, column=0, sticky="ew")
            return tab, table

        _, self.attendance_table = make_table("Đã điểm danh", [
            ("index", "STT", 48), ("student_code", "Mã SV", 104), ("name", "Họ tên", 184),
            ("class", "Lớp", 100), ("time", "Thời gian", 152), ("status", "Kết quả", 96)])
        self.attendance_table.configure(displaycolumns=("student_code", "name", "status", "time", "class", "index"))
        self.unknown_tab, self.unknown_table = make_table("Chưa khớp (0)", [
            ("index", "STT", 48), ("time", "Thời gian", 152),
            ("similarity", "Độ khớp", 88), ("message", "Trạng thái", 320)])

        def layout(event):
            if event.widget != self.root:
                return
            scale = ctk.ScalingTracker.get_window_scaling(self.root) if USE_CTK else 1
            narrow = event.width / scale < 1040
            margin = 12 if narrow else 24
            header.pack_configure(padx=margin, pady=(margin, 16))
            body.pack_configure(padx=margin, pady=(0, margin))
            camera.grid_configure(rowspan=1 if narrow else 2)
            list_card.grid_configure(column=0 if narrow else 1, columnspan=2 if narrow else 1,
                                     padx=0 if narrow else (8, 0))
            body.rowconfigure(0, minsize=280 if narrow else 0)

        self.root.bind("<Configure>", layout, add="+")
        self.log_box = None

    def log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        if threading.get_ident() != self._ui_thread_id:
            try:
                self.root.after(0, self._append_log, line)
            except Exception:
                pass
            print(line.strip())
            return
        self._append_log(line)

    def _append_log(self, line: str):
        print(line.strip())

    def _set_status(self, text: str, color: str = COLOR_MUTED):
        try:
            if threading.get_ident() == self._ui_thread_id:
                options = {"text": text, "fg": color}
                self.status_label.configure(**options)
            else:
                self.root.after(0, self._set_status, text, color)
        except Exception:
            pass

    @staticmethod
    def _parse_session_start_time(value):
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            start_time = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)
        return start_time.astimezone(timezone.utc)

    def _start_attendance_countdown(self, start_time, late_after_seconds):
        if self.countdown_after_id is not None:
            self.root.after_cancel(self.countdown_after_id)
            self.countdown_after_id = None

        self.session_start_time = self._parse_session_start_time(start_time)
        self.late_after_seconds = int(late_after_seconds or 15 * 60)
        if self.session_start_time is None:
            self.attendance_countdown_label.configure(
                text="Không có thời điểm mở buổi", fg=COLOR_PENDING, font=ui_font(14)
            )
            self.log("Không nhận được thời điểm mở buổi; không thể hiển thị đếm ngược đi trễ.")
            return
        self._update_attendance_countdown()

    def _update_attendance_countdown(self):
        self.countdown_after_id = None
        if self.session_start_time is None:
            return

        elapsed = max(
            0.0, (datetime.now(timezone.utc) - self.session_start_time).total_seconds()
        )
        if elapsed <= self.late_after_seconds:
            remaining = ceil(self.late_after_seconds - elapsed)
            text = f"Còn {remaining // 60:02d}:{remaining % 60:02d}"
            color = COLOR_SUCCESS
        else:
            late = int(elapsed - self.late_after_seconds)
            text = f"ĐÃ TRỄ {late // 60:02d}:{late % 60:02d}"
            color = COLOR_PENDING
        self.attendance_countdown_label.configure(text=text, fg=color, font=ui_font(32, True))
        self.countdown_after_id = self.root.after(1000, self._update_attendance_countdown)

    def _show_student_result(self, result: EdgeResult):
        """Update the student card and keep one attendance row per student."""
        student = self.students_by_id.get(int(result.student_id), {})
        name = result.full_name or student.get("full_name") or "Sinh viên"
        code = student.get("student_id") or str(result.student_id)
        now = datetime.now().astimezone().strftime("%d/%m/%Y %H:%M:%S")
        self.student_name_label.configure(text=name)
        self.student_code_label.configure(text=f"Mã sinh viên: {code}")
        self.student_class_label.configure(text=f"Lớp: {self.class_name or '—'}")
        self.student_status_label.configure(
            text=f"✓  Đã điểm danh  •  Độ khớp {result.confidence:.3f}", fg=COLOR_SUCCESS
        )
        self.student_time_label.configure(text=f"Thời gian: {now}")

        sid = int(result.student_id)
        existing = self.attendance_rows.get(sid)
        values = (len(self.attendance_rows) + (0 if existing else 1), code, name,
                  self.class_name or "—", now, "Có mặt")
        if existing:
            self.attendance_table.item(existing, values=values)
            self.attendance_table.move(existing, "", 0)
        else:
            iid = self.attendance_table.insert("", 0, values=values)
            self.attendance_rows[sid] = iid
        for index, iid in enumerate(self.attendance_table.get_children(), start=1):
            row_values = list(self.attendance_table.item(iid, "values"))
            row_values[0] = index
            self.attendance_table.item(iid, values=row_values)
        self.attendance_count_label.configure(text=str(len(self.attendance_rows)))
        self._unknown_active_iid = None
        self._unknown_candidate = None
        self._candidate_query_embedding = None
        self._unknown_embedding = None
        self._unknown_frame = None
        self._lookup_in_progress = False
        self.lookup_button.pack_forget()
        self.approve_button.pack_forget()
        self.lookup_button.configure(state="disabled")
        self.approve_button.configure(state="disabled")

    def _show_unrecognized(self, result: EdgeResult):
        if self._unknown_embedding is not None and not self._lookup_in_progress:
            self.lookup_button.pack(fill="x", padx=16, pady=(0, 12))
            self.lookup_button.configure(state="normal")
        if self._unknown_candidate and self._candidate_query_embedding is not None:
            current = self._unknown_embedding
            if current is not None:
                similarity = float(np.dot(current, self._candidate_query_embedding) /
                                   ((np.linalg.norm(current) + 1e-8) *
                                    (np.linalg.norm(self._candidate_query_embedding) + 1e-8)))
                if similarity >= 0.55:
                    return
            self._unknown_candidate = None
            self._candidate_query_embedding = None
            self.approve_button.pack_forget()
            self.approve_button.configure(state="disabled")
        now = datetime.now().astimezone().strftime("%d/%m/%Y %H:%M:%S")
        sim_text = f"{result.confidence:.3f}" if result.confidence >= 0 else "—"
        self.student_name_label.configure(text="Sinh viên chưa được nhận diện")
        self.student_code_label.configure(text="Mã sinh viên: Chưa xác định")
        self.student_class_label.configure(text=f"Lớp đang điểm danh: {self.class_name or '—'}")
        self.student_status_label.configure(
            text="Khuôn mặt chưa khớp sinh viên trong lớp", fg=COLOR_PENDING
        )
        self.student_time_label.configure(text=f"Thời gian quét: {now}  •  Độ khớp: {sim_text}")

        values = (self.unknown_rows + (0 if self._unknown_active_iid else 1), now,
                  sim_text, result.message or "Chưa khớp danh sách lớp")
        if self._unknown_active_iid:
            self.unknown_table.item(self._unknown_active_iid, values=values)
            self.unknown_table.move(self._unknown_active_iid, "", 0)
        else:
            self.unknown_rows += 1
            self._unknown_active_iid = self.unknown_table.insert("", 0, values=values)
            while len(self.unknown_table.get_children()) > 50:
                self.unknown_table.delete(self.unknown_table.get_children()[-1])
        for index, iid in enumerate(self.unknown_table.get_children(), start=1):
            row_values = list(self.unknown_table.item(iid, "values"))
            row_values[0] = index
            self.unknown_table.item(iid, values=row_values)
        self.attendance_tabs.tab(self.unknown_tab,
                                 text=f"Chưa khớp ({self.unknown_rows})")

    def _show_no_face(self):
        self._unknown_active_iid = None
        self._unknown_candidate = None
        self._candidate_query_embedding = None
        self._unknown_embedding = None
        self._unknown_frame = None
        self._lookup_in_progress = False
        self.lookup_button.pack_forget()
        self.approve_button.pack_forget()
        self.lookup_button.configure(state="disabled")
        self.approve_button.configure(state="disabled")
        self.student_name_label.configure(text="Đang chờ khuôn mặt")
        self.student_code_label.configure(text="Mã sinh viên: —")
        self.student_class_label.configure(text=f"Lớp đang điểm danh: {self.class_name or '—'}")
        self.student_status_label.configure(text="Đưa khuôn mặt vào khung hình", fg=COLOR_MUTED)
        self.student_time_label.configure(text="Thời gian: —")

    def lookup_unknown_student(self):
        if not self.session_id or self._unknown_embedding is None:
            return
        embedding = self._unknown_embedding.copy()
        self._lookup_in_progress = True
        self.lookup_button.configure(state="disabled", text="Đang tra cứu...")
        threading.Thread(target=self._lookup_student_worker, args=(embedding,), daemon=True).start()

    def _lookup_student_worker(self, embedding):
        try:
            response = requests.post(
                f"{self._api_base()}/api/desktop/face-lookup",
                json={"session_id": self.session_id, "embedding": embedding.tolist()},
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
            self.root.after(0, self._show_lookup_result, data, embedding)
        except Exception as exc:
            self.root.after(0, self._lookup_failed, str(exc))

    def _show_lookup_result(self, data, embedding):
        self._lookup_in_progress = False
        self.lookup_button.configure(text="Tìm sinh viên trong toàn hệ thống", state="normal")
        if self._unknown_embedding is None:
            self._lookup_failed("Không còn khuôn mặt cần tra cứu; hãy quét lại.")
            return
        current_similarity = float(np.dot(self._unknown_embedding, embedding) /
                                   ((np.linalg.norm(self._unknown_embedding) + 1e-8) *
                                    (np.linalg.norm(embedding) + 1e-8)))
        if current_similarity < 0.55:
            self._lookup_failed("Khuôn mặt đã thay đổi; quét lại rồi tra cứu lần nữa.")
            return
        if not data.get("found"):
            self._unknown_candidate = None
            self._candidate_query_embedding = None
            self.approve_button.configure(state="disabled")
            if data.get("reason") == "below_threshold":
                refreshed = int(data.get("embeddings_refreshed", 0))
                refresh_note = f" Đã cập nhật {refreshed} mẫu từ ảnh gốc." if refreshed else ""
                self.student_status_label.configure(
                    text=(f"Có ảnh đã duyệt nhưng độ khớp thấp ({data['confidence']:.3f}; "
                          f"cần ≥ {data['threshold']:.3f}). Hãy nhìn thẳng/gần camera rồi quét lại."
                          f"{refresh_note}"),
                    fg=COLOR_PENDING)
            elif data.get("reason") == "no_approved_templates":
                self.student_status_label.configure(
                    text="Không có embedding ảnh đã duyệt dùng được; cần kiểm tra lại ảnh/embedding trên hệ thống.",
                    fg=COLOR_ERROR)
            elif data.get("reason") == "no_candidates":
                self.student_status_label.configure(
                    text="Các hồ sơ có ảnh đã duyệt có thể đã thuộc lớp này; không có SV ngoài lớp để gửi yêu cầu.",
                    fg=COLOR_MUTED)
            elif data.get("ambiguous"):
                self.student_status_label.configure(
                    text=(f"Có nhiều hồ sơ gần giống (điểm cao nhất {data['confidence']:.3f}); "
                          "không thể tự chọn."), fg=COLOR_PENDING)
            else:
                self.student_status_label.configure(
                    text="Không có hồ sơ phù hợp; bỏ qua, không thêm sinh viên", fg=COLOR_MUTED)
            return

        self._unknown_candidate = data
        self._candidate_query_embedding = embedding.copy()
        student = data["student"]
        self.student_name_label.configure(text=student.get("full_name", "Sinh viên"))
        self.student_code_label.configure(text=f"Mã sinh viên: {student.get('student_id') or '—'}")
        self.student_class_label.configure(text=f"Lớp hiện tại: {self.class_name or '—'}")
        if int(student["id"]) in self._sent_request_student_ids:
            self.student_status_label.configure(
                text="Đã gửi thông báo lên web giảng viên; đang chờ duyệt.", fg=COLOR_SUCCESS)
            self.approve_button.configure(state="disabled")
        else:
            self.student_status_label.configure(
                text=f"Đã tìm thấy hồ sơ • Độ khớp {data['confidence']:.3f}.", fg=COLOR_SUCCESS)
            self.student_time_label.configure(text="Đang tự gửi yêu cầu lên web giảng viên...")
            self.approve_button.configure(state="disabled", text="Đang gửi yêu cầu...")
            self._queue_student_request(data)

    def _lookup_failed(self, message):
        self._lookup_in_progress = False
        state = "normal" if self._unknown_embedding is not None else "disabled"
        self.lookup_button.configure(text="Tìm sinh viên trong toàn hệ thống", state=state)
        self.student_status_label.configure(text=message[:100], fg=COLOR_ERROR)

    def send_student_request(self):
        candidate = self._unknown_candidate
        if not candidate or not self.session_id:
            return
        self._queue_student_request(candidate)

    def _queue_student_request(self, candidate):
        student_id = int(candidate["student"]["id"])
        if student_id in self._sent_request_student_ids or student_id in self._request_in_progress_ids:
            return
        self._request_in_progress_ids.add(student_id)
        self.approve_button.configure(state="disabled", text="Đang gửi yêu cầu...")
        threading.Thread(target=self._send_student_request_worker,
                         args=(candidate,), daemon=True).start()

    def _send_student_request_worker(self, candidate):
        try:
            student = candidate["student"]
            response = requests.post(
                f"{self._api_base()}/api/desktop/session/{self.session_id}/enrollment-requests",
                json={"student_id": student["id"], "confidence": candidate["confidence"]},
                timeout=15,
            )
            response.raise_for_status()
            data = response.json()
            self.root.after(0, self._student_request_sent, data, candidate)
        except Exception as exc:
            self.root.after(0, self._student_request_failed, str(exc))

    def _student_request_sent(self, data, candidate):
        student = candidate["student"]
        student_id = int(student["id"])
        self._request_in_progress_ids.discard(student_id)
        self._sent_request_student_ids.add(student_id)
        self.student_status_label.configure(
            text="Đã gửi thông báo đến giảng viên. Chờ duyệt trên web.", fg=COLOR_SUCCESS)
        self.student_time_label.configure(text=f"Yêu cầu #{data.get('request_id', '—')} • chưa điểm danh")
        self.approve_button.configure(text="Đã gửi yêu cầu", state="disabled")
        self.log(f"Đã gửi yêu cầu thêm {student['full_name']} vào lớp {self.class_name}; chờ duyệt web")

    def _student_request_failed(self, message):
        if self._unknown_candidate:
            self._request_in_progress_ids.discard(int(self._unknown_candidate["student"]["id"]))
        self.approve_button.pack(fill="x", padx=16, pady=(0, 12))
        self.approve_button.configure(text="Gửi lại yêu cầu thêm vào lớp", state="normal")
        self.student_status_label.configure(text=message[:100], fg=COLOR_ERROR)

    def _api_base(self) -> str:
        global API_BASE
        try:
            val = self.api_entry.get().strip().rstrip("/")
            if val:
                API_BASE = val
        except Exception:
            pass
        return API_BASE

    def connect_session(self):
        room = self.room_entry.get().strip()
        if not room:
            self._set_status("Nhập mã phòng trước khi đồng bộ", COLOR_ERROR)
            return
        if self._syncing:
            return
        base = self._api_base()
        self._heartbeat_api_base = base
        self._sync_generation += 1
        generation = self._sync_generation
        self._syncing = True
        self.connect_btn.configure(state="disabled", text="Đang đồng bộ…")
        self._set_status("Đang đồng bộ session...", COLOR_PENDING)
        self.student_status_label.configure(text="Đang đồng bộ session...", fg=COLOR_PENDING)
        threading.Thread(
            target=self._connect_session_worker,
            args=(generation, base, room),
            daemon=True,
        ).start()

    def _queue_sync_status(self, generation: int, message: str):
        try:
            self.root.after(0, self._apply_sync_status, generation, message)
        except Exception:
            pass

    def _apply_sync_status(self, generation: int, message: str):
        if self._closing or generation != self._sync_generation:
            return
        self._set_status(message, COLOR_PENDING)
        self.student_status_label.configure(text=message, fg=COLOR_PENDING)

    def _connect_session_worker(self, generation: int, base: str, room: str):
        url = f"{base}/api/desktop/room/{room}/session"
        try:
            response = requests.get(url, timeout=8)
            body = (response.text or "").strip()
            if not body:
                raise RuntimeError(f"Server trả dữ liệu rỗng (HTTP {response.status_code}).")
            try:
                data = response.json()
            except Exception as exc:
                raise RuntimeError(f"Server trả dữ liệu không hợp lệ (HTTP {response.status_code}).") from exc
            if response.status_code >= 400:
                detail = data.get("detail") if isinstance(data, dict) else None
                raise RuntimeError(f"Server HTTP {response.status_code}: {detail or 'Không đồng bộ được session.'}")
            if not data.get("found"):
                raise RuntimeError(f"Không có session mở cho phòng {room}. Hãy mở buổi điểm danh trên web trước.")

            self._queue_sync_status(generation, "Đang nạp dữ liệu khuôn mặt...")
            students = data.get("students", [])
            students_by_id = {int(student["id"]): student for student in students}
            raw_samples = []
            sample_source_ids = {}
            for student in students:
                embeddings = student.get("embeddings") or []
                face_ids = student.get("embedding_face_ids") or []
                if not embeddings and student.get("embedding") is not None:
                    embeddings = [student["embedding"]]
                sample_source_ids[student["id"]] = []
                for index, embedding in enumerate(embeddings):
                    normalized = np.asarray(embedding, dtype=np.float32).flatten()
                    normalized /= np.linalg.norm(normalized) + 1e-8
                    raw_samples.append((student["id"], student["full_name"], normalized))
                    sample_source_ids[student["id"]].append(
                        face_ids[index] if index < len(face_ids) else index + 1
                    )

            gallery = train_templates(raw_samples)
            gallery_empty_message = ""
            if not gallery:
                enrolled_count = int(data.get("enrolled_count", 0))
                approved_face_count = int(data.get("approved_face_count", 0))
                if enrolled_count == 0:
                    gallery_empty_message = "Lớp chưa có sinh viên — bấm Đồng bộ session sau khi giảng viên thêm"
                elif approved_face_count == 0:
                    gallery_empty_message = f"Có {enrolled_count} SV trong lớp nhưng chưa có ảnh khuôn mặt được admin duyệt"
                else:
                    gallery_empty_message = f"Có {enrolled_count} SV, {approved_face_count} ảnh đã duyệt nhưng không tạo được mẫu SFace"

            diagnostics = [
                f"Đồng bộ OK: {data.get('class_name', '')} | session#{data['session_id']} | "
                f"{len(gallery)} SV | {len(raw_samples)} mẫu (đã train centroid)"
            ]
            if not gallery:
                diagnostics.append(gallery_empty_message)
            for user_id, name, _centroid, samples in gallery:
                diagnostics.append(f"  · {name}: {len(samples)} ảnh")
                if len(samples) > 1:
                    pair_scores = [
                        (i, j, float(np.dot(samples[i], samples[j]) /
                              ((np.linalg.norm(samples[i]) + 1e-8) *
                               (np.linalg.norm(samples[j]) + 1e-8))))
                        for i in range(len(samples))
                        for j in range(i + 1, len(samples))
                    ]
                    source_ids = sample_source_ids.get(user_id, [])
                    sample_means = []
                    for i in range(len(samples)):
                        related = [score for a, b, score in pair_scores if i in (a, b)]
                        face_id = source_ids[i] if i < len(source_ids) else i + 1
                        sample_means.append((sum(related) / len(related), face_id))
                    outlier_mean, outlier_id = min(sample_means)
                    diagnostics.append(
                        f"  Kiểm tra ảnh đăng ký của {name}: "
                        f"sim cặp thấp nhất={min(x[2] for x in pair_scores):.3f}, "
                        f"trung bình={sum(x[2] for x in pair_scores) / len(pair_scores):.3f}; "
                        f"mẫu lệch nhất=#{outlier_id} (sim TB {outlier_mean:.3f})"
                    )
            rebuilt = sum(int(student.get("embeddings_rebuilt", 0)) for student in students)
            cached = sum(int(student.get("embeddings_from_cache", 0)) for student in students)
            diagnostics.append(f"Embedding ảnh đăng ký: tạo lại {rebuilt} | dùng cache {cached}")
            if not gallery:
                diagnostics.append("Cảnh báo: chưa có SV nào có khuôn mặt đã duyệt trong lớp này.")

            result = {
                "data": data,
                "room": room,
                "gallery": gallery,
                "students_by_id": students_by_id,
                "gallery_empty_message": gallery_empty_message,
                "diagnostics": diagnostics,
            }
            self.root.after(0, self._finish_session_sync, generation, result)
        except requests.exceptions.Timeout:
            self._finish_session_sync_error(generation, "Server không phản hồi sau 8 giây. Kiểm tra địa chỉ API và kết nối mạng.")
        except requests.exceptions.ConnectionError:
            self._finish_session_sync_error(generation, f"Không kết nối được server {base}. Kiểm tra API, IP và firewall.")
        except Exception as exc:
            self._finish_session_sync_error(generation, str(exc))

    def _finish_session_sync_error(self, generation: int, message: str):
        try:
            self.root.after(0, self._apply_session_sync_error, generation, message)
        except Exception:
            pass

    def _apply_session_sync_error(self, generation: int, message: str):
        if self._closing or generation != self._sync_generation:
            return
        self._syncing = False
        self.connect_btn.configure(state="normal", text="Đồng bộ buổi học")
        short_message = message[:150]
        self._set_status(f"Lỗi đồng bộ: {short_message}", COLOR_ERROR)
        self.student_status_label.configure(text=f"Lỗi đồng bộ: {short_message}", fg=COLOR_ERROR)
        self.log(f"Lỗi đồng bộ server: {message}")

    def _finish_session_sync(self, generation: int, result: dict):
        if self._closing or generation != self._sync_generation:
            return
        data = result["data"]
        self._syncing = False
        self.connect_btn.configure(state="normal", text="Đồng bộ buổi học")
        self.session_id = data["session_id"]
        self.room = result["room"]
        self.class_name = data.get("class_name", "")
        self.students_by_id = result["students_by_id"]
        self.gallery = result["gallery"]
        self._gallery_empty_message = result["gallery_empty_message"]
        self._start_attendance_countdown(data.get("start_time"), data.get("late_after_seconds"))

        self.attendance_rows.clear()
        for row_id in self.attendance_table.get_children():
            self.attendance_table.delete(row_id)
        self.unknown_rows = 0
        self._unknown_active_iid = None
        self._unknown_candidate = None
        self._candidate_query_embedding = None
        self._unknown_embedding = None
        self._unknown_frame = None
        self._lookup_in_progress = False
        self._sent_request_student_ids.clear()
        self._request_in_progress_ids.clear()
        self.lookup_button.pack_forget()
        self.approve_button.pack_forget()
        self.camera_hint.configure(text="Bật camera để bắt đầu", fg=COLOR_PRIMARY_DARK)
        self.lookup_button.configure(state="disabled", text="Tìm sinh viên trong toàn hệ thống")
        self.approve_button.configure(state="disabled", text="Gửi yêu cầu giảng viên thêm vào lớp")
        for row_id in self.unknown_table.get_children():
            self.unknown_table.delete(row_id)
        self.attendance_tabs.tab(self.unknown_tab, text="Chưa khớp (0)")
        self.attendance_count_label.configure(text="0")
        self.student_name_label.configure(text="Chưa nhận diện")
        self.student_code_label.configure(text="Mã sinh viên: —")
        self.student_class_label.configure(text=f"Lớp: {self.class_name or '—'}")
        self.student_status_label.configure(text="Đưa khuôn mặt vào khung hình", fg=COLOR_MUTED)
        self.student_time_label.configure(text="Thời gian: —")
        for diagnostic in result["diagnostics"]:
            self.log(diagnostic)
        self._set_status(f"Edge | {self.class_name} | {self.room}", COLOR_SUCCESS)
        self.start_btn.configure(state="normal")

    def toggle_camera(self):
        if not HAS_CV2:
            self.log("Cần OpenCV (cv2) để mở camera")
            return
        if self.running:
            self.running = False
            if self.cap:
                self.cap.release()
                self.cap = None
            self.start_btn.configure(text="Bắt đầu camera")
            self.video_label.configure(image="", text="Camera chưa bật")
            self.camera_hint.configure(text="Bật camera để bắt đầu", fg=COLOR_PRIMARY_DARK)
            self.log("Dừng camera")
            return
        # Camera drivers on Windows do not all work with the default backend.
        # Try common backends and device indices, then verify an actual frame
        # can be read before reporting that the camera is ready.
        candidates = []
        if sys.platform == "win32":
            candidates.extend((i, backend) for i in range(3)
                              for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY))
        else:
            candidates.extend((i, cv2.CAP_ANY) for i in range(3))
        self.cap = None
        for index, backend in candidates:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                # Some drivers need a few reads while the stream initializes.
                for _ in range(8):
                    ret, first_frame = cap.read()
                    if ret and first_frame is not None and first_frame.size:
                        self.cap = cap
                        self.log(f"Mở camera {index} (backend {backend})")
                        break
                    time.sleep(0.08)
            if self.cap is not None:
                break
            cap.release()
        if self.cap is None:
            self.log("Không mở được camera. Kiểm tra quyền truy cập, ứng dụng khác đang dùng camera và thiết bị camera.")
            return
        self.running = True
        self.fps_times.clear()
        self._metric_frame_count = 0
        self._metric_latencies_ms.clear()
        self._metric_fps.clear()
        self._metric_ram_peak_mb = ram_mb()
        self._metric_last_log = time.monotonic()
        self.start_btn.configure(text="Dừng camera")
        self.log("Camera ON — AI chạy local (không gửi frame lên server)")
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def _capture_loop(self):
        """Luồng hiển thị ≥25 FPS; AI xử lý subsample frames."""
        from PIL import Image, ImageTk
        cap = self.cap

        while self.running and cap is not None:
            t_frame = time.perf_counter()
            ret, frame = cap.read()
            if not ret or frame is None:
                self.log("Mất tín hiệu camera")
                break
            self.frame_i += 1
            display = frame.copy()
            res = None

            # Có session thì luôn nhận diện (kể cả gallery rỗng để hiện thông báo)
            if self.session_id and (self.frame_i % PROCESS_EVERY_N_FRAMES == 0):
                if not self.gallery:
                    res = EdgeResult(
                        False, False, None, None, 0.0, 0.0,
                        self._gallery_empty_message,
                    )
                else:
                    try:
                        res = process_frame(frame, self.gallery, self._active_liveness)
                    except Exception as e:
                        res = EdgeResult(
                            False, False, None, None, 0.0, 0.0,
                            f"Lỗi AI: {e}",
                        )
                with self._lock:
                    self.last_result = res
                if res:
                    self._handle_result(res, frame)

            with self._lock:
                res = self.last_result

            # Hướng dẫn nằm ngoài video để không che khuôn mặt.
            if res is None:
                status = "Đang quét..."
                tone = COLOR_MUTED
            elif res.is_spoof:
                status = "TỪ CHỐI - Giả mạo"
                tone = COLOR_ERROR
            elif res.ok:
                status = "Đã nhận diện khuôn mặt"
                tone = COLOR_SUCCESS
            else:
                status = res.message[:50] if res.message else "Không khớp"
                tone = COLOR_PENDING

            # Vẽ bbox nếu có
            if res and res.bbox:
                x1, y1, x2, y2 = [int(v) for v in res.bbox]
                bgr = tuple(bytes.fromhex(tone[1:])[::-1])
                cv2.rectangle(display, (x1, y1), (x2, y2), bgr, 2)

            # FPS
            self.fps_times.append(time.perf_counter() - t_frame)
            if len(self.fps_times) >= 5:
                fps = 1.0 / (sum(self.fps_times) / len(self.fps_times) + 1e-9)
                lat = res.latency_ms if res else 0
                label_text = f"FPS: {fps:.1f} | Latency: {lat:.0f}ms"
                try:
                    self.root.after(0, lambda text=label_text: self.fps_label.configure(text=text))
                except Exception:
                    pass

            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            try:
                self.root.after(0, self._show_frame, img, ImageTk, status, tone)
            except Exception:
                pass

            latency_ms = (time.perf_counter() - t_frame) * 1000
            fps = 1000 / latency_ms if latency_ms > 0 else 0
            self._metric_frame_count += 1
            current_ram_mb = ram_mb()
            self._metric_ram_peak_mb = max(self._metric_ram_peak_mb, current_ram_mb)

            if self._metric_frame_count > 10:
                self._metric_latencies_ms.append(latency_ms)
                self._metric_fps.append(fps)
                now = time.monotonic()
                if now - self._metric_last_log >= 1:
                    print(
                        f"Latency: {latency_ms:.1f} ms | FPS: {fps:.1f} | "
                        f"RAM: {current_ram_mb:.1f} MB"
                    )
                    self._metric_last_log = now

            elapsed = time.perf_counter() - t_frame
            time.sleep(max(0.0, 0.033 - elapsed))

        # Leave the UI and capture state consistent if the device is unplugged
        # or its driver stops returning frames.
        self.running = False
        if self._metric_latencies_ms:
            print(
                f"Camera summary (skip first 10 frames, n={len(self._metric_latencies_ms)}): "
                f"Latency mean={np.mean(self._metric_latencies_ms):.1f} ms, "
                f"p95={np.percentile(self._metric_latencies_ms, 95):.1f} ms | "
                f"FPS mean={np.mean(self._metric_fps):.1f}, "
                f"p95={np.percentile(self._metric_fps, 95):.1f} | "
                f"RAM Peak: {self._metric_ram_peak_mb:.1f} MB"
            )
        else:
            print(
                "Camera summary unavailable: fewer than 11 frames were captured. "
                f"RAM Peak: {self._metric_ram_peak_mb:.1f} MB"
            )
        if self.cap is cap:
            self.cap = None
        if cap is not None:
            cap.release()
        try:
            self.root.after(0, lambda: self.start_btn.configure(text="Bắt đầu camera"))
        except Exception:
            pass

    @staticmethod
    def _draw_turn_arrow(img, status):
        """Draw on the RGB preview only, following the current liveness prompt."""
        from PIL import ImageDraw

        if "sang trái" in status:
            direction = 1
        elif "sang phải" in status:
            direction = -1
        else:
            return
        w, h = img.size
        size = min(w // 5, h // 3, 144)
        if size < 24:
            return
        # Slide outward once per second, fading at both ends to hide the reset.
        phase = time.monotonic() % 1.0
        progress = phase * phase * (3 - 2 * phase)
        opacity = min(1.0, phase / .18, (1 - phase) / .28)
        inset = w * .035 + size * .48 * (1 - progress)
        tip = inset if direction == 1 else w - inset
        # Mirror the same curved arrow around the center of the preview.
        points = [(0, 0), (.39, -.34), (.39, -.14), (.62, -.11),
                  (.82, -.04), (.95, .08), (1, .24), (.84, .14),
                  (.64, .09), (.39, .09), (.39, .32)]
        arrow = [(round(tip + direction * x * size), round(h / 2 + y * size))
                 for x, y in points]
        draw = ImageDraw.Draw(img, "RGBA")
        draw.polygon(arrow, fill=(255, 255, 255, round(195 * opacity)),
                     outline=(21, 24, 33, round(115 * opacity)), width=max(1, size // 54))

    def _show_frame(self, img, ImageTk, status, tone):
        if not self.running:
            return
        try:
            self.camera_hint.configure(text=status, fg=COLOR_TEXT if tone == COLOR_MUTED else tone)
            img.thumbnail((max(1, self.video_label.winfo_width()), max(1, self.video_label.winfo_height())))
            self._draw_turn_arrow(img, status)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk, text="")
        except Exception:
            pass

    def _handle_result(self, result: EdgeResult, frame_bgr):
        now = time.time()
        if result.liveness_pending:
            if now - getattr(self, "_last_liveness_log", 0) > 3:
                self._last_liveness_log = now
                self.log(f"Xác thực sống: {result.message}")
            return
        if result.is_spoof:
            # log spoof tối đa mỗi 3s
            if now - getattr(self, "_last_spoof_log", 0) > 3:
                self._last_spoof_log = now
                self.log(f"SPOOF — {result.message}")
                threading.Thread(
                    target=self._upload_spoof, args=(frame_bgr.copy(), result), daemon=True
                ).start()
            return

        if not result.ok or result.student_id is None:
            if result.embedding is not None:
                self._unknown_embedding = result.embedding.copy()
                self._unknown_frame = frame_bgr.copy()
                if self._candidate_query_embedding is not None:
                    sim = float(np.dot(self._unknown_embedding, self._candidate_query_embedding) /
                                ((np.linalg.norm(self._unknown_embedding) + 1e-8) *
                                 (np.linalg.norm(self._candidate_query_embedding) + 1e-8)))
                    if sim < 0.55:
                        self._unknown_candidate = None
                        self._candidate_query_embedding = None
                        self.root.after(0, lambda: self.approve_button.configure(state="disabled"))
            # Log không khớp mỗi 2s để người dùng biết hệ thống đang chạy
            if now - getattr(self, "_last_miss_log", 0) > 2:
                self._last_miss_log = now
                self.log(f"… {result.message}")
                if "không có khuôn mặt" in (result.message or "").lower():
                    self.root.after(0, self._show_no_face)
                else:
                    self.root.after(0, self._show_unrecognized, result)
            return

        # Cooldown cùng một người
        if (
            result.student_id == self.last_match_uid
            and (now - self.last_match_time) < MATCH_COOLDOWN_SEC
        ):
            return
        self.last_match_uid = result.student_id
        self.last_match_time = now

        self.log(f"ĐIỂM DANH: {result.full_name} | sim={result.confidence:.3f} | {result.latency_ms:.0f} ms")
        try:
            self._set_status(f"{result.full_name} — OK | {self.room}")
            self.root.after(0, self._show_student_result, result)
        except Exception:
            pass
        threading.Thread(
            target=self._post_result, args=(result,), daemon=True
        ).start()

    def _post_result(self, result: EdgeResult):
        try:
            r = requests.post(
                f"{self._api_base()}/api/desktop/result",
                json={
                    "session_id": self.session_id,
                    "student_id": result.student_id,
                    "confidence": result.confidence,
                    "room": self.room,
                    "device_info": DEVICE_INFO,
                    "latency_ms": result.latency_ms,
                },
                timeout=3,
            )
            if r.status_code >= 400:
                self.log(f"Ghi kết quả lỗi: {r.text[:120]}")
        except Exception as e:
            self.log(f"Ghi kết quả lỗi: {e}")

    def _upload_spoof(self, frame_bgr, result: EdgeResult):
        try:
            if not HAS_CV2:
                return
            ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return
            files = {"file": ("spoof.jpg", buf.tobytes(), "image/jpeg")}
            data = {
                "session_id": str(self.session_id or ""),
                "room": self.room or "",
                "device_info": DEVICE_INFO,
                "note": result.message,
            }
            requests.post(
                f"{self._api_base()}/api/desktop/spoof",
                data=data,
                files=files,
                timeout=5,
            )
        except Exception as e:
            self.log(f"Upload spoof lỗi: {e}")

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        self._closing = True
        self._heartbeat_stop.set()
        self._sync_generation += 1
        self.running = False
        if self.cap:
            self.cap.release()
        self.root.destroy()


# typing helper
from typing import Optional

if __name__ == "__main__":
    if not HAS_CV2:
        print("Cảnh báo: chưa có opencv — pip install opencv-python")
    app = FaceAttendanceApp()
    app.run()
