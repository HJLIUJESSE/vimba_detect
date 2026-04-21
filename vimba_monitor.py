import sys
import time
import queue
from queue import Queue
import os

import cv2
import numpy as np
import pandas as pd
from vmbpy import (
    VmbSystem, Camera, Stream, Frame, FrameStatus, PixelFormat,
    intersect_pixel_formats, COLOR_PIXEL_FORMATS, MONO_PIXEL_FORMATS,
    VmbCameraError, VmbFeatureError,
)

opencv_display_format = PixelFormat.Bgr8

MY_CONFIG_X = {
    'frame_width': 0.061,   # m
    'frame_total': 1296,     # m
    'distance': 1.8,       # 距離很近 (50mm)，大角度效應明顯
    'cos_angle': 31.7,  # degree
    'use_arctan': True,     # 啟用精確計算
    'output_unit': 'degree' # 輸出角度
}
MY_CONFIG_Y = {
    'frame_width': 0.05,   # m 
    'frame_total': 1032,     # m
    'distance': 1.8,       # 距離很近 (50mm)，大角度效應明顯
    'cos_angle': 0.0,
    'use_arctan': True,     # 啟用精確計算
    'output_unit': 'degree' # 輸出角度
}
def get_camera(camera_id):
    with VmbSystem.get_instance() as vmb:
        if camera_id:
            try:
                return vmb.get_camera_by_id(camera_id)
            except VmbCameraError as exc:
                raise RuntimeError(f"Failed to access camera '{camera_id}'") from exc
        cams = vmb.get_all_cameras()
        if not cams:
            raise RuntimeError("No cameras found")
        return cams[0]


def setup_pixel_format(cam):
    cam_formats = cam.get_pixel_formats()
    cam_color_formats = intersect_pixel_formats(cam_formats, COLOR_PIXEL_FORMATS)
    convertible_color = tuple(
        f for f in cam_color_formats if opencv_display_format in f.get_convertible_formats()
    )
    cam_mono_formats = intersect_pixel_formats(cam_formats, MONO_PIXEL_FORMATS)
    convertible_mono = tuple(
        f for f in cam_mono_formats if opencv_display_format in f.get_convertible_formats()
    )

    if opencv_display_format in cam_formats:
        cam.set_pixel_format(opencv_display_format)
    elif convertible_color:
        cam.set_pixel_format(convertible_color[0])
    elif convertible_mono:
        cam.set_pixel_format(convertible_mono[0])
    else:
        raise RuntimeError("No OpenCV-compatible pixel format")


def get_exposure_feature(cam):
    for name in ("ExposureTime", "ExposureTimeAbs"):
        try:
            return cam.get_feature_by_name(name)
        except VmbFeatureError:
            continue
    raise RuntimeError("ExposureTime feature not available on this camera")


class Handler:
    def __init__(self):
        self.display_queue = Queue(1)

    def get_image(self):
        try:
            return self.display_queue.get(timeout=0.01)
        except queue.Empty:
            return None

    def __call__(self, cam: Camera, stream: Stream, frame: Frame):
        if frame.get_status() == FrameStatus.Complete:
            if frame.get_pixel_format() == opencv_display_format:
                display = frame
            else:
                display = frame.convert_pixel_format(opencv_display_format)
            try:
                self.display_queue.put_nowait(display.as_opencv_image())
            except queue.Full:
                try:
                    self.display_queue.get_nowait()
                except queue.Empty:
                    pass
                self.display_queue.put_nowait(display.as_opencv_image())
        cam.queue_frame(frame)


def compute_widths(profile, config=None):
    """
    同時計算 FWHM 與 1/e^2 寬度，並根據 config 進行物理單位轉換。
    (支援精確的 Arctan 大角度計算)
    
    Args:
        profile: 1D 強度陣列 (像素值)
        config (dict, optional): 物理參數設定，包含:
            - 'frame_width': 影像總像素寬度 (Pixels)
            - 'frame_total': 影像總物理長度 (mm/um)
            - 'cos_angle': 角度修正係數 (cos θ)
            - 'distance': 量測距離 (mm/cm)
            - 'use_arctan': 是否使用 arctan 計算精確角度 (預設 True)
            - 'output_unit': 'radian' 或 'degree' (預設 'radian')
            
    Returns:
        (fwhm, width_1e2) : 轉換後的數值
    """
    arr = np.array(profile, dtype=float)
    if arr.size < 2:
        return 0.0, 0.0

    # --- 1. 基底扣除 (Baseline Subtraction) ---
    n_samples = len(arr)
    margin = max(1, int(n_samples * 0.05))
    baseline = (np.mean(arr[:margin]) + np.mean(arr[-margin:])) / 2.0
    arr_corrected = arr - baseline
    arr_corrected[arr_corrected < 0] = 0

    # --- 2. 歸一化 ---
    max_val = float(np.max(arr_corrected))
    if max_val <= 0:
        return 0.0, 0.0
        
    norm = arr_corrected / max_val
    center_idx = int(np.argmax(norm))

    # --- 3. 插值寬度計算 (亞像素) ---
    def get_width_at_level(level):
        l_idx = center_idx
        while l_idx > 0 and norm[l_idx] > level: l_idx -= 1
        r_idx = center_idx
        while r_idx < len(norm) - 1 and norm[r_idx] > level: r_idx += 1

        if l_idx == center_idx: x_l = float(l_idx)
        else:
            y1, y2 = norm[l_idx], norm[l_idx + 1]
            x1, x2 = float(l_idx), float(l_idx + 1)
            x_l = x1 + (level - y1) * (x2 - x1) / (y2 - y1) if y2 != y1 else x1

        if r_idx == center_idx: x_r = float(r_idx)
        else:
            y1, y2 = norm[r_idx - 1], norm[r_idx]
            x1, x2 = float(r_idx - 1), float(r_idx)
            x_r = x1 + (level - y1) * (x2 - x1) / (y2 - y1) if y2 != y1 else x1

        return x_r - x_l

    # 4. 取得像素寬度
    width_pix_fwhm = get_width_at_level(0.5)
    width_pix_1e2 = get_width_at_level(1.0 / (np.e ** 2))
    
    # --- 5. 物理單位轉換 (Arctan 精確計算) ---
    if config is None:
        return float(width_pix_fwhm), float(width_pix_1e2)
        
    # 讀取參數
    frame_w_pix = float(config.get('frame_width', 1.0))
    frame_total_len = float(config.get('frame_total', 1.0))
    cos_angle = float(config.get('cos_angle', 0.0))
    dist = float(config.get('distance', 1.0))
    use_arctan = config.get('use_arctan', True) # 預設開啟 Arctan
    output_unit = config.get('output_unit', 'radian')

    if frame_w_pix <= 0: frame_w_pix = 1.0
    if dist <= 0: dist = 1.0

    # Step A: 計算像素對應的物理寬度 (Physical Width)
    # width_mm = width_pix * (frame_mm / frame_pix) * cos_theta
    pixel_pitch = frame_w_pix / frame_total_len

    # cos_angle is now treated as degrees; convert to cos value
    cos_theta = float(np.cos(np.deg2rad(cos_angle)))
    w_mm_fwhm = width_pix_fwhm * pixel_pitch * cos_theta
    w_mm_1e2 = width_pix_1e2 * pixel_pitch * cos_theta
    
    # Step B: 轉換為發散角 (Divergence Angle)
    if use_arctan:
        # 精確公式: theta = 2 * atan((W / 2) / D)
        # 這算出來的是全角 (Full Angle)
        angle_rad_fwhm = 2.0 * np.arctan((w_mm_fwhm / 2.0) / dist)
        angle_rad_1e2 = 2.0 * np.arctan((w_mm_1e2 / 2.0) / dist)
    else:
        # 近似公式: theta = W / D
        angle_rad_fwhm = w_mm_fwhm / dist
        angle_rad_1e2 = w_mm_1e2 / dist
        
    # Step C: 單位轉換 (Radian -> Degree)
    scale = 1.0
    if output_unit == 'degree':
        scale = 180.0 / np.pi
        
    return float(angle_rad_fwhm * scale), float(angle_rad_1e2 * scale)


def calc_roi_fwhm(gray, roi):
    x, y, w, h = roi
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(gray.shape[1], x + w)
    y1 = min(gray.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0
    # FWHM uses the same band-averaged profiles shown in the XY window.
    band_x = gray[y0:y1, :]
    band_y = gray[:, x0:x1]
    avg_x = np.mean(band_x, axis=0)
    avg_y = np.mean(band_y, axis=1)
    cfg_x_rad = dict(MY_CONFIG_X)
    cfg_y_rad = dict(MY_CONFIG_Y)
    cfg_x_deg = dict(MY_CONFIG_X)
    cfg_y_deg = dict(MY_CONFIG_Y)
    cfg_x_rad["output_unit"] = "radian"
    cfg_y_rad["output_unit"] = "radian"
    cfg_x_deg["output_unit"] = "degree"
    cfg_y_deg["output_unit"] = "degree"

    # Pixel widths
    fwhm_x_pix, w1e2_x_pix = compute_widths(avg_x, config=None)
    fwhm_y_pix, w1e2_y_pix = compute_widths(avg_y, config=None)

    # Angle widths
    fwhm_x_rad, w1e2_x_rad = compute_widths(avg_x, config=cfg_x_rad)
    fwhm_y_rad, w1e2_y_rad = compute_widths(avg_y, config=cfg_y_rad)
    fwhm_x_deg, w1e2_x_deg = compute_widths(avg_x, config=cfg_x_deg)
    fwhm_y_deg, w1e2_y_deg = compute_widths(avg_y, config=cfg_y_deg)

    # Micron widths from angle: W = 2 * D * tan(theta / 2)
    def angle_to_um(width_rad, cfg):
        dist = float(cfg.get("distance", 1.0))
        if dist <= 0:
            dist = 1.0
        width_m = 2.0 * dist * np.tan(width_rad / 2.0)
        return float(width_m * 1e6)

    fwhm_x_um = angle_to_um(fwhm_x_rad, cfg_x_rad)
    fwhm_y_um = angle_to_um(fwhm_y_rad, cfg_y_rad)
    w1e2_x_um = angle_to_um(w1e2_x_rad, cfg_x_rad)
    w1e2_y_um = angle_to_um(w1e2_y_rad, cfg_y_rad)
    return (
        fwhm_x_rad, fwhm_y_rad, w1e2_x_rad, w1e2_y_rad,
        fwhm_x_deg, fwhm_y_deg, w1e2_x_deg, w1e2_y_deg,
        fwhm_x_um, fwhm_y_um, w1e2_x_um, w1e2_y_um,
    )


def select_roi(img, current_roi):
    disp = img.copy()
    if current_roi is not None:
        x, y, w, h = current_roi
        cv2.rectangle(disp, (x, y), (x + w, y + h), (0, 255, 0), 2)
    win_name = "Select ROI"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 900, 600)
    rect = cv2.selectROI(win_name, disp, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(win_name)
    if rect[2] > 0 and rect[3] > 0:
        return tuple(int(v) for v in rect)
    return current_roi


def draw_profiles(gray, roi, width=640, height=360):
    x, y, w, h = roi
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(gray.shape[1], x + w)
    y1 = min(gray.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    # Profiles use ROI band extended across full width/height.
    band_x = gray[y0:y1, :]
    band_y = gray[:, x0:x1]
    prof_x = np.mean(band_x, axis=0)
    prof_y = np.mean(band_y, axis=1)

    img = np.full((height, width, 3), 255, dtype=np.uint8)
    split = height // 2
    pad_left = 45
    pad_right = 10
    pad_top = 20
    pad_bottom = 20

    def plot_line(values, y_start, y_end, color, title):
        if values.size < 2:
            return
        v_min = 0.0
        v_max = 256.0
        plot_left = pad_left
        plot_right = width - pad_right
        xs = np.linspace(plot_left, plot_right - 1, values.size)
        ys = y_end - (values - v_min) / (v_max - v_min) * (y_end - y_start)
        pts = np.vstack([xs, ys]).T.astype(np.int32)
        cv2.rectangle(img, (plot_left, y_start), (plot_right, y_end), (0, 0, 0), 1)

        grid_v = 4
        grid_h = 3
        for i in range(1, grid_v):
            xg = int(plot_left + i * (plot_right - plot_left) / grid_v)
            cv2.line(img, (xg, y_start), (xg, y_end), (220, 220, 220), 1)
        for i in range(1, grid_h):
            yg = int(y_start + i * (y_end - y_start) / grid_h)
            cv2.line(img, (plot_left, yg), (plot_right, yg), (220, 220, 220), 1)

        cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)

        cv2.putText(img, title, (plot_left, y_start - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.putText(img, f"{int(0)}", (plot_left, y_end + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(img, f"{int(values.size - 1)}", (plot_right - 20, y_end + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(img, f"{v_max:.0f}", (5, y_start + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(img, f"{v_min:.0f}", (5, y_end), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

    plot_line(prof_x, pad_top, split - pad_bottom, (0, 150, 0), "X avg (ROI)")
    plot_line(prof_y, split + pad_top, height - pad_bottom, (0, 140, 200), "Y avg (ROI)")
    return img


def extract_profiles(gray, roi):
    x, y, w, h = roi
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(gray.shape[1], x + w)
    y1 = min(gray.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return None, None
    band_x = gray[y0:y1, :]
    band_y = gray[:, x0:x1]
    prof_x = np.mean(band_x, axis=0)
    prof_y = np.mean(band_y, axis=1)
    return prof_x, prof_y


def save_snapshot(out_dir, raw_frame, profile_img, gray, roi, snapshot_id):
    os.makedirs(out_dir, exist_ok=True)
    prefix = f"snapshot_{snapshot_id:03d}"

    raw_path = os.path.join(out_dir, f"{prefix}_frame_raw.png")
    cv2.imwrite(raw_path, raw_frame)

    if profile_img is not None:
        prof_path = os.path.join(out_dir, f"{prefix}_roi_profiles.png")
        cv2.imwrite(prof_path, profile_img)

    prof_x, prof_y = extract_profiles(gray, roi)
    if prof_x is not None and prof_y is not None:
        max_len = max(prof_x.size, prof_y.size)
        df_profiles = pd.DataFrame({
            "x_index": np.arange(max_len, dtype=int),
            "x_profile": np.full(max_len, np.nan, dtype=float),
            "y_index": np.arange(max_len, dtype=int),
            "y_profile": np.full(max_len, np.nan, dtype=float),
        })
        df_profiles.loc[:prof_x.size - 1, "x_profile"] = prof_x
        df_profiles.loc[:prof_y.size - 1, "y_profile"] = prof_y
        csv_path = os.path.join(out_dir, f"{prefix}_roi_profiles.csv")
        df_profiles.to_csv(csv_path, index=False)

    return out_dir


def main():
    args = sys.argv[1:]
    cam_id = None
    exposure_us = None
    exposure_step = 50

    if len(args) == 1:
        if args[0].isdigit():
            exposure_us = int(args[0])
        else:
            cam_id = args[0]
    elif len(args) >= 2:
        cam_id = args[0]
        exposure_us = int(args[1])
    if len(args) >= 3:
        exposure_step = int(args[2])

    with VmbSystem.get_instance():
        with get_camera(cam_id) as cam:
            try:
                cam.ExposureAuto.set("Off")
            except (AttributeError, VmbFeatureError):
                pass

            setup_pixel_format(cam)
            exposure_feat = get_exposure_feature(cam)
            exp_min, exp_max = exposure_feat.get_range()

            if exposure_us is not None:
                exposure_us = max(int(exp_min), min(int(exp_max), exposure_us))
                try:
                    exposure_feat.set(exposure_us)
                except VmbFeatureError:
                    pass

            handler = Handler()
            cam.start_streaming(handler=handler, buffer_count=10)

            win_name = f"Vimba Monitor ({cam.get_name()})"
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

            last_set_exposure = int(exposure_feat.get())
            frame_count = 0
            fps = 0.0
            fps_time = time.monotonic()
            last_frame = None
            last_raw_frame = None
            last_profile_img = None
            last_roi_mean = None
            last_fwhm = None
            last_fwhm_raw = None
            last_fwhm_disp = None
            last_fwhm_profile = None
            last_center_intensity = None
            session_ts = time.strftime("%Y%m%d_%H%M%S")
            session_out_dir = os.path.join(os.getcwd(), f"vimba_run_{session_ts}")
            snapshot_count = 0

            roi = None

            print("Controls: space=save snapshot, r=select ROI, f=print FWHM, e=set exposure, +/- adjust exposure, q=quit")

            try:
                running = True
                while running:
                    img = handler.get_image()
                    if img is not None:
                        last_frame = img
                        raw_frame = img.copy()
                        last_raw_frame = raw_frame
                        frame_count += 1
                        now = time.monotonic()
                        if now - fps_time >= 1.0:
                            fps = frame_count / (now - fps_time)
                            fps_time = now
                            frame_count = 0

                        h, w = img.shape[:2]
                        cx, cy = w // 2, h // 2
                        cv2.drawMarker(img, (cx, cy), (0, 0, 255),
                                       markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)

                        if roi is None:
                            rw = min(100, w)
                            rh = min(100, h)
                            roi = (w // 2 - rw // 2, h // 2 - rh // 2, rw, rh)

                        x, y, rw, rh = roi
                        cv2.rectangle(img, (x, y), (x + rw, y + rh), (0, 255, 0), 2)

                        gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
                        roi_mean = float(np.mean(gray[y:y + rh, x:x + rw])) if rw > 0 and rh > 0 else 0.0
                        cxi = x + rw // 2
                        cyi = y + rh // 2
                        if 0 <= cxi < gray.shape[1] and 0 <= cyi < gray.shape[0]:
                            last_center_intensity = float(gray[cyi, cxi])

                        cv2.putText(
                            img,
                            f"Exposure: {last_set_exposure} us  FPS: {fps:.1f}  ROI mean: {roi_mean:.2f}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )
                        cv2.putText(
                            img,
                            f"Center: X={cx}  Y={cy}",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )
                        cv2.imshow(win_name, img)

                        profile_img = draw_profiles(gray, roi)
                        if profile_img is not None:
                            cv2.imshow("ROI Profiles", profile_img)
                            last_profile_img = profile_img
                        last_roi_mean = roi_mean

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        running = False
                    elif key == ord(" ") and last_raw_frame is not None and roi is not None:
                        gray = cv2.cvtColor(last_raw_frame, cv2.COLOR_BGR2GRAY)
                        snapshot_count += 1
                        out_dir = save_snapshot(
                            session_out_dir,
                            last_raw_frame,
                            last_profile_img,
                            gray,
                            roi,
                            snapshot_count,
                        )
                        print(f"Saved snapshot {snapshot_count:03d} to: {out_dir}")
                    elif key == ord("r") and last_frame is not None:
                        roi = select_roi(last_raw_frame, roi)
                    elif key == ord("f") and last_raw_frame is not None:
                        gray = cv2.cvtColor(last_raw_frame, cv2.COLOR_BGR2GRAY)
                        (
                            fwhm_x_rad, fwhm_y_rad, w1e2_x_rad, w1e2_y_rad,
                            fwhm_x_deg, fwhm_y_deg, w1e2_x_deg, w1e2_y_deg,
                            fwhm_x_um, fwhm_y_um, w1e2_x_um, w1e2_y_um,
                        ) = calc_roi_fwhm(gray, roi)
                        last_fwhm = (
                            fwhm_x_rad, fwhm_y_rad, w1e2_x_rad, w1e2_y_rad,
                            fwhm_x_deg, fwhm_y_deg, w1e2_x_deg, w1e2_y_deg,
                            fwhm_x_um, fwhm_y_um, w1e2_x_um, w1e2_y_um,
                        )
                        last_fwhm_raw = last_raw_frame.copy()
                        if last_frame is not None:
                            last_fwhm_disp = last_frame.copy()
                        if last_profile_img is not None:
                            last_fwhm_profile = last_profile_img.copy()
                        print(
                            f"ROI FWHM (rad) X: {fwhm_x_rad:.6f}, "
                            f"FWHM (rad) Y: {fwhm_y_rad:.6f}"
                        )
                        print(
                            f"ROI FWHM (deg) X: {fwhm_x_deg:.4f}, "
                            f"FWHM (deg) Y: {fwhm_y_deg:.4f}"
                        )
                        print(
                            f"ROI 1/e^2 Width (rad) X: {w1e2_x_rad:.6f}, "
                            f"1/e^2 Width (rad) Y: {w1e2_y_rad:.6f}"
                        )
                        print(
                            f"ROI 1/e^2 Width (deg) X: {w1e2_x_deg:.4f}, "
                            f"1/e^2 Width (deg) Y: {w1e2_y_deg:.4f}"
                        )
                        print(
                            f"ROI FWHM (um) X: {fwhm_x_um:.3f}, "
                            f"FWHM (um) Y: {fwhm_y_um:.3f}"
                        )
                        print(
                            f"ROI 1/e^2 Width (um) X: {w1e2_x_um:.3f}, "
                            f"1/e^2 Width (um) Y: {w1e2_y_um:.3f}"
                        )
                    elif key == ord("e"):
                        try:
                            val = input("Exposure us: ").strip()
                            if val:
                                new_exp = int(val)
                                new_exp = max(int(exp_min), min(int(exp_max), new_exp))
                                exposure_feat.set(new_exp)
                                last_set_exposure = new_exp
                        except (ValueError, VmbFeatureError):
                            print("Invalid exposure value")
                    elif key in (ord("+"), ord("="), ord("]")):
                        new_exp = min(int(exp_max), last_set_exposure + exposure_step)
                        try:
                            exposure_feat.set(new_exp)
                            last_set_exposure = new_exp
                        except VmbFeatureError:
                            pass
                    elif key in (ord("-"), ord("_"), ord("[")):
                        new_exp = max(int(exp_min), last_set_exposure - exposure_step)
                        try:
                            exposure_feat.set(new_exp)
                            last_set_exposure = new_exp
                        except VmbFeatureError:
                            pass

                    if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        running = False
            finally:
                if last_raw_frame is not None and roi is not None:
                    out_dir = session_out_dir
                    os.makedirs(out_dir, exist_ok=True)

                    raw_src = last_fwhm_raw if last_fwhm_raw is not None else last_raw_frame
                    raw_path = os.path.join(out_dir, "frame_raw.png")
                    cv2.imwrite(raw_path, raw_src)

                    disp_src = last_fwhm_disp if last_fwhm_disp is not None else last_frame
                    if disp_src is not None:
                        disp_path = os.path.join(out_dir, "frame_with_roi.png")
                        cv2.imwrite(disp_path, disp_src)

                    prof_src = last_fwhm_profile if last_fwhm_profile is not None else last_profile_img
                    if prof_src is not None:
                        prof_path = os.path.join(out_dir, "roi_profiles.png")
                        cv2.imwrite(prof_path, prof_src)

                    fwhm_x_rad = last_fwhm[0] if last_fwhm else None
                    fwhm_y_rad = last_fwhm[1] if last_fwhm else None
                    w1e2_x_rad = last_fwhm[2] if last_fwhm else None
                    w1e2_y_rad = last_fwhm[3] if last_fwhm else None
                    fwhm_x_deg = last_fwhm[4] if last_fwhm else None
                    fwhm_y_deg = last_fwhm[5] if last_fwhm else None
                    w1e2_x_deg = last_fwhm[6] if last_fwhm else None
                    w1e2_y_deg = last_fwhm[7] if last_fwhm else None
                    fwhm_x_um = last_fwhm[8] if last_fwhm else None
                    fwhm_y_um = last_fwhm[9] if last_fwhm else None
                    w1e2_x_um = last_fwhm[10] if last_fwhm else None
                    w1e2_y_um = last_fwhm[11] if last_fwhm else None

                    df_info = pd.DataFrame([{
                        "roi": str(roi),
                        "center_intensity": last_center_intensity,
                        "fwhm_x_rad": fwhm_x_rad,
                        "fwhm_y_rad": fwhm_y_rad,
                        "width_1e2_x_rad": w1e2_x_rad,
                        "width_1e2_y_rad": w1e2_y_rad,
                        "fwhm_x_deg": fwhm_x_deg,
                        "fwhm_y_deg": fwhm_y_deg,
                        "width_1e2_x_deg": w1e2_x_deg,
                        "width_1e2_y_deg": w1e2_y_deg,
                        "fwhm_x_um": fwhm_x_um,
                        "fwhm_y_um": fwhm_y_um,
                        "width_1e2_x_um": w1e2_x_um,
                        "width_1e2_y_um": w1e2_y_um,
                        "exposure_us": last_set_exposure,
                    }])
                    excel_path = os.path.join(out_dir, "results.xlsx")
                    with pd.ExcelWriter(excel_path) as writer:
                        df_info.to_excel(writer, sheet_name="info", index=False)

                cam.stop_streaming()
                cv2.destroyWindow(win_name)
                cv2.destroyWindow("ROI Profiles")
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
