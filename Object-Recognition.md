import pyrealsense2 as rs
import numpy as np
import cv2
import time
import os
import threading

# === Helper to check overlap ===
def boxes_overlap(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
    return xA < xB and yA < yB

# === Create save directory ===
save_dir = "bounding_box_outputs"
os.makedirs(save_dir, exist_ok=True)

# === Shared group info ===
group_name = input("Enter initial group name: ").strip()
group_counter = 0
group_lock = threading.Lock()

# === Function to listen for new group names ===
def listen_for_group_name():
    global group_name, group_counter
    while True:
        new_group = input()
        if new_group:
            with group_lock:
                group_name = new_group.strip()
                group_counter = 0
            print(f"[INPUT THREAD] Group changed to: {group_name} | Counter reset to 0")

# === Start input thread ===
input_thread = threading.Thread(target=listen_for_group_name, daemon=True)
input_thread.start()

# === Create pipeline and config ===
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
profile = pipeline.start(config)

# === Setup align object ===
align_to = rs.stream.color
align = rs.align(align_to)

# === Set laser power to max ===
device = profile.get_device()
depth_sensor = device.first_depth_sensor()
if depth_sensor.supports(rs.option.laser_power):
    range = depth_sensor.get_option_range(rs.option.laser_power)
    depth_sensor.set_option(rs.option.laser_power, range.max)
    print(f"Laser power set to maximum: {range.max}")

# === Post-processing filters ===
decimation = rs.decimation_filter()
spatial = rs.spatial_filter()
temporal = rs.temporal_filter()
hole_filling = rs.hole_filling_filter()

spatial.set_option(rs.option.filter_magnitude, 2)
spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
spatial.set_option(rs.option.filter_smooth_delta, 20)

# === ROI settings ===
roi_x = 510   # X position (left)
roi_y = 400   # Y position (top)
roi_w = 1070  # Width
roi_h = 560   # Height

frame_idx = 0
last_save_frame = -20   # to allow immediate first save

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        aligned_depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not aligned_depth_frame or not color_frame:
            continue

        # === Apply filters ===
        filtered_depth = decimation.process(aligned_depth_frame)
        filtered_depth = spatial.process(filtered_depth)
        filtered_depth = temporal.process(filtered_depth)
        filtered_depth = hole_filling.process(filtered_depth)

        color_image = np.asanyarray(color_frame.get_data())
        depth_image_raw = np.asanyarray(filtered_depth.get_data())

        # === Resize depth to match color ===
        depth_image_resized = cv2.resize(depth_image_raw, (color_image.shape[1], color_image.shape[0]))

        # === Extract ROI ===
        color_roi = color_image[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
        depth_roi_raw = depth_image_resized[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]

        # === Normalize depth ROI for display ===
        min_val = np.min(depth_roi_raw)
        max_val = np.max(depth_roi_raw)
        scale = 255.0 / (max_val - min_val) if max_val - min_val != 0 else 1
        depth_roi_normalized = ((depth_roi_raw - min_val) * scale).astype(np.uint8)
        depth_colormap_roi = cv2.applyColorMap(depth_roi_normalized, cv2.COLORMAP_JET)

        # === Prepare overlay ===
        depth_colormap_resized = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image_resized, alpha=0.03),
            cv2.COLORMAP_JET
        )
        overlay = cv2.addWeighted(color_image, 0.7, depth_colormap_resized, 0.3, 0)

        # === ROI: CANNY + MORPH ===
        gray_roi = cv2.cvtColor(color_roi, cv2.COLOR_BGR2GRAY)
        blurred_roi = cv2.GaussianBlur(gray_roi, (5, 5), 1.4)
        edges_roi = cv2.Canny(blurred_roi, 50, 150)
        kernel = np.ones((20, 20), np.uint8)
        closed_edges = cv2.morphologyEx(edges_roi, cv2.MORPH_CLOSE, kernel)

        contours_edge, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours_edge:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 40 or h < 40:
                continue
            if any((point[0][0] <= 0 or point[0][1] <= 0 or point[0][0] >= color_roi.shape[1]-1 or point[0][1] >= color_roi.shape[0]-1) for point in cnt):
                continue
            pad = 25
            x_pad = max(x - pad, 0)
            y_pad = max(y - pad, 0)
            w_pad = min(w + 2*pad, color_roi.shape[1] - x_pad)
            h_pad = min(h + 2*pad, color_roi.shape[0] - y_pad)
            area = w_pad * h_pad
            boxes.append((x_pad, y_pad, w_pad, h_pad, area))

        # === Non-overlapping filter ===
        keep = []
        while boxes:
            boxes.sort(key=lambda b: b[4], reverse=True)
            largest = boxes.pop(0)
            keep.append(largest)
            boxes = [b for b in boxes if not boxes_overlap(largest, b)]

        frame_idx += 1
        if keep and (frame_idx - last_save_frame) >= 20:
            for i, (x_pad, y_pad, w_pad, h_pad, _) in enumerate(keep):
                last_save_frame = frame_idx

                # === Safely get group info ===
                with group_lock:
                    current_group = group_name
                    group_counter += 1
                    counter = group_counter

                base_name = f"{current_group}_{counter:06d}"
                color_save_path = os.path.join(save_dir, base_name + ".png")
                depth_save_path = os.path.join(save_dir, base_name + ".npy")
                txt_save_path = os.path.join(save_dir, base_name + ".txt")

                # === Save color image ===
                cv2.imwrite(color_save_path, color_image)

                # === Save depth ===
                x_global = roi_x + x_pad
                y_global = roi_y + y_pad
                depth_crop = depth_image_resized[y_global:y_global+h_pad, x_global:x_global+w_pad]
                np.save(depth_save_path, depth_crop)

                # === Save YOLO TXT ===
                center_x = (x_global + w_pad/2) / color_image.shape[1]
                center_y = (y_global + h_pad/2) / color_image.shape[0]
                norm_w = w_pad / color_image.shape[1]
                norm_h = h_pad / color_image.shape[0]
                yolo_line = f"0 {center_x:.6f} {center_y:.6f} {norm_w:.6f} {norm_h:.6f}\n"
                with open(txt_save_path, "w") as f:
                    f.write(yolo_line)

                print(f"[Saved] {color_save_path} | {depth_save_path} | {txt_save_path}")

                # Draw for display
                cv2.rectangle(color_roi, (x_pad, y_pad), (x_pad + w_pad, y_pad + h_pad), (0, 165, 255), 2)
                cv2.putText(color_roi, f'Edge#{i+1}', (x_pad, y_pad - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
                cv2.rectangle(overlay,
                              (roi_x + x_pad, roi_y + y_pad),
                              (roi_x + x_pad + w_pad, roi_y + y_pad + h_pad),
                              (0, 165, 255), 2)
                cv2.putText(overlay, f'Edge#{i+1}',
                            (roi_x + x_pad, roi_y + y_pad - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

        # === Draw ROI box ===
        cv2.rectangle(overlay, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 255, 0), 2)

        # === Show feeds ===
        cv2.imshow('Color ROI', color_roi)
        cv2.imshow('canny ROI', edges_roi)
        cv2.imshow('Closed Canny Edges ROI', closed_edges)
        cv2.imshow('Depth ROI', depth_colormap_roi)
        cv2.imshow('Overlay with ROI Box', overlay)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Stopped and closed.")
