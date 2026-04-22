#!/usr/bin/env python3
"""
QR Code and DataMatrix Detection
Real-time detection of QR codes and DataMatrix codes from camera feed.
Uses QReader (YOLOv8-based) for QR detection (primary) with OpenCV/pyzbar as fallback.
QReader provides superior accuracy, especially for difficult/tricky QR codes.
"""

import cv2
import numpy as np
import os
import signal
import sys

# Try to import QReader (primary QR detection method - uses YOLOv8 internally)
QREADER_AVAILABLE = False
try:
    from qreader import QReader
    QREADER_AVAILABLE = True
except ImportError as e:
    QREADER_AVAILABLE = False
    # Don't print warning here - will be handled in main() with more context
except Exception as e:
    # Handle other errors (like missing libzbar0 system dependency)
    QREADER_AVAILABLE = False
    # Don't print warning here - will be handled in main() with more context

# Try to import YOLO (for custom models if needed)
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# Try to import pyzbar for DataMatrix detection and fallback
try:
    from pyzbar import pyzbar
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False
    print("Warning: pyzbar not available. DataMatrix detection will be disabled.")
    print("Install with: pip install pyzbar")
    print("System dependency: sudo apt-get install libzbar0 (Linux) or brew install zbar (macOS)")

# Camera index
CAMERA_INDEX = 0

# Debug and statistics tracking
class QRDecodingStats:
    """Track decoding statistics for debugging."""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.total_detections = 0
        self.successful_decodes = 0
        self.failed_decodes = 0
        self.method_success = {}  # method_name -> count
        self.method_failures = {}  # method_name -> count
        self.frame_count = 0
    
    def record_attempt(self, method_name, success):
        """Record a decoding attempt."""
        if success:
            self.successful_decodes += 1
            self.method_success[method_name] = self.method_success.get(method_name, 0) + 1
        else:
            self.failed_decodes += 1
            self.method_failures[method_name] = self.method_failures.get(method_name, 0) + 1
    
    def record_detection(self):
        """Record a detection (even if decoding failed)."""
        self.total_detections += 1
    
    def get_stats(self):
        """Get statistics summary."""
        success_rate = (self.successful_decodes / self.total_detections * 100) if self.total_detections > 0 else 0
        return {
            'total_detections': self.total_detections,
            'successful_decodes': self.successful_decodes,
            'failed_decodes': self.failed_decodes,
            'success_rate': success_rate,
            'method_success': self.method_success,
            'method_failures': self.method_failures
        }
    
    def print_stats(self):
        """Print statistics to console."""
        stats = self.get_stats()
        print(f"\n=== QR Decoding Statistics ===")
        print(f"Total detections: {stats['total_detections']}")
        print(f"Successful decodes: {stats['successful_decodes']}")
        print(f"Failed decodes: {stats['failed_decodes']}")
        print(f"Success rate: {stats['success_rate']:.1f}%")
        if stats['method_success']:
            print(f"\nSuccessful methods:")
            for method, count in sorted(stats['method_success'].items(), key=lambda x: x[1], reverse=True):
                print(f"  {method}: {count}")
        print("==============================\n")

# Global statistics instance
qr_decoding_stats = QRDecodingStats()


def cleanup_resources(cap, video_writer, video_path=None):
    """Clean up camera and video writer resources."""
    if cap is not None:
        cap.release()
    if video_writer is not None:
        video_writer.release()
        if video_path:
            if os.path.exists(video_path):
                file_size = os.path.getsize(video_path)
                if file_size > 0:
                    print(f"\nRecording saved to: {video_path} ({file_size / (1024*1024):.2f} MB)")
                else:
                    print(f"\nWarning: Recording file is empty: {video_path}")
                    try:
                        os.remove(video_path)
                    except:
                        pass
    cv2.destroyAllWindows()


def detect_qr_codes(frame, qr_detector):
    """Detect QR codes using OpenCV QR detector. Shows boxes even if decoding fails."""
    detections = []
    if qr_detector is None:
        return detections
    
    try:
        # First, try to detect QR codes (even if we can't decode them)
        # Use detect() to find QR codes, then try to decode
        if hasattr(qr_detector, 'detect'):
            retval_detect, points = qr_detector.detect(frame)
            if retval_detect and points is not None:
                # points is a numpy array with shape (4, 2) for a single QR code
                if len(points.shape) == 2 and points.shape[0] >= 4:
                    pts_int = points.astype(np.int32)
                    # Try to decode this QR code
                    try:
                        retval_decode, decoded_info = qr_detector.decode(frame, points)
                        if retval_decode and decoded_info and len(str(decoded_info).strip()) > 0:
                            data_str = str(decoded_info)
                        else:
                            data_str = "Unable to decode"
                    except:
                        data_str = "Unable to decode"
                    
                    detections.append({
                        'type': 'QR',
                        'data': data_str,
                        'points': pts_int
                    })
        
        # Also try detectMulti for multiple QR codes (detect without decoding first)
        if hasattr(qr_detector, 'detectMulti'):
            retval_multi_detect, points_multi = qr_detector.detectMulti(frame)
            if retval_multi_detect and points_multi is not None:
                # points_multi can be a list of arrays or a single array
                points_list = []
                if isinstance(points_multi, (list, tuple)):
                    points_list = points_multi
                elif len(points_multi.shape) == 2 and points_multi.shape[0] >= 4:
                    points_list = [points_multi]
                
                for pts in points_list:
                    if pts is not None and len(pts.shape) == 2 and pts.shape[0] >= 4:
                        pts_int = pts.astype(np.int32)
                        # Check if already detected
                        already_detected = False
                        for det in detections:
                            if det['type'] == 'QR':
                                det_pts = det['points']
                                if det_pts.shape == pts_int.shape:
                                    det_center = np.mean(det_pts, axis=0)
                                    pts_center = np.mean(pts_int, axis=0)
                                    if np.linalg.norm(det_center - pts_center) < 50:
                                        already_detected = True
                                        break
                        
                        if not already_detected:
                            # Try to decode
                            try:
                                retval_decode, decoded_info = qr_detector.decode(frame, pts)
                                if retval_decode and decoded_info and len(str(decoded_info).strip()) > 0:
                                    data_str = str(decoded_info)
                                else:
                                    data_str = "Unable to decode"
                            except:
                                data_str = "Unable to decode"
                            
                            detections.append({
                                'type': 'QR',
                                'data': data_str,
                                'points': pts_int
                            })
        
        # Also try detectAndDecode for codes that can be fully decoded
        try:
            result = qr_detector.detectAndDecode(frame)
            if len(result) == 4:
                retval, decoded_info, points, straight_qrcode = result
            elif len(result) == 3:
                retval, decoded_info, points = result
                straight_qrcode = None
            else:
                retval, decoded_info, points = False, "", None
                straight_qrcode = None
        except Exception as e:
            # If detectAndDecode fails, skip this detection method
            retval, decoded_info, points = False, "", None
            straight_qrcode = None
        
        if retval and points is not None and len(points) > 0:
            pts_int = points.astype(np.int32)
            # Check if we already have this detection (avoid duplicates)
            already_detected = False
            for det in detections:
                if det['type'] == 'QR':
                    # Check if points are similar (same QR code)
                    det_pts = det['points']
                    if det_pts.shape == pts_int.shape:
                        # Calculate center points
                        det_center = np.mean(det_pts, axis=0)
                        pts_center = np.mean(pts_int, axis=0)
                        # If centers are close, it's the same code
                        if np.linalg.norm(det_center - pts_center) < 50:
                            # Update with decoded data if we have it
                            if decoded_info and len(str(decoded_info).strip()) > 0:
                                det['data'] = str(decoded_info)
                            already_detected = True
                            break
            
            if not already_detected:
                data_str = str(decoded_info) if decoded_info and len(str(decoded_info).strip()) > 0 else "Unable to decode"
                detections.append({
                    'type': 'QR',
                    'data': data_str,
                    'points': pts_int
                })
        
        # Try multi-detection for multiple QR codes
        if hasattr(qr_detector, 'detectAndDecodeMulti'):
            try:
                result_multi = qr_detector.detectAndDecodeMulti(frame)
                if len(result_multi) == 4:
                    retval_multi, decoded_info_multi, points_multi, straight_qrcode_multi = result_multi
                elif len(result_multi) == 3:
                    retval_multi, decoded_info_multi, points_multi = result_multi
                    straight_qrcode_multi = None
                else:
                    retval_multi, decoded_info_multi, points_multi = False, [], None
                    straight_qrcode_multi = None
            except Exception as e:
                # If detectAndDecodeMulti fails, skip this detection method
                retval_multi, decoded_info_multi, points_multi = False, [], None
                straight_qrcode_multi = None
            
            if retval_multi and points_multi is not None:
                if isinstance(decoded_info_multi, (list, tuple)) and isinstance(points_multi, (list, tuple)):
                    for i, (data, pts) in enumerate(zip(decoded_info_multi, points_multi)):
                        if pts is not None and len(pts) > 0:
                            pts_int = pts.astype(np.int32)
                            # Check if already detected
                            already_detected = False
                            for det in detections:
                                if det['type'] == 'QR':
                                    det_pts = det['points']
                                    if det_pts.shape == pts_int.shape:
                                        det_center = np.mean(det_pts, axis=0)
                                        pts_center = np.mean(pts_int, axis=0)
                                        if np.linalg.norm(det_center - pts_center) < 50:
                                            if data and len(str(data).strip()) > 0:
                                                det['data'] = str(data)
                                            already_detected = True
                                            break
                            
                            if not already_detected:
                                data_str = str(data) if data and len(str(data).strip()) > 0 else "Unable to decode"
                                detections.append({
                                    'type': 'QR',
                                    'data': data_str,
                                    'points': pts_int
                                })
    except Exception as e:
        # Print error for debugging
        print(f"QR detection error: {e}")
        import traceback
        traceback.print_exc()
    
    return detections


def detect_datamatrix(frame):
    """Detect DataMatrix codes using pyzbar. Shows boxes even if decoding fails."""
    detections = []
    
    if not PYZBAR_AVAILABLE:
        return detections
    
    try:
        # Convert to grayscale for pyzbar
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        # Detect barcodes (pyzbar supports both QR and DataMatrix)
        decoded_objects = pyzbar.decode(gray)
        
        for obj in decoded_objects:
            # Process DataMatrix codes
            if obj.type == 'DATAMATRIX':
                # Get bounding box
                rect = obj.rect
                try:
                    data_str = obj.data.decode('utf-8')
                    if not data_str or len(data_str.strip()) == 0:
                        data_str = "Unable to decode"
                except:
                    data_str = "Unable to decode"
                detections.append({
                    'type': 'DataMatrix',
                    'data': data_str,
                    'rect': (rect.left, rect.top, rect.width, rect.height)
                })
    except Exception as e:
        # Silently handle errors
        pass
    
    return detections


def detect_qr_codes_pyzbar(frame):
    """Detect QR codes using pyzbar as fallback if OpenCV fails."""
    detections = []
    
    if not PYZBAR_AVAILABLE:
        return detections
    
    try:
        # Convert to grayscale for pyzbar
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        # Detect barcodes (pyzbar detects QR codes and other barcodes)
        decoded_objects = pyzbar.decode(gray)
        
        for obj in decoded_objects:
            # Process QR codes
            if obj.type == 'QRCODE':
                # Get polygon points
                points = obj.polygon
                if len(points) >= 4:
                    # Convert to numpy array of points
                    pts = np.array([(p.x, p.y) for p in points[:4]], dtype=np.int32)
                    try:
                        data_str = obj.data.decode('utf-8')
                    except:
                        data_str = "Unable to decode"
                    detections.append({
                        'type': 'QR',
                        'data': data_str,
                        'points': pts
                    })
            # Also detect other barcode types (CODE128, EAN13, etc.)
            elif obj.type in ['CODE128', 'EAN13', 'EAN8', 'CODE39', 'ITF', 'UPCA', 'UPCE']:
                # Get bounding box
                rect = obj.rect
                try:
                    data_str = obj.data.decode('utf-8')
                except:
                    data_str = "Unable to decode"
                detections.append({
                    'type': 'Barcode',
                    'data': data_str,
                    'rect': (rect.left, rect.top, rect.width, rect.height)
                })
    except Exception as e:
        # Silently handle errors
        pass
    
    return detections


def preprocess_frame_for_qr(frame, method='default'):
    """
    Preprocess frame to improve QR code decoding.
    
    Args:
        frame: Input frame (BGR format)
        method: Preprocessing method ('default', 'grayscale', 'clahe', 'sharp', 'bright', 
                'combined', 'adaptive_thresh', 'hsv', 'lab')
    
    Returns:
        Preprocessed frame
    """
    if method == 'default':
        return frame
    
    processed = frame.copy()
    
    if method == 'grayscale' or method == 'combined':
        # Convert to grayscale
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
    
    if method == 'clahe' or method == 'combined':
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        if len(processed.shape) == 3:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            processed = cv2.merge([l, a, b])
            processed = cv2.cvtColor(processed, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            processed = clahe.apply(processed)
    
    if method == 'sharp' or method == 'combined':
        # Apply sharpening filter
        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]])
        processed = cv2.filter2D(processed, -1, kernel)
    
    if method == 'bright' or method == 'combined':
        # Normalize brightness
        if len(processed.shape) == 3:
            processed = cv2.convertScaleAbs(processed, alpha=1.2, beta=10)
        else:
            processed = cv2.convertScaleAbs(processed, alpha=1.2, beta=10)
    
    if method == 'adaptive_thresh':
        # Apply adaptive thresholding (good for low contrast)
        if len(processed.shape) == 3:
            gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        else:
            gray = processed
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        processed = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
    
    if method == 'hsv':
        # Convert to HSV and enhance saturation
        hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.multiply(hsv[:, :, 1], 1.5)  # Increase saturation
        hsv[:, :, 2] = cv2.multiply(hsv[:, :, 2], 1.2)  # Increase value
        processed = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    if method == 'lab':
        # Convert to LAB color space and enhance
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.equalizeHist(l)  # Histogram equalization on L channel
        processed = cv2.merge([l, a, b])
        processed = cv2.cvtColor(processed, cv2.COLOR_LAB2BGR)
    
    return processed


def stabilize_frame(frame, previous_frame=None, alpha=0.7):
    """
    Apply temporal frame stabilization to reduce jitter.
    
    Args:
        frame: Current frame
        previous_frame: Previous frame (for temporal smoothing)
        alpha: Smoothing factor (0-1, higher = more smoothing)
    
    Returns:
        Stabilized frame
    """
    if previous_frame is None:
        return frame
    
    # Ensure frames have the same size and number of channels
    if frame.shape != previous_frame.shape:
        # Resize previous_frame to match current frame
        previous_frame = cv2.resize(previous_frame, (frame.shape[1], frame.shape[0]))
    
    # Blend current frame with previous frame
    stabilized = cv2.addWeighted(frame, alpha, previous_frame, 1 - alpha, 0)
    return stabilized


def enhance_frame_quality(frame, upscale_factor=1.5, light_denoising=True, fast_mode=True):
    """
    Enhance frame quality by upscaling (if needed) and applying light denoising.
    
    Args:
        frame: Input frame
        upscale_factor: Factor to upscale frame (1.0 = no upscaling)
        light_denoising: If True, use lighter denoising to preserve QR code details
        fast_mode: If True, skip denoising entirely (much faster, upscaling only)
    
    Returns:
        Enhanced frame
    """
    enhanced = frame.copy()
    
    # Upscale if factor > 1.0
    # Use INTER_LINEAR for faster upscaling (good balance of speed/quality)
    if upscale_factor > 1.0:
        h, w = enhanced.shape[:2]
        new_h, new_w = int(h * upscale_factor), int(w * upscale_factor)
        # Use INTER_LINEAR for speed, or INTER_CUBIC for better quality (slower)
        interpolation = cv2.INTER_LINEAR if fast_mode else cv2.INTER_CUBIC
        enhanced = cv2.resize(enhanced, (new_w, new_h), interpolation=interpolation)
    
    # Skip denoising in fast mode (it's very slow)
    if not fast_mode:
        # Apply light denoising (reduced strength to preserve QR code details)
        # Lower h values = less denoising = better for QR codes
        if light_denoising:
            # Light denoising - preserves more detail
            if len(enhanced.shape) == 3:
                enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)
            else:
                enhanced = cv2.fastNlMeansDenoising(enhanced, None, h=3, templateWindowSize=7, searchWindowSize=21)
        else:
            # Standard denoising (original values)
            if len(enhanced.shape) == 3:
                enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 3, 3, 7, 21)
            else:
                enhanced = cv2.fastNlMeansDenoising(enhanced, None, 3, 7, 21)
    
    return enhanced


def extract_qr_region(frame, points, padding=20, apply_perspective_correction=False):
    """
    Extract QR code region from frame with padding and optional perspective correction.
    
    Args:
        frame: Input frame
        points: QR code corner points (4 points)
        padding: Padding in pixels around the QR code
        apply_perspective_correction: If True, apply perspective correction to make QR code square
    
    Returns:
        Cropped region, adjusted points, offset tuple
    """
    # Get bounding box
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    x_min, x_max = int(np.min(x_coords)), int(np.max(x_coords))
    y_min, y_max = int(np.min(y_coords)), int(np.max(y_coords))
    
    # Add padding
    h, w = frame.shape[:2]
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(w, x_max + padding)
    y_max = min(h, y_max + padding)
    
    # Crop region
    cropped = frame[y_min:y_max, x_min:x_max]
    
    # Adjust points to cropped region coordinates
    adjusted_points = points.copy()
    adjusted_points[:, 0] -= x_min
    adjusted_points[:, 1] -= y_min
    
    # Apply perspective correction if requested
    if apply_perspective_correction and len(adjusted_points) == 4:
        try:
            # Calculate the size of the QR code
            width = int(max(
                np.linalg.norm(adjusted_points[0] - adjusted_points[1]),
                np.linalg.norm(adjusted_points[2] - adjusted_points[3])
            ))
            height = int(max(
                np.linalg.norm(adjusted_points[1] - adjusted_points[2]),
                np.linalg.norm(adjusted_points[3] - adjusted_points[0])
            ))
            
            # Ensure minimum size
            width = max(width, 50)
            height = max(height, 50)
            
            # Define destination points for perspective transform (square)
            dst_points = np.array([
                [0, 0],
                [width, 0],
                [width, height],
                [0, height]
            ], dtype=np.float32)
            
            # Get source points (adjusted points)
            src_points = adjusted_points.astype(np.float32)
            
            # Calculate perspective transform matrix
            M = cv2.getPerspectiveTransform(src_points, dst_points)
            
            # Apply perspective transform
            cropped = cv2.warpPerspective(cropped, M, (width, height))
            
            # Update adjusted points to match the corrected image
            adjusted_points = dst_points.astype(np.int32)
        except:
            # If perspective correction fails, use original cropped region
            pass
    
    return cropped, adjusted_points, (x_min, y_min)


def extract_qr_region_multiple_versions(frame, points, padding=20):
    """
    Extract multiple versions of QR code region for different decoding attempts.
    
    Returns:
        List of (cropped_region, adjusted_points, offset, version_name) tuples
    """
    versions = []
    
    # Version 1: Simple crop with padding
    try:
        cropped, adj_points, offset = extract_qr_region(frame, points, padding=padding, apply_perspective_correction=False)
        if cropped.size > 0:
            versions.append((cropped, adj_points, offset, "original"))
    except:
        pass
    
    # Version 2: With perspective correction
    try:
        cropped, adj_points, offset = extract_qr_region(frame, points, padding=padding, apply_perspective_correction=True)
        if cropped.size > 0:
            versions.append((cropped, adj_points, offset, "perspective_corrected"))
    except:
        pass
    
    # Version 3: Enhanced version (CLAHE + sharpening)
    try:
        cropped, adj_points, offset = extract_qr_region(frame, points, padding=padding, apply_perspective_correction=False)
        if cropped.size > 0:
            enhanced = preprocess_frame_for_qr(cropped, method='combined')
            versions.append((enhanced, adj_points, offset, "enhanced"))
    except:
        pass
    
    # Version 4: Grayscale version
    try:
        cropped, adj_points, offset = extract_qr_region(frame, points, padding=padding, apply_perspective_correction=False)
        if cropped.size > 0:
            if len(cropped.shape) == 3:
                gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
                gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                versions.append((gray_bgr, adj_points, offset, "grayscale"))
    except:
        pass
    
    return versions


def decode_qr_code_multi_method(frame, det_dict, points, qreader=None, qr_detector=None, debug=False):
    """
    Try multiple decoding methods with different preprocessing.
    
    Priority order:
    1. QReader detect_and_decode() (primary)
    2. QReader decode() with detection dict
    3. QReader on cropped region
    4. OpenCV QRCodeDetector on cropped region
    5. pyzbar on cropped region
    
    Each method tries with different preprocessing.
    
    Args:
        frame: Input frame (BGR)
        det_dict: Detection dictionary from QReader
        points: QR code corner points
        qreader: QReader instance
        qr_detector: OpenCV QRCodeDetector instance
        debug: Enable debug logging
    
    Returns:
        Decoded string or None
    """
    global qr_decoding_stats
    decoded_string = None
    methods_tried = []
    successful_method = None
    
    # Method 1: QReader detect_and_decode() on whole frame
    if qreader is not None:
        try:
            decoded_qrs = qreader.detect_and_decode(frame, is_bgr=True, return_detections=True)
            if decoded_qrs:
                det_center = np.mean(points, axis=0)
                for result in decoded_qrs:
                    if isinstance(result, tuple) and len(result) == 2:
                        decoded_str, result_dict = result
                        if 'quad_xy' in result_dict:
                            result_points = result_dict['quad_xy']
                            result_center = np.mean(result_points, axis=0)
                            if np.linalg.norm(det_center - result_center) < 50:
                                if decoded_str and len(str(decoded_str).strip()) > 0:
                                    decoded_string = str(decoded_str)
                                    successful_method = "QReader_detect_and_decode"
                                    methods_tried.append("QReader_detect_and_decode")
                                    if debug:
                                        print(f"  ✓ Decoded via QReader detect_and_decode()")
                                    break
        except Exception as e:
            if debug:
                print(f"  ✗ QReader detect_and_decode() failed: {e}")
            methods_tried.append("QReader_detect_and_decode(failed)")
    
    # Method 2: QReader decode() with detection dict (original frame)
    if decoded_string is None and qreader is not None:
        try:
            decoded_str = qreader.decode(frame, det_dict, is_bgr=True)
            if decoded_str and len(str(decoded_str).strip()) > 0:
                decoded_string = str(decoded_str)
                successful_method = "QReader_decode_original"
                methods_tried.append("QReader_decode_original")
                if debug:
                    print(f"  ✓ Decoded via QReader decode() on original frame")
        except Exception as e:
            if debug:
                print(f"  ✗ QReader decode() on original failed: {e}")
            methods_tried.append("QReader_decode_original(failed)")
    
    # Method 3: QReader decode() on cropped region (try multiple versions)
    if decoded_string is None and qreader is not None:
        try:
            # Try multiple cropped versions
            cropped_versions = extract_qr_region_multiple_versions(frame, points, padding=20)
            for cropped_region, adjusted_points, offset, version_name in cropped_versions:
                try:
                    # Create adjusted detection dict
                    adjusted_det_dict = det_dict.copy()
                    if 'quad_xy' in adjusted_det_dict:
                        adjusted_det_dict['quad_xy'] = adjusted_points.astype(np.float32)
                    elif 'polygon_xy' in adjusted_det_dict:
                        adjusted_det_dict['polygon_xy'] = adjusted_points.astype(np.float32)
                    if 'bbox_xyxy' in adjusted_det_dict:
                        x_coords = adjusted_points[:, 0]
                        y_coords = adjusted_points[:, 1]
                        adjusted_det_dict['bbox_xyxy'] = np.array([
                            np.min(x_coords), np.min(y_coords),
                            np.max(x_coords), np.max(y_coords)
                        ], dtype=np.float32)
                    
                    decoded_str = qreader.decode(cropped_region, adjusted_det_dict, is_bgr=True)
                    if decoded_str and len(str(decoded_str).strip()) > 0:
                        decoded_string = str(decoded_str)
                        successful_method = f"QReader_decode_cropped_{version_name}"
                        methods_tried.append(f"QReader_decode_cropped_{version_name}")
                        if debug:
                            print(f"  ✓ Decoded via QReader decode() on cropped region ({version_name})")
                        break
                except:
                    continue
            if decoded_string is None:
                methods_tried.append("QReader_decode_cropped(failed)")
        except Exception as e:
            if debug:
                print(f"  ✗ QReader decode() on cropped failed: {e}")
            methods_tried.append("QReader_decode_cropped(failed)")
    
    # Method 4: Try with preprocessed frames
    if decoded_string is None and qreader is not None:
        preprocessing_methods = ['combined', 'clahe', 'sharp', 'bright', 'grayscale']
        for prep_method in preprocessing_methods:
            try:
                preprocessed_frame = preprocess_frame_for_qr(frame, method=prep_method)
                decoded_str = qreader.decode(preprocessed_frame, det_dict, is_bgr=True)
                if decoded_str and len(str(decoded_str).strip()) > 0:
                    decoded_string = str(decoded_str)
                    successful_method = f"QReader_decode_{prep_method}"
                    methods_tried.append(f"QReader_decode_{prep_method}")
                    if debug:
                        print(f"  ✓ Decoded via QReader decode() with {prep_method} preprocessing")
                    break
            except:
                continue
    
    # Method 5: OpenCV QRCodeDetector on cropped region
    if decoded_string is None and qr_detector is not None:
        try:
            cropped_region, adjusted_points, offset = extract_qr_region(frame, points, padding=20)
            if cropped_region.size > 0:
                # Convert to grayscale for OpenCV
                if len(cropped_region.shape) == 3:
                    gray_cropped = cv2.cvtColor(cropped_region, cv2.COLOR_BGR2GRAY)
                else:
                    gray_cropped = cropped_region
                
                # Try OpenCV decode
                if hasattr(qr_detector, 'detectAndDecode'):
                    result = qr_detector.detectAndDecode(gray_cropped)
                    if len(result) >= 2:
                        retval, decoded_str = result[0], result[1]
                        if retval and decoded_str and len(str(decoded_str).strip()) > 0:
                            decoded_string = str(decoded_str)
                            successful_method = "OpenCV_cropped"
                            methods_tried.append("OpenCV_cropped")
                            if debug:
                                print(f"  ✓ Decoded via OpenCV on cropped region")
        except Exception as e:
            if debug:
                print(f"  ✗ OpenCV on cropped failed: {e}")
            methods_tried.append("OpenCV_cropped(failed)")
    
    # Method 6: pyzbar on cropped region
    if decoded_string is None and PYZBAR_AVAILABLE:
        try:
            cropped_region, adjusted_points, offset = extract_qr_region(frame, points, padding=20)
            if cropped_region.size > 0:
                # Convert to grayscale for pyzbar
                if len(cropped_region.shape) == 3:
                    gray_cropped = cv2.cvtColor(cropped_region, cv2.COLOR_BGR2GRAY)
                else:
                    gray_cropped = cropped_region
                
                decoded_objects = pyzbar.decode(gray_cropped)
                for obj in decoded_objects:
                    if obj.type == 'QRCODE':
                        try:
                            decoded_str = obj.data.decode('utf-8')
                            if decoded_str and len(decoded_str.strip()) > 0:
                                decoded_string = decoded_str
                                successful_method = "pyzbar_cropped"
                                methods_tried.append("pyzbar_cropped")
                                if debug:
                                    print(f"  ✓ Decoded via pyzbar on cropped region")
                                break
                        except:
                            continue
        except Exception as e:
            if debug:
                print(f"  ✗ pyzbar on cropped failed: {e}")
            methods_tried.append("pyzbar_cropped(failed)")
    
    if debug and decoded_string is None:
        print(f"  ✗ All decoding methods failed. Tried: {', '.join(methods_tried)}")
    
    # Record statistics
    if successful_method:
        qr_decoding_stats.record_attempt(successful_method, True)
    else:
        # Record all failed methods
        for method in methods_tried:
            if "(failed)" not in method:
                qr_decoding_stats.record_attempt(method, False)
    
    return decoded_string


def detect_qr_codes_qreader(frame, qreader, qr_detector=None, debug=False):
    """Detect QR codes using QReader (YOLOv8-based) with enhanced preprocessing and multi-decoder fallback."""
    detections = []
    
    if qreader is None:
        return detections
    
    # Check if debug mode is enabled via environment variable
    if not debug:
        debug = os.environ.get("QR_DEBUG", "0") == "1"
    
    try:
        # First use detect() to find QR codes - this was working before
        detection_results = qreader.detect(frame, is_bgr=True)
        
        if detection_results:
            # We found QR codes, now try to decode them with multiple preprocessing methods
            for det_dict in detection_results:
                # Get polygon/quad points (more accurate than bbox)
                points = None
                if 'quad_xy' in det_dict:
                    points = det_dict['quad_xy'].astype(np.int32)
                elif 'polygon_xy' in det_dict:
                    polygon = det_dict['polygon_xy'].astype(np.int32)
                    if len(polygon) >= 4:
                        points = polygon
                
                # Fallback to bounding box if no polygon/quad available
                if points is None and 'bbox_xyxy' in det_dict:
                    x1, y1, x2, y2 = det_dict['bbox_xyxy']
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    points = np.array([
                        [x1, y1],  # top-left
                        [x2, y1],  # top-right
                        [x2, y2],  # bottom-right
                        [x1, y2]   # bottom-left
                    ], dtype=np.int32)
                
                if points is not None and len(points) >= 4:
                    # Get confidence if available
                    confidence = det_dict.get('confidence', 1.0)
                    
                    # Use multi-decoder fallback chain
                    if debug:
                        print(f"  Attempting to decode QR code at center {np.mean(points, axis=0)}")
                    decoded_string = decode_qr_code_multi_method(
                        frame, det_dict, points, 
                        qreader=qreader, 
                        qr_detector=qr_detector,
                        debug=debug
                    )
                    
                    data_str = decoded_string if decoded_string else "Unable to decode"
                    
                    # Record detection in statistics
                    qr_decoding_stats.record_detection()
                    
                    detections.append({
                        'type': 'QR',
                        'data': data_str,
                        'points': points,
                        'confidence': confidence
                    })
        else:
            # Fallback: If detect() finds nothing, try detect_and_decode()
            try:
                decoded_qrs = qreader.detect_and_decode(frame, is_bgr=True, return_detections=True)
                if decoded_qrs:
                    for result in decoded_qrs:
                        if isinstance(result, tuple) and len(result) == 2:
                            decoded_string, detection_dict = result
                            
                            # Get polygon/quad points
                            points = None
                            if 'quad_xy' in detection_dict:
                                points = detection_dict['quad_xy'].astype(np.int32)
                            elif 'polygon_xy' in detection_dict:
                                polygon = detection_dict['polygon_xy'].astype(np.int32)
                                if len(polygon) >= 4:
                                    points = polygon
                            
                            if points is None and 'bbox_xyxy' in detection_dict:
                                x1, y1, x2, y2 = detection_dict['bbox_xyxy']
                                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                                points = np.array([
                                    [x1, y1], [x2, y1], [x2, y2], [x1, y2]
                                ], dtype=np.int32)
                            
                            if points is not None and len(points) >= 4:
                                confidence = detection_dict.get('confidence', 1.0)
                                if decoded_string and len(str(decoded_string).strip()) > 0:
                                    data_str = str(decoded_string)
                                else:
                                    data_str = "Unable to decode"
                                detections.append({
                                    'type': 'QR',
                                    'data': data_str,
                                    'points': points,
                                    'confidence': confidence
                                })
            except:
                pass
                
    except Exception as e:
        # Silently handle errors (QReader might fail on some frames)
        # Uncomment for debugging: print(f"QReader error: {e}")
        pass
    
    return detections


def detect_codes_yolo(frame, yolo_model):
    """Detect QR codes, barcodes, and DataMatrix using YOLO model."""
    detections = []
    
    if yolo_model is None:
        return detections
    
    try:
        # Run YOLO inference
        results = yolo_model(frame, verbose=False)
        result = results[0]
        
        if result.boxes is not None:
            boxes = result.boxes
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Get class and confidence
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = result.names.get(cls_id, str(cls_id))
                
                # Map class names to code types
                # Common class names: 'qr', 'qrcode', 'barcode', 'datamatrix', 'code128', etc.
                class_lower = class_name.lower()
                
                if 'qr' in class_lower or 'qrcode' in class_lower:
                    code_type = 'QR'
                    # Create polygon points from bounding box (approximate QR code corners)
                    points = np.array([
                        [x1, y1],  # top-left
                        [x2, y1],  # top-right
                        [x2, y2],  # bottom-right
                        [x1, y2]   # bottom-left
                    ], dtype=np.int32)
                    detections.append({
                        'type': code_type,
                        'data': f"QR Code (conf: {conf:.2f})",
                        'points': points,
                        'confidence': conf
                    })
                elif 'datamatrix' in class_lower or 'data-matrix' in class_lower:
                    code_type = 'DataMatrix'
                    detections.append({
                        'type': code_type,
                        'data': f"DataMatrix (conf: {conf:.2f})",
                        'rect': (x1, y1, x2 - x1, y2 - y1),
                        'confidence': conf
                    })
                else:
                    # Assume it's a barcode (CODE128, EAN13, etc.)
                    code_type = 'Barcode'
                    detections.append({
                        'type': code_type,
                        'data': f"{class_name} (conf: {conf:.2f})",
                        'rect': (x1, y1, x2 - x1, y2 - y1),
                        'confidence': conf
                    })
    except Exception as e:
        print(f"YOLO detection error: {e}")
        import traceback
        traceback.print_exc()
    
    return detections


def draw_detection(frame, detection):
    """Draw bounding box and label for a detected code."""
    if detection['type'] == 'QR':
        # Draw polygon for QR code (4 corner points)
        pts = detection['points']
        # Use green for QR codes
        cv2.polylines(frame, [pts], True, (0, 255, 0), 3)
        
        # Get top-left corner for text placement
        top_left = tuple(pts[0])
        data = detection['data']
    elif detection['type'] == 'Barcode':
        # Draw rectangle for barcodes
        x, y, w, h = detection['rect']
        # Use yellow for barcodes
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 3)
        
        top_left = (x, y)
        data = detection['data']
    else:  # DataMatrix
        # Draw rectangle for DataMatrix
        x, y, w, h = detection['rect']
        # Use blue for DataMatrix
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)
        
        top_left = (x, y)
        data = detection['data']
    
    # Prepare label text
    label = f"{detection['type']}: {data[:50]}"  # Limit text length
    if len(data) > 50:
        label += "..."
    
    # Draw text background for readability
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )
    
    # Position text above the code
    text_x = top_left[0]
    text_y = top_left[1] - 10
    
    # Ensure text doesn't go off screen
    if text_y < text_height + 10:
        text_y = top_left[1] + text_height + 20
    
    # Draw background rectangle
    cv2.rectangle(
        frame,
        (text_x - 5, text_y - text_height - 5),
        (text_x + text_width + 5, text_y + 5),
        (0, 0, 0),
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        label,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


def main():
    # Initialize QReader (primary QR detection method - uses YOLOv8 internally)
    qreader = None
    if QREADER_AVAILABLE:
        try:
            print("Initializing QReader (YOLOv8-based QR detection)...")
            qreader = QReader()
            print("✓ QReader initialized successfully")
            print("  QReader uses a pre-trained YOLOv8 model optimized for QR code detection")
            print("  It provides better accuracy than OpenCV, especially for difficult/tricky QR codes")
        except Exception as e:
            print(f"✗ Failed to initialize QReader: {e}")
            qreader = None
            error_msg = str(e).lower()
            if 'zbar' in error_msg or 'libzbar' in error_msg:
                print("  Note: QReader requires libzbar0 system library.")
                print("  Install with: sudo apt-get install libzbar0 (Linux)")
                print("  Or: brew install zbar (macOS)")
            print("  Falling back to OpenCV/pyzbar detection methods")
    else:
        print("⚠ QReader not available. Using OpenCV/pyzbar fallback.")
        print("  To use QReader (recommended):")
        print("    1. Install: pip install qreader")
        print("    2. Install system dependency: sudo apt-get install libzbar0 (Linux)")
        print("  QReader provides better QR detection accuracy using YOLOv8")
    
    # Try to load custom YOLO model if specified (optional, for barcode/DataMatrix detection)
    yolo_model = None
    model_path = os.environ.get("YOLO_MODEL_PATH", None)
    
    if YOLO_AVAILABLE and model_path:
        try:
            print(f"Loading custom YOLO model from: {model_path}")
            yolo_model = YOLO(model_path)
            print(f"✓ Custom YOLO model loaded successfully")
            print(f"Model classes: {yolo_model.names}")
            print("  Note: Custom YOLO model will be used for barcode/DataMatrix detection")
            print("  QReader is still used as primary method for QR codes")
        except Exception as e:
            print(f"✗ Failed to load custom YOLO model from {model_path}: {e}")
            yolo_model = None
    
    # Fallback: Initialize OpenCV QR code detector (always initialize as fallback)
    qr_detector = None
    try:
        try:
            qr_detector = cv2.wechat_qrcode_WeChatQRCode()
            print("✓ Using WeChat QR code detector (opencv-contrib) as fallback")
        except Exception as e:
            qr_detector = cv2.QRCodeDetector()
            print(f"✓ Using standard QR code detector (opencv) as fallback")
    except Exception as e:
        print(f"✗ OpenCV QR detector not available: {e}")
        qr_detector = None
    
    # Check if we have at least one detection method
    if qreader is None and yolo_model is None and qr_detector is None and not PYZBAR_AVAILABLE:
        print("✗ Error: No detection method available!")
        print("Please install qreader (recommended): pip install qreader")
        print("Or install opencv-python/pyzbar as fallback")
        return
    
    # Print detection method summary
    print("\n=== Detection Methods Available ===")
    print(f"QReader (YOLOv8 QR): {'✓ Available' if qreader else '✗ Not available (RECOMMENDED)'}")
    print(f"Custom YOLO Model: {'✓ Available' if yolo_model else '✗ Not available'}")
    print(f"OpenCV QR Detector: {'✓ Available' if qr_detector else '✗ Not available'}")
    print(f"pyzbar: {'✓ Available' if PYZBAR_AVAILABLE else '✗ Not available'}")
    print("===================================\n")
    
    # Get camera index from environment variable or use default
    camera_index = int(os.environ.get("CAMERA_INDEX", str(CAMERA_INDEX)))
    
    # Get video quality settings from environment (with defaults)
    video_width = int(os.environ.get("VIDEO_WIDTH", "1280"))
    video_height = int(os.environ.get("VIDEO_HEIGHT", "720"))
    video_fps = int(os.environ.get("VIDEO_FPS", "30"))
    
    print(f"Video settings: {video_width}x{video_height} @ {video_fps} FPS")
    
    # Open the selected camera
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open camera at index {camera_index}")
        return
    
    # Set video quality settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, video_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, video_height)
    cap.set(cv2.CAP_PROP_FPS, video_fps)
    
    # Get actual camera resolution (may differ from requested)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or video_width
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or video_height
    actual_fps = int(cap.get(cv2.CAP_PROP_FPS)) or video_fps
    
    print(f"Actual camera resolution: {actual_width}x{actual_height} @ {actual_fps} FPS")
    print(f"Using camera index {camera_index}. Press 'q' to quit.")
    
    # Check if recording is enabled
    record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
    video_writer = None
    first_frame = None
    use_first_frame = False
    # Use video quality settings for recording (not camera's actual resolution)
    width, height = video_width, video_height
    fps = video_fps
    if record_video:
        video_path = os.environ.get("RECORD_VIDEO_PATH", "output.mp4")
        # Try different codecs in order of Teams/MP4 compatibility
        codecs = [
            ('H264', cv2.VideoWriter_fourcc(*'H264')),  # Best for Teams (H.264)
            ('avc1', cv2.VideoWriter_fourcc(*'avc1')),  # Alternative H.264
            ('X264', cv2.VideoWriter_fourcc(*'X264')),  # x264 encoder
            ('mp4v', cv2.VideoWriter_fourcc(*'mp4v')),  # MPEG-4 Part 2
            ('MJPG', cv2.VideoWriter_fourcc(*'MJPG')),  # Motion JPEG fallback
        ]
        video_writer = None
        for codec_name, fourcc in codecs:
            video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            if video_writer.isOpened():
                print(f"Recording to: {video_path} (codec: {codec_name}, {width}x{height} @ {fps}fps)")
                break
            else:
                video_writer.release()
                video_writer = None
        if video_writer is None:
            print(f"Error: Could not initialize video writer. Recording disabled.")
            record_video = False
    
    # Frame quality optimization settings
    enable_frame_stabilization = os.environ.get("FRAME_STABILIZATION", "0") == "1"
    enable_frame_enhancement = os.environ.get("FRAME_ENHANCEMENT", "0") == "1"
    frame_upscale_factor = float(os.environ.get("FRAME_UPSCALE", "1.0"))
    
    # Limit upscale factor for real-time performance (max 1.3x for speed)
    if frame_upscale_factor > 1.3:
        print(f"Warning: Upscale factor {frame_upscale_factor} is too high for real-time. Limiting to 1.3x")
        frame_upscale_factor = 1.3
    
    previous_frame = None
    
    # Set up signal handler for graceful shutdown
    def signal_handler(sig, frame):
        print("\n\nShutting down gracefully...")
        
        # Print final decoding statistics
        if qr_decoding_stats.total_detections > 0:
            qr_decoding_stats.print_stats()
        
        cleanup_resources(cap, video_writer, video_path if record_video else None)
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    frame_count = 0
    
    try:
        while True:
            frame_count += 1
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera.")
                break

            # Apply frame quality optimizations
            # Strategy: Use original frame for QReader (sensitive to preprocessing),
            # enhanced frame for OpenCV/pyzbar fallbacks and display
            
            original_frame = frame.copy()
            processed_frame = frame.copy()
            enhanced_frame = None
            
            # Frame enhancement (upscaling only, no denoising for real-time performance)
            # Denoising is very slow, so we skip it in fast mode
            # but keep original for QReader (better for decoding)
            if enable_frame_enhancement and frame_upscale_factor > 1.0:
                # Use fast_mode=True to skip slow denoising, only do upscaling
                enhanced_frame = enhance_frame_quality(processed_frame, upscale_factor=frame_upscale_factor, light_denoising=True, fast_mode=True)
                # Use enhanced frame for processing, but we'll use original for QReader
                processed_frame = enhanced_frame
            
            # Frame stabilization (temporal smoothing)
            if enable_frame_stabilization and previous_frame is not None:
                # Stabilize the processed frame (enhanced if enabled, otherwise original)
                processed_frame = stabilize_frame(processed_frame, previous_frame, alpha=0.7)
            
            # Store for next iteration (after all processing)
            previous_frame = processed_frame.copy()
            
            # For QReader: use original frame (better for decoding)
            # For other methods: use processed_frame (enhanced/stabilized)
            qreader_frame = original_frame
            detection_frame = processed_frame if enhanced_frame is not None else original_frame
            
            # Make a copy for annotation (use processed frame for display)
            annotated_frame = processed_frame.copy()
            
            # Convert to grayscale for fallback detection methods
            if len(detection_frame.shape) == 3:
                gray_frame = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2GRAY)
            else:
                gray_frame = detection_frame
            
            # Primary detection: Use QReader for QR codes (best accuracy)
            qr_detections = []
            barcode_detections = []
            datamatrix_detections = []
            
            # First, detect DataMatrix codes using pyzbar (it can distinguish QR from DataMatrix)
            # This helps filter out false QR detections from QReader
            if PYZBAR_AVAILABLE:
                pyzbar_all = pyzbar.decode(gray_frame)
                for obj in pyzbar_all:
                    if obj.type == 'DATAMATRIX':
                        # This is a DataMatrix, not a QR code
                        rect = obj.rect
                        try:
                            data_str = obj.data.decode('utf-8')
                            if not data_str or len(data_str.strip()) == 0:
                                data_str = "Unable to decode"
                        except:
                            data_str = "Unable to decode"
                        datamatrix_detections.append({
                            'type': 'DataMatrix',
                            'data': data_str,
                            'rect': (rect.left, rect.top, rect.width, rect.height),
                            'pyzbar_detected': True
                        })
            
            # Use QReader as primary QR detection method (YOLOv8-based)
            # Use original frame for QReader (enhancement can degrade QR code quality for decoding)
            if qreader is not None:
                qreader_detections = detect_qr_codes_qreader(qreader_frame, qreader, qr_detector=qr_detector)
                
                # Filter out detections that overlap with known DataMatrix codes
                # QReader might misidentify DataMatrix as QR codes
                for qr_det in qreader_detections:
                    if 'points' in qr_det:
                        # Check if this QR detection overlaps with a DataMatrix
                        qr_pts = qr_det['points']
                        qr_center = np.mean(qr_pts, axis=0)
                        qr_radius = np.max([np.linalg.norm(qr_pts[i] - qr_center) for i in range(len(qr_pts))])
                        
                        is_datamatrix = False
                        for dm_det in datamatrix_detections:
                            if 'rect' in dm_det:
                                x, y, w, h = dm_det['rect']
                                dm_center = np.array([x + w/2, y + h/2])
                                dm_radius = max(w, h) / 2
                                
                                # Check if centers are close (same code)
                                distance = np.linalg.norm(qr_center - dm_center)
                                if distance < (qr_radius + dm_radius) * 0.8:  # 80% overlap threshold
                                    is_datamatrix = True
                                    break
                        
                        # Only add if it's not a DataMatrix
                        if not is_datamatrix:
                            qr_detections.append(qr_det)
                    else:
                        # No points, add it anyway (shouldn't happen for QR)
                        qr_detections.append(qr_det)
            
            # Use custom YOLO model for barcodes/DataMatrix if available
            if yolo_model is not None:
                # Use YOLO for detection (use detection_frame - enhanced if available)
                yolo_detections = detect_codes_yolo(detection_frame, yolo_model)
                
                # Separate by type
                for det in yolo_detections:
                    if det['type'] == 'QR':
                        # Check if already detected by QReader (avoid duplicates)
                        already_exists = False
                        for qr_det in qr_detections:
                            if 'points' in qr_det and 'points' in det:
                                qr_pts = qr_det['points']
                                det_pts = det['points']
                                qr_center = np.mean(qr_pts, axis=0)
                                det_center = np.mean(det_pts, axis=0)
                                if np.linalg.norm(qr_center - det_center) < 50:
                                    already_exists = True
                                    break
                        if not already_exists:
                            qr_detections.append(det)
                    elif det['type'] == 'DataMatrix':
                        datamatrix_detections.append(det)
                    else:
                        barcode_detections.append(det)
            
            # Fallback: Use OpenCV/pyzbar detection if QReader is not available
            # Also use as complementary detection to catch codes QReader might miss
            if qr_detector is not None and qreader is None:
                # Only use OpenCV if QReader is not available (QReader is better)
                # Try with grayscale first (better for QR codes)
                opencv_qr = detect_qr_codes(gray_frame, qr_detector)
                # If no detections, try with detection_frame (enhanced if available)
                if len(opencv_qr) == 0:
                    opencv_qr = detect_qr_codes(detection_frame, qr_detector)
                
                # Add OpenCV detections (merge with existing)
                for det in opencv_qr:
                    # Check if this detection is already in the list (avoid duplicates)
                    already_exists = False
                    for existing_det in qr_detections:
                        if existing_det['type'] == det['type'] == 'QR':
                            if 'points' in existing_det and 'points' in det:
                                # Check if points are similar (same QR code)
                                existing_pts = existing_det['points']
                                new_pts = det['points']
                                if existing_pts.shape == new_pts.shape:
                                    existing_center = np.mean(existing_pts, axis=0)
                                    new_center = np.mean(new_pts, axis=0)
                                    if np.linalg.norm(existing_center - new_center) < 50:
                                        already_exists = True
                                        # Update with better decoded data if available
                                        if det['data'] != "Unable to decode" and existing_det['data'] == "Unable to decode":
                                            existing_det['data'] = det['data']
                                        break
                    if not already_exists:
                        qr_detections.append(det)
            
            # Also use pyzbar for complementary QR detection (if not already detected)
            if PYZBAR_AVAILABLE:
                pyzbar_detections = detect_qr_codes_pyzbar(gray_frame)
                # Separate QR codes from other barcodes
                for det in pyzbar_detections:
                    if det['type'] == 'QR':
                        # Check if already detected by QReader
                        already_detected = False
                        for qr_det in qr_detections:
                            if qr_det['type'] == 'QR':
                                if 'points' in qr_det and 'points' in det:
                                    qr_pts = qr_det['points']
                                    det_pts = det['points']
                                    qr_center = np.mean(qr_pts, axis=0)
                                    det_center = np.mean(det_pts, axis=0)
                                    if np.linalg.norm(qr_center - det_center) < 50:
                                        already_detected = True
                                        # Update with better decoded data if available
                                        if det['data'] != "Unable to decode" and qr_det['data'] == "Unable to decode":
                                            qr_det['data'] = det['data']
                                        break
                        if not already_detected:
                            qr_detections.append(det)
                    elif det['type'] == 'Barcode':
                        # Check if already detected
                        already_detected = False
                        for bc_det in barcode_detections:
                            if 'rect' in bc_det and 'rect' in det:
                                bc_rect = bc_det['rect']
                                det_rect = det['rect']
                                bc_center = np.array([bc_rect[0] + bc_rect[2]/2, bc_rect[1] + bc_rect[3]/2])
                                det_center = np.array([det_rect[0] + det_rect[2]/2, det_rect[1] + det_rect[3]/2])
                                if np.linalg.norm(bc_center - det_center) < 50:
                                    already_detected = True
                                    break
                        if not already_detected:
                            barcode_detections.append(det)
            
            # Additional DataMatrix detection with pyzbar (if not already detected)
            # Note: DataMatrix is detected earlier to filter QReader false positives
            if PYZBAR_AVAILABLE:
                # Run full pyzbar detection to catch any DataMatrix we might have missed
                pyzbar_all = pyzbar.decode(gray_frame)
                for obj in pyzbar_all:
                    if obj.type == 'DATAMATRIX':
                        rect = obj.rect
                        # Check if this DataMatrix is already detected
                        already_detected = False
                        for dm_det in datamatrix_detections:
                            if 'rect' in dm_det:
                                x, y, w, h = dm_det['rect']
                                dm_center = np.array([x + w/2, y + h/2])
                                new_center = np.array([rect.left + rect.width/2, rect.top + rect.height/2])
                                if np.linalg.norm(dm_center - new_center) < 50:
                                    already_detected = True
                                    # Update with better decoded data if available
                                    try:
                                        data_str = obj.data.decode('utf-8')
                                        if data_str and len(data_str.strip()) > 0:
                                            if dm_det['data'] == "Unable to decode":
                                                dm_det['data'] = data_str
                                    except:
                                        pass
                                    break
                        
                        if not already_detected:
                            try:
                                data_str = obj.data.decode('utf-8')
                                if not data_str or len(data_str.strip()) == 0:
                                    data_str = "Unable to decode"
                            except:
                                data_str = "Unable to decode"
                            datamatrix_detections.append({
                                'type': 'DataMatrix',
                                'data': data_str,
                                'rect': (rect.left, rect.top, rect.width, rect.height),
                                'pyzbar_detected': True
                            })
            
            # Draw all detections
            all_detections = qr_detections + barcode_detections + datamatrix_detections
            for detection in all_detections:
                draw_detection(annotated_frame, detection)
            
            # Display status information (always visible)
            status_y = 30
            
            # Show frame counter
            frame_text = f"Frame: {frame_count}"
            cv2.putText(
                annotated_frame,
                frame_text,
                (10, status_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            
            status_text = f"Status: {'Codes Detected!' if len(all_detections) > 0 else 'Scanning...'}"
            status_color = (0, 255, 0) if len(all_detections) > 0 else (100, 100, 255)
            cv2.putText(
                annotated_frame,
                status_text,
                (10, status_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                status_color,
                2,
                cv2.LINE_AA
            )
            
            # Display detection count
            if len(all_detections) > 0:
                count_text = f"Detected: {len(qr_detections)} QR, {len(barcode_detections)} Barcodes, {len(datamatrix_detections)} DataMatrix"
                cv2.putText(
                    annotated_frame,
                    count_text,
                    (10, status_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
            
            # Print debug info and statistics every 30 frames
            if frame_count % 30 == 0:
                detector_status = f"QReader: {'OK' if qreader else 'N/A'}, YOLO: {'OK' if yolo_model else 'N/A'}, OpenCV: {'OK' if qr_detector else 'N/A'}, pyzbar: {'OK' if PYZBAR_AVAILABLE else 'N/A'}"
                print(f"Frame {frame_count}: {detector_status} | Detections: {len(qr_detections)} QR, {len(barcode_detections)} Barcodes, {len(datamatrix_detections)} DataMatrix")
                
                # Print decoding statistics every 150 frames (every 5 seconds at 30fps)
                if frame_count % 150 == 0 and qr_decoding_stats.total_detections > 0:
                    stats = qr_decoding_stats.get_stats()
                    print(f"  Decoding stats: {stats['successful_decodes']}/{stats['total_detections']} decoded ({stats['success_rate']:.1f}% success rate)")
                    if stats['method_success']:
                        top_method = max(stats['method_success'].items(), key=lambda x: x[1])
                        print(f"  Best method: {top_method[0]} ({top_method[1]} successes)")
                
                # Additional debug: check if detection methods are being called
                if frame_count == 30:
                    print(f"Debug: qreader={qreader is not None}, yolo_model={yolo_model is not None}, qr_detector={qr_detector is not None}, PYZBAR_AVAILABLE={PYZBAR_AVAILABLE}")
                    print(f"Debug: Frame stabilization: {enable_frame_stabilization}, Enhancement: {enable_frame_enhancement}, Upscale: {frame_upscale_factor}")
                    if qreader:
                        print(f"Debug: Testing QReader on frame...")
                        test_result = detect_qr_codes_qreader(qreader_frame, qreader, qr_detector=qr_detector)
                        print(f"Debug: QReader detection test result: {len(test_result)} detections")
            
            # Display detection count
            if len(all_detections) > 0:
                count_text = f"Detected: {len(qr_detections)} QR, {len(barcode_detections)} Barcodes, {len(datamatrix_detections)} DataMatrix"
                cv2.putText(
                    annotated_frame,
                    count_text,
                    (10, status_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )
            
            # Display decoding statistics on frame (if available)
            if qr_decoding_stats.total_detections > 0:
                stats = qr_decoding_stats.get_stats()
                stats_text = f"Decode: {stats['successful_decodes']}/{stats['total_detections']} ({stats['success_rate']:.0f}%)"
                cv2.putText(
                    annotated_frame,
                    stats_text,
                    (10, status_y + 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA
                )
            
            # Display detector status (small text at bottom)
            detector_status = f"YOLO: {'OK' if yolo_model else 'N/A'} | OpenCV: {'OK' if qr_detector else 'N/A'} | pyzbar: {'OK' if PYZBAR_AVAILABLE else 'N/A'}"
            cv2.putText(
                annotated_frame,
                detector_status,
                (10, annotated_frame.shape[0] - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (150, 150, 150),
                1,
                cv2.LINE_AA
            )
            
            # Write frame to video if recording
            if video_writer is not None and video_writer.isOpened():
                # Ensure frame matches video dimensions
                if annotated_frame.shape[:2] != (height, width):
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                video_writer.write(annotated_frame)

            # Show the annotated frame
            window_title = f"QR & DataMatrix Detection - Camera {camera_index}"
            if record_video:
                window_title += " [RECORDING]"
            
            # Add quit instruction on frame
            cv2.putText(
                annotated_frame,
                "Press 'q' to quit",
                (10, annotated_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            
            cv2.imshow(window_title, annotated_frame)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        print("\n\nInterrupted by user...")
    except Exception as e:
        print(f"\n\nError occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Print final decoding statistics
        if qr_decoding_stats.total_detections > 0:
            qr_decoding_stats.print_stats()
        
        cleanup_resources(cap, video_writer, video_path if record_video else None)


if __name__ == "__main__":
    main()

