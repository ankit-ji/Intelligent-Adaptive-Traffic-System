import argparse
import os
import cv2
import time
from ultralytics import YOLO
import numpy as np
from urllib.request import urlopen

def parse_arguments():
    parser = argparse.ArgumentParser(description='Emergency Vehicle Detection using YOLOv8')
    parser.add_argument('--model', type=str, default='runs/detect/train6/weights/best.pt', 
                        help='Path to the trained YOLOv8 model')
    parser.add_argument('--source', type=str, default=None, 
                        help='Source for detection (image path, video path, or webcam index)')
    parser.add_argument('--conf', type=float, default=0.25, 
                        help='Confidence threshold for detections')
    parser.add_argument('--save', action='store_true', 
                        help='Save detection results')
    parser.add_argument('--output', type=str, default='results', 
                        help='Output directory for saving results')
    parser.add_argument('--view-img', action='store_true', default=True,
                        help='Display detection results')
    return parser.parse_args()

def process_image(model, image_path, conf_threshold, save_results, output_dir, view_img):
    """Process a single image for emergency vehicle detection"""
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return
    
    results = model(img, conf=conf_threshold)
    
    annotated_img = img.copy()
    
    # Initialize detection status
    detection_status = "No vehicle detected"
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = model.names[cls]
            
            if class_name == 'emergency':
                color = (0, 0, 255)  # Red for emergency
                detection_status = "Emergency vehicle detected!"
            elif class_name == 'not_emergency':
                color = (255, 0, 0)  # Blue for not_emergency
                detection_status = "Regular vehicle detected"
            else:
                color = (0, 255, 0)  # Green for other classes
                detection_status = f"{class_name} detected"
            
            # Draw bounding box
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            
            label = f"{class_name} {conf:.2f}"
            t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(annotated_img, (x1, y1 - t_size[1] - 3), (x1 + t_size[0], y1), color, -1)
            cv2.putText(annotated_img, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # Add detection status to top-left corner
    status_bg_color = (0, 0, 0)  # Black background for status text
    status_text_color = (255, 255, 255)  # White text
    
    # Calculate text size and position
    (text_width, text_height), _ = cv2.getTextSize(detection_status, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(annotated_img, (10, 10), (20 + text_width, 40), status_bg_color, -1)
    cv2.putText(annotated_img, detection_status, (15, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_text_color, 2)
    
    if view_img:
        cv2.imshow("Emergency Vehicle Detection", annotated_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    if save_results:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, os.path.basename(image_path))
        cv2.imwrite(output_path, annotated_img)
        print(f"Results saved to {output_path}")
    
    return annotated_img

def process_video(model, video_path, conf_threshold, save_results, output_dir, view_img):
    """Process a video for emergency vehicle detection"""
    if video_path.isdigit():
        cap = cv2.VideoCapture(int(video_path))
        video_name = f"webcam_{video_path}"
    else:
        cap = cv2.VideoCapture(video_path)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {video_path}")
        return
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Initialize video writer if saving results
    if save_results:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{video_name}_detected.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Initialize detection status for each frame
        detection_status = "No vehicle detected"
        
        # Process frame with the model
        results = model(frame, conf=conf_threshold)
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                if class_name == 'emergency':
                    color = (0, 0, 255)  # Red for emergency
                    detection_status = "Emergency vehicle detected!"
                elif class_name == 'not_emergency':
                    color = (255, 0, 0)  # Blue for not_emergency
                    detection_status = "Regular vehicle detected"
                else:
                    color = (0, 255, 0)  # Green for other classes
                    detection_status = f"{class_name} detected"
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                label = f"{class_name} {conf:.2f}"
                t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(frame, (x1, y1 - t_size[1] - 3), (x1 + t_size[0], y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Add detection status to top-left corner
        status_bg_color = (0, 0, 0)  # Black background for status text
        status_text_color = (255, 255, 255)  # White text
        
        # Calculate text size and position
        (text_width, text_height), _ = cv2.getTextSize(detection_status, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (10, 10), (20 + text_width, 40), status_bg_color, -1)
        cv2.putText(frame, detection_status, (15, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_text_color, 2)
        
        if view_img:
            cv2.imshow("Emergency Vehicle Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        if save_results:
            out.write(frame)
    
    # Release resources
    cap.release()
    if save_results:
        out.release()
        print(f"Results saved to {output_path}")
    if view_img:
        cv2.destroyAllWindows()

def process_stream(model, stream_url, conf_threshold=0.25, view_img=True):
    """Process an MJPEG stream for emergency vehicle detection"""
    try:
        stream = urlopen(stream_url)
        bytes = b''
        
        while True:
            bytes += stream.read(1024)
            a = bytes.find(b'\xff\xd8')
            b = bytes.find(b'\xff\xd9')
            
            if a != -1 and b != -1:
                jpg = bytes[a:b+2]
                bytes = bytes[b+2:]
                
                # Convert to numpy array
                img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                
                if img is not None:
                    # Detect objects
                    results = model(img, conf=conf_threshold)
                    
                    # Process detections
                    for result in results:
                        boxes = result.boxes
                        for box in boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])
                            class_name = model.names[cls]
                            
                            # Check for vehicles (car, truck, bus, etc.)
                            if class_name in ['car', 'truck', 'bus', 'motorcycle']:
                                # Get the region of interest
                                roi = img[y1:y2, x1:x2]
                                if roi.size == 0:
                                    continue
                                
                                # Convert to HSV for color detection
                                hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                                
                                # Define red color range (0-10 and 160-180)
                                lower_red1 = np.array([0, 50, 50])
                                upper_red1 = np.array([10, 255, 255])
                                lower_red2 = np.array([160, 50, 50])
                                upper_red2 = np.array([180, 255, 255])
                                
                                # Create masks for red color
                                mask1 = cv2.inRange(hsv_roi, lower_red1, upper_red1)
                                mask2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)
                                red_mask = cv2.bitwise_or(mask1, mask2)
                                
                                # Calculate percentage of red in the ROI
                                red_pixels = np.count_nonzero(red_mask)
                                total_pixels = roi.shape[0] * roi.shape[1]
                                red_ratio = red_pixels / total_pixels if total_pixels > 0 else 0
                                
                                # Draw bounding box with color based on detection
                                if red_ratio > 0.2:  # If significant red is detected
                                    color = (0, 0, 255)  # Red for emergency
                                    label = f"EMERGENCY {conf:.2f}"
                                else:
                                    color = (0, 255, 0)  # Green for normal
                                    label = f"{class_name} {conf:.2f}"
                                
                                # Draw rectangle and label
                                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                                cv2.putText(img, label, (x1, y1 - 10), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Add detection status to top-left corner
                    detection_status = "No vehicle detected"
                    for result in results:
                        boxes = result.boxes
                        for box in boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])
                            class_name = model.names[cls]
                            if class_name in ['car', 'truck', 'bus', 'motorcycle']:
                                detection_status = f"{class_name} detected"
                    
                    status_bg_color = (0, 0, 0)  # Black background for status text
                    status_text_color = (255, 255, 255)  # White text
                    
                    # Calculate text size and position
                    (text_width, text_height), _ = cv2.getTextSize(detection_status, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv2.rectangle(img, (10, 10), (20 + text_width, 40), status_bg_color, -1)
                    cv2.putText(img, detection_status, (15, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_text_color, 2)
                    
                    # Display the resulting frame
                    if view_img:
                        cv2.imshow('Emergency Vehicle Detection', img)
                        
                        # Press 'q' to quit
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
    
    except Exception as e:
        print(f"Error processing stream: {e}")
    finally:
        if 'stream' in locals():
            stream.close()
        cv2.destroyAllWindows()

def main():
    args = parse_arguments()
    
    print(f"Loading model from {args.model}...")
    model = YOLO(args.model)
    print(f"Model loaded successfully. Classes: {model.names}")
    
    if args.source is None:
        test_dir = os.path.join('dataset', 'test', 'images')
        if os.path.exists(test_dir) and os.listdir(test_dir):
            args.source = os.path.join(test_dir, os.listdir(test_dir)[0])
            print(f"No source provided. Using test image: {args.source}")
        else:
            print("No source provided and no test images found. Please provide a source.")
            return
    
    if os.path.isfile(args.source) and args.source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
        print(f"Processing image: {args.source}")
        process_image(model, args.source, args.conf, args.save, args.output, args.view_img)
    elif os.path.isfile(args.source) and args.source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        print(f"Processing video: {args.source}")
        process_video(model, args.source, args.conf, args.save, args.output, args.view_img)
    elif args.source.isdigit():
        print(f"Processing webcam: {args.source}")
        process_video(model, args.source, args.conf, args.save, args.output, args.view_img)
    elif args.source.startswith(('http://', 'https://')):
        print(f"Processing stream from {args.source}")
        process_stream(model, args.source, args.conf, args.view_img)
    else:
        print(f"Unsupported source: {args.source}")

if __name__ == "__main__":
    main()
