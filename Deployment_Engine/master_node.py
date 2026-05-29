import cv2
from core_modules.vision_factory import EdgeVisionFactory
from core_modules.spatial_analyzer import SpatialAnalyzer
from core_modules.segmentation_engine import EnvironmentMapper

def main():
    print("==================================================")
    print(" REAL-TIME EDGE VISION SYSTEM INITIATED")
    print("==================================================\n")

    # --- CONFIGURATION ---
    # Toggle these depending on what you want to run
    RUN_CLASSIFIER = False
    RUN_SPATIAL_TRACKING = True
    RUN_SEGMENTATION = False
    
    # Input source: can be an image path, video path, or 0 for webcam
    INPUT_SOURCE = "video.mp4" 
    IS_VIDEO = True # Set to False if INPUT_SOURCE is a static image

    # --- INITIALIZATION ---
    if RUN_CLASSIFIER:
        # Example: Loading the Caffe MobileNet model via our unified factory
        classifier = EdgeVisionFactory(
            framework='caffe',
            model_path='models/MobileNetSSD_deploy.caffemodel',
            config_path='models/MobileNetSSD_deploy.prototxt.txt'
        )

    if RUN_SPATIAL_TRACKING:
        # Loading YOLO for bounding boxes and distance tracking
        tracker = SpatialAnalyzer(
            config_path='models/yolov3.cfg',
            weights_path='models/yolov3.weights',
            labels_path='models/coco.names'
        )

    if RUN_SEGMENTATION:
        # Loading PixelLib for environment mapping
        mapper = EnvironmentMapper(mode="instance", model_path="models/mask_rcnn_coco.h5")
        
        # Segmentation handles its own file I/O, so we run it and exit
        if IS_VIDEO:
            mapper.process_video(INPUT_SOURCE, "output/segmented_video.mp4")
        else:
            mapper.process_image(INPUT_SOURCE, "output/segmented_image.jpg")
        return

    # --- EXECUTION LOOP (For Tracking and Classification) ---
    print(f"[*] Accessing input source: {INPUT_SOURCE}...")
    cap = cv2.VideoCapture(INPUT_SOURCE) if IS_VIDEO else cv2.VideoCapture(INPUT_SOURCE)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of input stream reached.")
            break

        # Resize for display purposes
        frame = cv2.resize(frame, (800, int(800 * frame.shape[0] / frame.shape[1])))

        # Run Spatial Tracking & Social Distancing
        if RUN_SPATIAL_TRACKING:
            idxs, boxes, centroids, confidences, class_ids, violations = tracker.analyze_frame(frame)
            frame = tracker.draw_annotations(frame, idxs, boxes, centroids, class_ids, violations)

        # Show the live feed
        cv2.imshow("Edge Vision System Feed", frame)

        # Press 'q' to quit, wait continuously if it's a static image
        delay = 1 if IS_VIDEO else 0
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[*] System safely shut down.")

if __name__ == "__main__":
    main()