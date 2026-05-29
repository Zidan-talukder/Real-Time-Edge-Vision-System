import cv2
import numpy as np
from scipy.spatial import distance as dist

class SpatialAnalyzer:
    """
    Handles YOLO-based object detection, spatial bounding boxes, 
    and Euclidean distance tracking for proximity/social distancing.
    """
    def __init__(self, config_path, weights_path, labels_path, min_conf=0.3, nms_thresh=0.3, safe_distance=50):
        self.min_conf = min_conf
        self.nms_thresh = nms_thresh
        self.safe_distance = safe_distance
        
        # Load labels and assign random colors for bounding boxes
        self.labels = open(labels_path).read().strip().split("\n")
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(len(self.labels), 3), dtype="uint8")
        
        # Initialize YOLO Network
        print("[INFO] Booting Spatial Analyzer (YOLO)...")
        self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
        self.layer_names = [self.net.getLayerNames()[i - 1] for i in self.net.getUnconnectedOutLayers()]

    def analyze_frame(self, frame):
        """Processes a frame, returns bounding boxes and proximity violations."""
        (H, W) = frame.shape[:2]
        
        # Create a blob and pass it through the network
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        layer_outputs = self.net.forward(self.layer_names)

        boxes, centroids, confidences, class_ids = [], [], [], []

        # Extract detections
        for output in layer_outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > self.min_conf:
                    box = detection[0:4] * np.array([W, H, W, H])
                    (centerX, centerY, width, height) = box.astype("int")
                    
                    x = int(centerX - (width / 2))
                    y = int(centerY - (height / 2))

                    boxes.append([x, y, int(width), int(height)])
                    centroids.append((centerX, centerY))
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Apply Non-Maxima Suppression to remove overlapping boxes
        idxs = cv2.dnn.NMSBoxes(boxes, confidences, self.min_conf, self.nms_thresh)
        violations = set()

        # Calculate Euclidean distance between 'person' centroids (Class ID 0 in COCO)
        if len(idxs) > 0:
            person_indices = [i[0] if isinstance(i, (list, np.ndarray)) else i for i in idxs if class_ids[i] == 0]
            person_centroids = [centroids[i] for i in person_indices]

            if len(person_centroids) >= 2:
                D = dist.cdist(person_centroids, person_centroids, metric="euclidean")
                for i in range(0, D.shape[0]):
                    for j in range(i + 1, D.shape[1]):
                        if D[i, j] < self.safe_distance:
                            violations.add(person_indices[i])
                            violations.add(person_indices[j])

        return idxs, boxes, centroids, confidences, class_ids, violations

    def draw_annotations(self, frame, idxs, boxes, centroids, class_ids, violations):
        """Overlays bounding boxes and violation warnings onto the frame."""
        if len(idxs) > 0:
            for i in idxs.flatten():
                (x, y) = (boxes[i][0], boxes[i][1])
                (w, h) = (boxes[i][2], boxes[i][3])
                (cX, cY) = centroids[i]

                # Default color, turns Red if a proximity violation is detected
                color = [int(c) for c in self.colors[class_ids[i]]]
                if i in violations:
                    color = (0, 0, 255) 

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.circle(frame, (cX, cY), 5, color, -1)
                
                text = self.labels[class_ids[i]]
                cv2.putText(frame, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame