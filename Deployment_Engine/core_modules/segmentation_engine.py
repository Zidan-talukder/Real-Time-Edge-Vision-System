import pixellib
from pixellib.instance import instance_segmentation
from pixellib.semantic import semantic_segmentation

class EnvironmentMapper:
    """
    Handles pixel-perfect scene segmentation for autonomous navigation.
    Supports both Instance (Mask R-CNN) and Semantic (DeepLabV3) mapping.
    """
    def __init__(self, mode="instance", model_path="models/mask_rcnn_coco.h5"):
        self.mode = mode.lower()
        print(f"[INFO] Booting Environment Mapper in {self.mode.upper()} mode...")
        
        if self.mode == "instance":
            self.segmenter = instance_segmentation()
            self.segmenter.load_model(model_path)
        elif self.mode == "semantic":
            self.segmenter = semantic_segmentation()
            self.segmenter.load_pascalvoc_model(model_path)
        else:
            raise ValueError("Mode must be 'instance' or 'semantic'")

    def process_image(self, input_path, output_path):
        """Segments a static image."""
        if self.mode == "instance":
            self.segmenter.segmentImage(input_path, output_image_name=output_path, show_bboxes=True)
        elif self.mode == "semantic":
            self.segmenter.segmentAsPascalvoc(input_path, output_image_name=output_path)
        print(f"[SUCCESS] Environmental map saved to {output_path}")

    def process_video(self, input_path, output_path, target_fps=15):
        """Segments a continuous video stream."""
        if self.mode == "instance":
            self.segmenter.process_video(input_path, show_bboxes=True, frames_per_second=target_fps, output_video_name=output_path)
        elif self.mode == "semantic":
            self.segmenter.process_video_pascalvoc(input_path, overlay=True, frames_per_second=target_fps, output_video_name=output_path)
        print(f"[SUCCESS] Video telemetry mapping complete. Saved to {output_path}")