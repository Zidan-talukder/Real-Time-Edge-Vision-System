import cv2
import numpy as np
import torch
import mxnet as mx
from collections import namedtuple
from tensorflow.keras.models import load_model

class EdgeVisionFactory:
    """
    A unified inference wrapper supporting multi-framework deployment 
    (Caffe, PyTorch, MxNet, TensorFlow/Keras) for edge hardware.
    """
    def __init__(self, framework, model_path, config_path=None, labels_path=None):
        self.framework = framework.lower()
        self.model = None
        self.labels = self._load_labels(labels_path) if labels_path else None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Initialize the specific backend
        self._initialize_backend(model_path, config_path)

    def _load_labels(self, path):
        with open(path, 'r') as f:
            return [line.strip() for line in f.readlines()]

    def _initialize_backend(self, model_path, config_path):
        print(f"[INFO] Booting {self.framework.upper()} inference engine on {self.device.upper()}...")
        
        if self.framework == 'caffe':
            # OpenCV DNN module optimized for Caffe
            self.model = cv2.dnn.readNetFromCaffe(config_path, model_path)
            # Example to enable CUDA if compiled with it:
            # self.model.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            # self.model.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

        elif self.framework == 'keras' or self.framework == 'tensorflow':
            self.model = load_model(model_path)

        elif self.framework == 'pytorch':
            # Assumes a full model save or standard torchvision architecture
            self.model = torch.load(model_path, map_location=self.device)
            self.model.eval()

        elif self.framework == 'mxnet':
            # MxNet expects a prefix and epoch number (e.g., 'Inception-BN', 0)
            sym, arg_params, aux_params = mx.model.load_checkpoint(model_path, 0)
            self.model = mx.mod.Module(symbol=sym, context=mx.gpu(0) if self.device == 'cuda' else mx.cpu())
            self.model.bind(for_training=False, data_shapes=[('data', (1, 3, 224, 224))])
            self.model.set_params(arg_params, aux_params, allow_missing=True)

    def predict(self, preprocessed_blob):
        """Unified prediction routing."""
        if self.framework == 'caffe':
            self.model.setInput(preprocessed_blob)
            return self.model.forward()

        elif self.framework in ['keras', 'tensorflow']:
            return self.model.predict(preprocessed_blob)

        elif self.framework == 'pytorch':
            tensor_blob = torch.from_numpy(preprocessed_blob).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor_blob)
                return torch.nn.Softmax(dim=-1)(logits).cpu().numpy()

        elif self.framework == 'mxnet':
            Batch = namedtuple('Batch', ['data'])
            self.model.forward(Batch([mx.nd.array(preprocessed_blob)]))
            return np.squeeze(self.model.get_outputs()[0].asnumpy())