from ultralytics.engine.model import Model
from ultralytics.models import yolo
from ultralytics.nn.tasks import DetectionModel, OBBModel


class YOLO(Model):
    """YOLO11 精简版模型入口，仅保留 Detect 与 OBB 任务。"""

    def __init__(self, model="yolo11n.pt", task=None, verbose=False):
        super().__init__(model=model, task=task, verbose=verbose)

    @property
    def task_map(self):
        """映射任务到模型、训练器与预测器类。"""
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": yolo.detect.DetectionTrainer,
                "predictor": yolo.detect.DetectionPredictor,
            },
            "obb": {
                "model": OBBModel,
                "trainer": yolo.obb.OBBTrainer,
                "predictor": yolo.obb.OBBPredictor,
            },
        }
