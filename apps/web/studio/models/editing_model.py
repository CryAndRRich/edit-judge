from PIL import Image

from ..catalog import MODELS_BY_ID
from ..request.router import Route

WORK_MAX_SIDE = 1024


class EditingModel:
    backend = "mock"
    max_side = WORK_MAX_SIDE

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.info = MODELS_BY_ID[model_id]

    def edit(self, image: Image.Image, route: Route) -> Image.Image:
        raise NotImplementedError
