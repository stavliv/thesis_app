from functools import lru_cache
import torch
from app.model import CVAE
from app.schemas import CVAEConfig

MODEL_PATH = "weights/cvae_25km_fold4.pth"

@lru_cache()
def get_model():
    model = CVAE(**CVAEConfig().model_dump())
    state_dict = torch.load(MODEL_PATH, map_location="cpu")["cvae_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()
    return model

def predict(input_signal: list[float], model: CVAE):
    with torch.no_grad():
        # convert input_data into tensors matching your model's expected input
        condition = torch.tensor(input_signal)  # example
        output = model.sample(condition, num_samples=1)[0]  # assuming model.sample returns a batch of samples
    return output.tolist()
