from pydantic import BaseModel, Field


class CVAEConfig(BaseModel):
# Internal for now
    input_dim: int = 40 # Current signal input and output length
    condition_dim: int = 11 * 40 # Entire input signal length (11 symbols concatenated)
    z_dim: int = 32
    hidden_dims_encode: list[int] = Field(default_factory=lambda: [256, 128, 64])
    hidden_dims_decode: list[int] = Field(default_factory=lambda: [1200, 800, 520, 320, 200])


class PredictRequest(BaseModel):
    input_signal: list[float]

class PredictResponse(BaseModel):
    output: list[float]
    model_version: str = "v1.0"