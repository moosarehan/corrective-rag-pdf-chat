from pathlib import Path
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    data_dir: Path = Path("data")
    nvidia_api_key: SecretStr = SecretStr("")
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1/"
    tavily_api_key: str = ""
    # Strongest NVIDIA embedder that is fast enough for per-query use on the hosted
    # API. nemotron-3.5-embed-8b is stronger but takes 30-40 s per request there.
    embedding_model: str = "nvidia/nemotron-3.5-embed-1b"
    dimensions: int = Field(2048, gt=0)
    # Strongest NVIDIA text model: writes the final answer.
    chat_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    # Fast NVIDIA model for the many small CRAG calls (grading, strip filtering,
    # query rewriting). Set equal to chat_model to use Ultra everywhere.
    grader_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    # Nemotron models think before answering by default. For short structured
    # calls this mostly adds latency.
    enable_thinking: bool = False
    request_timeout: float = Field(90, gt=0)
    tokenizer: str = "sentence-transformers/all-MiniLM-L6-v2"
    token_budget: int = Field(256, gt=0)
    bm25_k1: float = Field(1.2, gt=0)
    bm25_b: float = Field(0.75, ge=0, le=1)
    bm25_avg_length: int = Field(128, gt=0)
    retrieval_k: int = Field(4, ge=1, le=32)
    web_limit: int = Field(5, ge=1, le=20)
    lower_threshold: float = Field(0.30, ge=0)
    upper_threshold: float = Field(0.70, le=1)
    max_files: int = Field(8, gt=0)
    max_file_bytes: int = Field(25000000, gt=0)
    allowed_origins: list[str] = ["http://localhost:3000"]

    @model_validator(mode="after")
    def thresholds(self):
        if self.lower_threshold >= self.upper_threshold:
            raise ValueError("lower_threshold must be less than upper_threshold")
        return self
