"""
Pydantic Schemas for ConvNeXt-Small FastAPI Inference API.
"""

from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class RootResponse(BaseModel):
    """Schema for root GET / endpoint."""
    api_name: str = Field(..., description="API display name")
    model_name: str = Field(..., description="Model architecture identifier")
    num_classes: int = Field(..., description="Number of classification classes")
    status: str = Field(..., description="API operational status")


class HealthResponse(BaseModel):
    """Schema for health GET /health endpoint."""
    status: str = Field(..., description="Service health state")
    model_loaded: bool = Field(..., description="Whether model is initialized in memory")
    model_name: str = Field(..., description="Model architecture identifier")
    num_classes: int = Field(..., description="Number of classification classes")
    device: str = Field(..., description="Active compute device (cuda or cpu)")


class PredictionItem(BaseModel):
    """Single prediction item with class name and confidence score."""
    model_config = ConfigDict(populate_by_name=True)

    class_name: str = Field(..., alias="class", serialization_alias="class", description="Predicted class name")
    confidence: float = Field(..., description="Probability confidence score (0.0 - 1.0)")


class PredictionResponse(BaseModel):
    """Schema for prediction POST /predict response."""
    predicted_class: str = Field(..., description="Top-1 predicted class name")
    confidence: float = Field(..., description="Top-1 confidence score (0.0 - 1.0)")
    confidence_percentage: float = Field(..., description="Top-1 confidence percentage (0.0 - 100.0)")
    top_5_predictions: List[PredictionItem] = Field(..., description="Ranked top-5 predictions")
    model_name: Optional[str] = Field("convnext_small", description="Model architecture identifier")
    num_classes: Optional[int] = Field(38, description="Number of classification classes")


class ErrorResponse(BaseModel):
    """Schema for standardized error response."""
    error: str = Field(..., description="Human-readable error description")
