"""
FastAPI Production Inference Application for ConvNeXt-Small (38-Class Plant Disease Classification).
"""

from contextlib import asynccontextmanager
import logging
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from deployment.config import (
    ALLOWED_CORS_ORIGINS,
    EXPECTED_NUM_CLASSES,
    MODEL_NAME,
)
from deployment.model import ConvNeXtInferenceService
from deployment.preprocessing import (
    get_inference_transforms,
    validate_and_preprocess_image,
)
from deployment.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictionResponse,
    RootResponse,
)

# Structured Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("convnext_api")

# Global Inference Service and Preprocessing Handle
inference_service: ConvNeXtInferenceService = None
inference_transform = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager: Loads model and transforms ONCE at startup.
    Fails fast if model loading or checkpoint validation fails.
    """
    global inference_service, inference_transform
    logger.info("Initializing ConvNeXt-Small Inference Engine...")

    try:
        inference_service = ConvNeXtInferenceService()
        inference_transform = get_inference_transforms()

        dev_str = str(inference_service.device).upper()
        banner = f"""
==================================================
CONVNEXT-SMALL API
==================================================
Model: ConvNeXt-Small
Classes: {EXPECTED_NUM_CLASSES}
Checkpoint: LOADED ({inference_service.checkpoint_path})
Class Mapping: LOADED ({len(inference_service.class_to_idx)} classes)
Preprocessing: LOADED (Deterministic: Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize)
Device: {dev_str}
Model Status: READY
==================================================
"""
        print(banner)
        logger.info("ConvNeXt-Small Inference API initialized and ready to serve traffic.")
    except Exception as exc:
        logger.critical(f"FATAL: Application startup failed: {exc}", exc_info=True)
        raise RuntimeError(f"Startup initialization failed: {exc}") from exc

    yield

    logger.info("ConvNeXt-Small Inference API shutting down...")


# FastAPI Application Definition
app = FastAPI(
    title="ConvNeXt-Small Crop Disease Classification API",
    description=(
        "Production inference service for 38-class crop and plant leaf disease diagnosis "
        "powered by ConvNeXt-Small with deterministic ImageNet preprocessing."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get(
    "/",
    response_model=RootResponse,
    tags=["General"],
    summary="Root Service Status",
    description="Retrieve basic service information, model identity, and operational status.",
)
async def root() -> RootResponse:
    """Root status endpoint."""
    return RootResponse(
        api_name="ConvNeXt-Small Crop Disease Classification API",
        model_name=MODEL_NAME,
        num_classes=EXPECTED_NUM_CLASSES,
        status="running",
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
    summary="Health Check",
    description="Check whether the model is loaded in memory and ready for inference.",
)
async def health() -> HealthResponse:
    """Health check endpoint."""
    if inference_service is None or not inference_service.is_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "model_loaded": False,
                "model_name": MODEL_NAME,
                "num_classes": EXPECTED_NUM_CLASSES,
                "device": "unknown",
            },
        )

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=MODEL_NAME,
        num_classes=EXPECTED_NUM_CLASSES,
        device=str(inference_service.device.type),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image file, format, or corrupted content"},
        503: {"model": ErrorResponse, "description": "Inference engine unavailable"},
        500: {"model": ErrorResponse, "description": "Internal prediction error"},
    },
    tags=["Inference"],
    summary="Classify Crop / Plant Leaf Image",
    description=(
        "Upload a plant or crop leaf image (JPEG/PNG/WEBP/BMP) via multipart/form-data. "
        "Returns the Top-1 predicted diagnosis along with Top-5 ranked classes and confidence scores."
    ),
)
async def predict_image(
    file: UploadFile = File(..., description="Crop leaf image file to diagnose"),
) -> PredictionResponse:
    """
    Execute image classification prediction.
    """
    # 1. Engine Availability Check
    if inference_service is None or not inference_service.is_ready or inference_transform is None:
        logger.error("Predict endpoint called but inference engine is not ready.")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "Inference service is currently unavailable."},
        )

    # 2. File Presence Validation
    if not file or not file.filename:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "No image file provided in request."},
        )

    # 3. Read and Preprocess Image
    try:
        image_bytes = await file.read()
        if not image_bytes or len(image_bytes) == 0:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"error": "Uploaded image file is empty."},
            )

        # In-memory validation and preprocessing
        image_tensor = validate_and_preprocess_image(image_bytes, inference_transform)

    except ValueError as val_err:
        logger.warning(f"Client input validation error: {val_err}")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": str(val_err)},
        )
    except Exception as exc:
        logger.error(f"Unexpected image processing error: {exc}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "Invalid or corrupted image data."},
        )

    # 4. Execute Model Inference
    try:
        prediction_result = inference_service.predict(image_tensor, top_k=5)
        return PredictionResponse(**prediction_result)
    except ValueError as val_err:
        logger.error(f"Inference input error: {val_err}")
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": str(val_err)},
        )
    except Exception as exc:
        logger.error(f"Inference execution failure: {exc}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "An error occurred during model inference."},
        )
