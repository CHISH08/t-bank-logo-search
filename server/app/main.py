import asyncio
import uvicorn
from fastapi import FastAPI
import logging
import torch

from .api import router, worker
from .detector import LogoDetector
from .worker import TaskWorker
from . import state

logger = logging.getLogger(__name__)
logger.info("Сервис T-Bank Logo Detector запущен")
app = FastAPI(title="T-Bank Logo Detector", version="1.0")
app.include_router(router)

@app.on_event("startup")
async def startup_event():
    """Первичный запуск микросервиса"""
    import app.config as cfg  # чтобы обновить глобально
    if not torch.cuda.is_available():
        cfg.DEVICE = "cpu"
        logger.warning("CUDA не доступна, используем CPU")

    detector = LogoDetector(weights_path=cfg.MODEL_CHECKPOINT, device=cfg.DEVICE)
    logger.info("Модель загружена: %s (device=%s)", cfg.MODEL_CHECKPOINT, cfg.DEVICE)
    state.worker = TaskWorker(detector)
    asyncio.create_task(state.worker.worker_loop())

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        log_config="log_config.json",
    )
