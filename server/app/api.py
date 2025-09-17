import imghdr
import time
import logging
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from .models import DetectionResponse, ErrorResponse
from .config import SUPPORTED_FORMATS, MAX_FILE_SIZE_MB
from .worker import TaskWorker
from . import state

router = APIRouter()
logger = logging.getLogger(__name__)
worker: TaskWorker = None


def validate_file(data: bytes):
    """
    Проверка загруженного файла на корректность и безопасность.
    """

    # Проверка размера
    if len(data) == 0:
        logger.warning("Файл отклонён: пустой")
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(error="Empty file", detail="File has no content").dict()
        )

    if len(data) > MAX_FILE_SIZE_MB * 1024 * 1024:
        size_mb = round(len(data) / (1024 * 1024), 2)
        logger.warning("Файл отклонён: слишком большой (%.2f MB)", size_mb)
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error="File too large",
                detail=f"Limit {MAX_FILE_SIZE_MB}MB"
            ).dict()
        )

    # Определение реального типа через imghdr
    kind = imghdr.what(None, data)
    if kind not in SUPPORTED_FORMATS:
        logger.warning("Файл отклонён: неподдерживаемый формат (%s)", kind)
        return JSONResponse(
            status_code=415,
            content=ErrorResponse(
                error="Unsupported format",
                detail=f"File content is not a valid image, detected={kind}"
            ).dict()
        )

    # Попытка открыть изображение через Pillow (ловим битые файлы)
    try:
        img = Image.open(BytesIO(data))
        img.verify()  # проверка целостности
    except UnidentifiedImageError:
        logger.warning("Файл отклонён: повреждённое изображение")
        return JSONResponse(
            status_code=415,
            content=ErrorResponse(
                error="Corrupted image",
                detail="Image cannot be decoded"
            ).dict()
        )
    except Exception as e:
        logger.exception("Ошибка при валидации изображения")
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="Image validation error",
                detail=str(e)
            ).dict()
        )

    logger.info("Файл прошёл валидацию: формат=%s, размер=%.2f MB", kind, len(data)/(1024*1024))
    return None  # если всё ок


@router.post("/detect", response_model=DetectionResponse,
             responses={400: {"model": ErrorResponse}, 415: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def detect_logo(file: UploadFile = File(...)):
    data = await file.read()
    task_id = str(int(time.time() * 1000))

    logger.info("Запрос /detect: id=%s, filename=%s, size=%d bytes",
                task_id, file.filename, len(data))

    # Валидация входа
    error = validate_file(data)
    if error:
        return error

    # Запуск задачи
    try:
        detections = await state.worker.enqueue(task_id, data)
        logger.info("Задача %s успешно обработана, найдено боксов=%d",
                    task_id, len(detections))
        return DetectionResponse(detections=detections)
    except TimeoutError as e:
        logger.warning("Задача %s превысила лимит времени: %s", task_id, str(e))
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(error="Timeout", detail=str(e)).dict()
        )
    except Exception as e:
        logger.exception("Внутренняя ошибка при обработке задачи %s", task_id)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(error="Internal error", detail=str(e)).dict()
        )
