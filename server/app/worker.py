import asyncio
import logging
import time
from .detector import LogoDetector

logger = logging.getLogger(__name__)

class TaskWorker:
    """Простой брокер на asyncio.Queue"""

    def __init__(self, detector: LogoDetector):
        self.detector = detector
        self.queue = asyncio.Queue()

    async def worker_loop(self):
        while True:
            task_id, image_bytes, future = await self.queue.get()
            logger.debug("Задача %s получена из очереди (размер=%d байт)", task_id, len(image_bytes))

            start = time.time()
            try:
                detections = self.detector.predict(image_bytes)
                elapsed = time.time() - start
                logger.info("Задача %s успешно обработана за %.3f c (найдено боксов=%d)",
                            task_id, elapsed, len(detections))
                future.set_result(detections)
            except Exception as e:
                logger.exception("Ошибка при обработке задачи %s", task_id)
                future.set_exception(e)
            finally:
                self.queue.task_done()

    async def enqueue(self, task_id: str, image_bytes: bytes):
        logger.debug("Задача %s добавлена в очередь (размер=%d байт)", task_id, len(image_bytes))
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self.queue.put((task_id, image_bytes, future))
        return await future
