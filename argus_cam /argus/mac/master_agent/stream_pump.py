"""RTSP-to-Agent frame pump — reads RTSP frames and feeds them to the LangGraph agent."""
import asyncio
import base64
import logging
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from argus import config
from argus.mac.master_agent.graph import process_frame

logger = logging.getLogger(__name__)


class CameraStreamPump:
    """Reads RTSP frames and pumps them through the LangGraph camera agent."""

    def __init__(self, cam_config: dict):
        self.cam_id = cam_config["cam_id"]
        self.rtsp_url = cam_config["rtsp_url"]
        self.location = cam_config.get("location", "Unknown")
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._frame_count = 0

    async def start(self) -> None:
        """Start the frame pump loop."""
        self._running = True
        logger.info(f"Starting stream pump for {self.cam_id} ({self.location}): {self.rtsp_url}")

        while self._running:
            try:
                await self._pump_loop()
            except Exception as e:
                logger.error(f"Stream pump [{self.cam_id}] crashed: {e}")
                if self._running:
                    logger.info(f"Reconnecting {self.cam_id} in 5 seconds...")
                    await asyncio.sleep(5)

    async def _pump_loop(self) -> None:
        """Main pump loop using RTSPVideoTrack from argus_cam."""
        try:
            from live_vlm_webui.rtsp_track import RTSPVideoTrack
            rtsp_track = RTSPVideoTrack(self.rtsp_url)
            logger.info(f"RTSP track created for {self.cam_id}")
        except Exception as e:
            logger.error(f"Cannot create RTSP track for {self.cam_id}: {e}")
            logger.info(f"Falling back to OpenCV capture for {self.cam_id}")
            await self._pump_loop_cv2()
            return

        try:
            while self._running:
                try:
                    frame = await rtsp_track.recv()
                except StopAsyncIteration:
                    logger.warning(f"RTSP stream ended for {self.cam_id}")
                    break
                except Exception as e:
                    logger.error(f"Frame recv error [{self.cam_id}]: {e}")
                    break

                self._frame_count += 1

                # Only process every Nth frame
                if self._frame_count % config.FRAME_PROCESS_EVERY != 0:
                    continue

                # Convert VideoFrame to JPEG base64
                try:
                    img = frame.to_ndarray(format="bgr24")
                    _, jpeg_buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    frame_b64 = base64.b64encode(jpeg_buf.tobytes()).decode("utf-8")
                except Exception as e:
                    logger.error(f"Frame encode error [{self.cam_id}]: {e}")
                    continue

                # Process through the agent pipeline
                try:
                    result = await process_frame(self.cam_id, frame_b64, self._frame_count)
                    if result.get("threat_level", "none") != "none":
                        logger.info(
                            f"[{self.cam_id}] Frame {self._frame_count}: "
                            f"threat={result['threat_level']} reasons={result['reasons']}"
                        )
                except Exception as e:
                    logger.error(f"Agent process error [{self.cam_id}]: {e}")

                # Yield to event loop
                await asyncio.sleep(0)
        finally:
            try:
                rtsp_track.stop()
            except Exception:
                pass

    async def _pump_loop_cv2(self) -> None:
        """Fallback pump loop using OpenCV VideoCapture."""
        cap = cv2.VideoCapture(self.rtsp_url)
        if not cap.isOpened():
            logger.error(f"OpenCV cannot open {self.rtsp_url}")
            return

        logger.info(f"OpenCV capture opened for {self.cam_id}")
        try:
            while self._running:
                ret, img = cap.read()
                if not ret:
                    logger.warning(f"OpenCV read failed for {self.cam_id}")
                    break

                self._frame_count += 1
                if self._frame_count % config.FRAME_PROCESS_EVERY != 0:
                    continue

                _, jpeg_buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                frame_b64 = base64.b64encode(jpeg_buf.tobytes()).decode("utf-8")

                try:
                    result = await process_frame(self.cam_id, frame_b64, self._frame_count)
                    if result.get("threat_level", "none") != "none":
                        logger.info(f"[{self.cam_id}] threat={result['threat_level']}")
                except Exception as e:
                    logger.error(f"Agent error [{self.cam_id}]: {e}")

                await asyncio.sleep(0)
        finally:
            cap.release()

    async def stop(self) -> None:
        """Stop the pump."""
        self._running = False
        logger.info(f"Stream pump stopped for {self.cam_id}")


class MultiCameraPump:
    """Manages multiple CameraStreamPumps as concurrent tasks."""

    def __init__(self, camera_list: List[dict]):
        self.camera_list = camera_list
        self.pumps: List[CameraStreamPump] = []
        self._tasks: List[asyncio.Task] = []

    async def start_all(self) -> None:
        """Create and start all camera pumps."""
        for cam_config in self.camera_list:
            pump = CameraStreamPump(cam_config)
            self.pumps.append(pump)
            task = asyncio.create_task(pump.start())
            self._tasks.append(task)
            logger.info(f"Camera pump task started: {cam_config['cam_id']}")

        logger.info(f"MultiCameraPump: {len(self.pumps)} cameras active")

    async def stop_all(self) -> None:
        """Stop all camera pumps."""
        for pump in self.pumps:
            await pump.stop()
        for task in self._tasks:
            task.cancel()
        logger.info("All camera pumps stopped")
