from typing import Dict, Any, List, Optional, Callable, Awaitable
from datetime import datetime
from dataclasses import dataclass, asdict
import asyncio
import logging
import time
from enum import Enum
from collections import deque

from .websocket_manager import get_ws_manager, WebSocketConnectionManager

logger = logging.getLogger(__name__)


class BroadcastPriority(Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


class MessageType(Enum):
    DASHBOARD_UPDATE = "dashboard_update"
    ENVIRONMENT_UPDATE = "environment_update"
    OCCUPANCY_UPDATE = "occupancy_update"
    CONTROL_UPDATE = "control_update"
    ENERGY_UPDATE = "energy_update"
    CARBON_UPDATE = "carbon_update"
    ALERT = "alert"
    SYSTEM_STATUS = "system_status"
    PING = "ping"


@dataclass
class BroadcastMetrics:
    total_messages: int = 0
    successful_deliveries: int = 0
    failed_deliveries: int = 0
    total_broadcasts: int = 0
    avg_latency_ms: float = 0.0
    last_broadcast_at: Optional[datetime] = None
    errors: List[Dict[str, Any]] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class DashboardDataAssembler:
    @staticmethod
    def assemble_dashboard_message(state: Any) -> Dict[str, Any]:
        try:
            start_time = time.perf_counter()
            
            message = {
                'type': MessageType.DASHBOARD_UPDATE.value,
                'timestamp': datetime.now().isoformat(),
                'data': {
                    'timestamp': state.timestamp.isoformat() if hasattr(state, 'timestamp') else datetime.now().isoformat(),
                    'environment': DashboardDataAssembler._extract_environment(state),
                    'occupancy': DashboardDataAssembler._extract_occupancy(state),
                    'control': DashboardDataAssembler._extract_control(state),
                    'energy': DashboardDataAssembler._extract_energy(state),
                    'carbon': DashboardDataAssembler._extract_carbon(state)
                }
            }
            
            latency = (time.perf_counter() - start_time) * 1000
            logger.debug(f"Dashboard message assembled in {latency:.2f}ms")
            
            return message
            
        except Exception as e:
            logger.error(f"Error assembling dashboard message: {e}")
            raise

    @staticmethod
    def _extract_environment(state: Any) -> Dict[str, Any]:
        try:
            if hasattr(state, 'sensor_data'):
                env_data = state.sensor_data.get('environment', {})
                return {
                    'temperature': float(env_data.get('temperature', 0)),
                    'humidity': float(env_data.get('humidity', 0)),
                    'co2': float(env_data.get('co2', 0)),
                    'lux': float(env_data.get('lux', 0)),
                    'pressure': float(env_data.get('pressure', 0)) if env_data.get('pressure') else None
                }
            return {}
        except Exception as e:
            logger.warning(f"Error extracting environment data: {e}")
            return {}

    @staticmethod
    def _extract_occupancy(state: Any) -> Dict[str, Any]:
        try:
            if hasattr(state, 'occupancy_data'):
                occ_data = state.occupancy_data
                return {
                    'person_count': int(occ_data.get('person_count', 0)),
                    'activity_intensity': float(occ_data.get('activity_intensity', 0.0)),
                    'people_positions': occ_data.get('people_positions', []),
                    'confidence': float(occ_data.get('confidence', 0.0))
                }
            return {}
        except Exception as e:
            logger.warning(f"Error extracting occupancy data: {e}")
            return {}

    @staticmethod
    def _extract_control(state: Any) -> Dict[str, Any]:
        try:
            if hasattr(state, 'control_state'):
                ctrl = state.control_state
                return {
                    'lighting': {
                        'level': float(ctrl.lighting_level) if hasattr(ctrl, 'lighting_level') else 0.0,
                        'status': bool(ctrl.lighting_status) if hasattr(ctrl, 'lighting_status') else False,
                        'power': float(ctrl.lighting_power) if hasattr(ctrl, 'lighting_power') else 0.0
                    },
                    'hvac': {
                        'target_temp': float(ctrl.temperature_target) if hasattr(ctrl, 'temperature_target') else 24.0,
                        'mode': str(ctrl.hvac_mode) if hasattr(ctrl, 'hvac_mode') else 'auto',
                        'status': bool(ctrl.hvac_status) if hasattr(ctrl, 'hvac_status') else False,
                        'power': float(ctrl.hvac_power) if hasattr(ctrl, 'hvac_power') else 0.0
                    },
                    'ventilation': {
                        'level': float(ctrl.ventilation_level) if hasattr(ctrl, 'ventilation_level') else 0.0,
                        'status': bool(ctrl.ventilation_status) if hasattr(ctrl, 'ventilation_status') else False,
                        'power': float(ctrl.ventilation_power) if hasattr(ctrl, 'ventilation_power') else 0.0
                    },
                    'adaptive_mode': bool(ctrl.adaptive_mode) if hasattr(ctrl, 'adaptive_mode') else True
                }
            return {}
        except Exception as e:
            logger.warning(f"Error extracting control data: {e}")
            return {}

    @staticmethod
    def _extract_energy(state: Any) -> Dict[str, Any]:
        try:
            if hasattr(state, 'energy_data'):
                return state.energy_data
            return {}
        except Exception as e:
            logger.warning(f"Error extracting energy data: {e}")
            return {}

    @staticmethod
    def _extract_carbon(state: Any) -> Dict[str, Any]:
        try:
            if hasattr(state, 'carbon_data'):
                return state.carbon_data
            return {}
        except Exception as e:
            logger.warning(f"Error extracting carbon data: {e}")
            return {}

    @staticmethod
    def assemble_alert_message(
        alert_type: str,
        message: str,
        severity: str = "warning",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        return {
            'type': MessageType.ALERT.value,
            'timestamp': datetime.now().isoformat(),
            'data': {
                'alert_type': alert_type,
                'message': message,
                'severity': severity,
                'metadata': metadata or {}
            }
        }

    @staticmethod
    def assemble_system_status_message(status: Dict[str, Any]) -> Dict[str, Any]:
        return {
            'type': MessageType.SYSTEM_STATUS.value,
            'timestamp': datetime.now().isoformat(),
            'data': status
        }


class BroadcastService:
    def __init__(
        self,
        ws_manager: Optional[WebSocketConnectionManager] = None,
        max_queue_size: int = 1000,
        batch_size: int = 100,
        debounce_ms: int = 50
    ):
        self._ws_manager = ws_manager or get_ws_manager()
        self._data_assembler = DashboardDataAssembler()
        
        self._max_queue_size = max_queue_size
        self._batch_size = batch_size
        self._debounce_ms = debounce_ms
        
        self._message_queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)
        self._metrics = BroadcastMetrics()
        self._latency_history: deque = deque(maxlen=100)
        
        self._broadcast_task: Optional[asyncio.Task] = None
        self._is_running = False
        
        self._on_broadcast_complete: List[Callable[[Dict[str, Any]], Awaitable[None]]] = []
        self._on_error: List[Callable[[Exception, Dict[str, Any]], Awaitable[None]]] = []

    async def start(self):
        if self._is_running:
            logger.warning("BroadcastService already running")
            return
        
        self._is_running = True
        self._broadcast_task = asyncio.create_task(self._broadcast_worker())
        logger.info("BroadcastService started")

    async def stop(self):
        self._is_running = False
        
        if self._broadcast_task:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
        
        logger.info(f"BroadcastService stopped. Metrics: {self.get_metrics()}")

    def add_broadcast_callback(self, callback: Callable[[Dict[str, Any]], Awaitable[None]]):
        self._on_broadcast_complete.append(callback)

    def add_error_callback(self, callback: Callable[[Exception, Dict[str, Any]], Awaitable[None]]):
        self._on_error.append(callback)

    async def queue_broadcast(
        self,
        message: Dict[str, Any],
        priority: BroadcastPriority = BroadcastPriority.NORMAL
    ) -> bool:
        try:
            if self._message_queue.full():
                logger.warning("Message queue full, dropping oldest message")
                try:
                    self._message_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            
            queued_message = {
                'message': message,
                'priority': priority,
                'queued_at': time.perf_counter()
            }
            
            await self._message_queue.put(queued_message)
            self._metrics.total_messages += 1
            
            logger.debug(f"Message queued. Queue size: {self._message_queue.qsize()}")
            return True
            
        except Exception as e:
            logger.error(f"Error queuing message: {e}")
            await self._notify_error(e, {'action': 'queue_message'})
            return False

    async def broadcast_state(self, state: Any) -> bool:
        try:
            message = self._data_assembler.assemble_dashboard_message(state)
            return await self.queue_broadcast(message, BroadcastPriority.HIGH)
        except Exception as e:
            logger.error(f"Error broadcasting state: {e}")
            return False

    async def send_alert(
        self,
        alert_type: str,
        message: str,
        severity: str = "warning",
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        try:
            alert_msg = self._data_assembler.assemble_alert_message(
                alert_type, message, severity, metadata
            )
            return await self.queue_broadcast(alert_msg, BroadcastPriority.CRITICAL)
        except Exception as e:
            logger.error(f"Error sending alert: {e}")
            return False

    async def broadcast_direct(self, message: Dict[str, Any]) -> Dict[str, Any]:
        start_time = time.perf_counter()
        
        try:
            results = await self._ws_manager.broadcast(message)
            
            latency = (time.perf_counter() - start_time) * 1000
            self._latency_history.append(latency)
            self._metrics.avg_latency_ms = sum(self._latency_history) / len(self._latency_history)
            self._metrics.last_broadcast_at = datetime.now()
            self._metrics.total_broadcasts += 1
            self._metrics.successful_deliveries += results['success']
            self._metrics.failed_deliveries += results['failed']
            
            broadcast_result = {
                'success': results['success'],
                'failed': results['failed'],
                'latency_ms': round(latency, 2),
                'timestamp': datetime.now().isoformat()
            }
            
            await self._notify_broadcast_complete(broadcast_result)
            
            logger.debug(
                f"Direct broadcast complete: {results['success']} success, "
                f"{results['failed']} failed, latency: {latency:.2f}ms"
            )
            
            return broadcast_result
            
        except Exception as e:
            logger.error(f"Error in direct broadcast: {e}")
            await self._notify_error(e, {'action': 'direct_broadcast'})
            return {
                'success': 0,
                'failed': -1,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    async def _broadcast_worker(self):
        while self._is_running:
            try:
                batch = []
                timeout = self._debounce_ms / 1000.0
                
                try:
                    item = await asyncio.wait_for(
                        self._message_queue.get(),
                        timeout=timeout
                    )
                    batch.append(item)
                    
                    while len(batch) < self._batch_size and not self._message_queue.empty():
                        try:
                            item = self._message_queue.get_nowait()
                            batch.append(item)
                        except asyncio.QueueEmpty:
                            break
                            
                except asyncio.TimeoutError:
                    if not batch:
                        continue
                
                if batch:
                    await self._process_batch(batch)
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in broadcast worker: {e}")
                await self._notify_error(e, {'action': 'broadcast_worker'})

    async def _process_batch(self, batch: List[Dict[str, Any]]):
        if not batch:
            return
        
        batch_start = time.perf_counter()
        
        sorted_batch = sorted(
            batch,
            key=lambda x: {
                BroadcastPriority.CRITICAL: 0,
                BroadcastPriority.HIGH: 1,
                BroadcastPriority.NORMAL: 2,
                BroadcastPriority.LOW: 3
            }[x['priority']]
        )
        
        for item in sorted_batch:
            try:
                queued_latency = (time.perf_counter() - item['queued_at']) * 1000
                logger.debug(f"Processing message queued {queued_latency:.2f}ms ago")
                
                await self.broadcast_direct(item['message'])
                
            except Exception as e:
                logger.error(f"Error processing batch item: {e}")
                self._metrics.errors.append({
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
                
                if len(self._metrics.errors) > 100:
                    self._metrics.errors = self._metrics.errors[-50:]

        total_latency = (time.perf_counter() - batch_start) * 1000
        logger.debug(f"Batch of {len(batch)} messages processed in {total_latency:.2f}ms")

    async def _notify_broadcast_complete(self, result: Dict[str, Any]):
        for callback in self._on_broadcast_complete:
            try:
                await callback(result)
            except Exception as e:
                logger.error(f"Error in broadcast callback: {e}")

    async def _notify_error(self, error: Exception, context: Dict[str, Any]):
        for callback in self._on_error:
            try:
                await callback(error, context)
            except Exception as e:
                logger.error(f"Error in error callback: {e}")

    def get_metrics(self) -> Dict[str, Any]:
        return {
            'total_messages': self._metrics.total_messages,
            'successful_deliveries': self._metrics.successful_deliveries,
            'failed_deliveries': self._metrics.failed_deliveries,
            'total_broadcasts': self._metrics.total_broadcasts,
            'avg_latency_ms': round(self._metrics.avg_latency_ms, 2),
            'last_broadcast_at': self._metrics.last_broadcast_at.isoformat() if self._metrics.last_broadcast_at else None,
            'queue_size': self._message_queue.qsize(),
            'error_count': len(self._metrics.errors),
            'timestamp': datetime.now().isoformat()
        }

    def get_connection_stats(self) -> Dict[str, Any]:
        return self._ws_manager.get_stats()


_broadcast_service_instance: Optional[BroadcastService] = None


def get_broadcast_service() -> BroadcastService:
    global _broadcast_service_instance
    if _broadcast_service_instance is None:
        _broadcast_service_instance = BroadcastService()
    return _broadcast_service_instance
