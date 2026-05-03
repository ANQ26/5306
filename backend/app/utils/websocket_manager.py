from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import asyncio
import logging
from collections import defaultdict
from enum import Enum

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class ConnectionStatus(Enum):
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    ERROR = "error"


@dataclass
class WebSocketConnection:
    websocket: WebSocket
    client_id: str
    connected_at: datetime
    last_activity: datetime
    status: ConnectionStatus = ConnectionStatus.CONNECTED
    message_count: int = 0
    error_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class WebSocketConnectionManager:
    def __init__(
        self,
        max_connections: int = 1000,
        connection_timeout: float = 300.0,
        cleanup_interval: float = 60.0,
        max_errors_per_connection: int = 5
    ):
        self._connections: Dict[str, WebSocketConnection] = {}
        self._lock = asyncio.Lock()
        self._max_connections = max_connections
        self._connection_timeout = connection_timeout
        self._cleanup_interval = cleanup_interval
        self._max_errors_per_connection = max_errors_per_connection
        self._cleanup_task: Optional[asyncio.Task] = None
        self._is_running = False
        
        self._connection_stats = {
            'total_connections': 0,
            'active_connections': 0,
            'disconnections': 0,
            'errors': 0,
            'messages_sent': 0,
            'messages_received': 0
        }

    async def start(self):
        if self._is_running:
            logger.warning("WebSocketConnectionManager already running")
            return
        
        self._is_running = True
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("WebSocketConnectionManager started with cleanup loop")

    async def stop(self):
        self._is_running = False
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
        
        await self._disconnect_all()
        logger.info("WebSocketConnectionManager stopped")

    async def connect(
        self,
        websocket: WebSocket,
        client_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        async with self._lock:
            if len(self._connections) >= self._max_connections:
                logger.warning(f"Connection rejected: max connections ({self._max_connections}) reached")
                return False
            
            if client_id in self._connections:
                logger.warning(f"Client {client_id} already connected, replacing old connection")
                await self._safe_disconnect(client_id, notify=False)
            
            now = datetime.now()
            connection = WebSocketConnection(
                websocket=websocket,
                client_id=client_id,
                connected_at=now,
                last_activity=now,
                metadata=metadata or {}
            )
            
            self._connections[client_id] = connection
            self._connection_stats['total_connections'] += 1
            self._connection_stats['active_connections'] = len(self._connections)
            
            logger.info(f"Client {client_id} connected. Total connections: {len(self._connections)}")
            return True

    async def disconnect(self, client_id: str, reason: str = "normal"):
        async with self._lock:
            await self._safe_disconnect(client_id, reason=reason)

    async def _safe_disconnect(
        self,
        client_id: str,
        notify: bool = True,
        reason: str = "normal"
    ):
        if client_id not in self._connections:
            return
        
        connection = self._connections[client_id]
        connection.status = ConnectionStatus.DISCONNECTED
        
        try:
            if notify:
                await connection.websocket.close()
        except Exception as e:
            logger.debug(f"Error closing WebSocket for {client_id}: {e}")
        
        del self._connections[client_id]
        self._connection_stats['active_connections'] = len(self._connections)
        self._connection_stats['disconnections'] += 1
        
        logger.info(f"Client {client_id} disconnected. Reason: {reason}. Total connections: {len(self._connections)}")

    async def _disconnect_all(self):
        client_ids = list(self._connections.keys())
        for client_id in client_ids:
            await self._safe_disconnect(client_id, reason="shutdown")

    async def send_message(self, client_id: str, message: Dict[str, Any]) -> bool:
        async with self._lock:
            if client_id not in self._connections:
                logger.debug(f"Cannot send to {client_id}: not connected")
                return False
            
            connection = self._connections[client_id]
            
            if connection.status != ConnectionStatus.CONNECTED:
                logger.warning(f"Cannot send to {client_id}: connection status {connection.status}")
                return False
            
            try:
                await connection.websocket.send_json(message)
                connection.last_activity = datetime.now()
                connection.message_count += 1
                self._connection_stats['messages_sent'] += 1
                return True
            except Exception as e:
                connection.error_count += 1
                self._connection_stats['errors'] += 1
                logger.error(f"Error sending message to {client_id}: {e}")
                
                if connection.error_count >= self._max_errors_per_connection:
                    logger.warning(f"Client {client_id} exceeded error limit, disconnecting")
                    await self._safe_disconnect(client_id, reason="error_limit_exceeded")
                
                return False

    async def broadcast(self, message: Dict[str, Any]) -> Dict[str, Any]:
        results = {
            'success': 0,
            'failed': 0,
            'failed_clients': []
        }
        
        async with self._lock:
            client_ids = list(self._connections.keys())
        
        for client_id in client_ids:
            success = await self.send_message(client_id, message)
            if success:
                results['success'] += 1
            else:
                results['failed'] += 1
                results['failed_clients'].append(client_id)
        
        if results['failed'] > 0:
            logger.warning(f"Broadcast: {results['success']} success, {results['failed']} failed")
        
        return results

    async def update_activity(self, client_id: str):
        async with self._lock:
            if client_id in self._connections:
                self._connections[client_id].last_activity = datetime.now()
                self._connection_stats['messages_received'] += 1

    async def get_connection(self, client_id: str) -> Optional[WebSocketConnection]:
        async with self._lock:
            return self._connections.get(client_id)

    def get_stats(self) -> Dict[str, Any]:
        return {
            **self._connection_stats,
            'max_connections': self._max_connections,
            'connection_timeout_seconds': self._connection_timeout,
            'timestamp': datetime.now().isoformat()
        }

    def get_active_connections(self) -> List[str]:
        return list(self._connections.keys())

    async def _cleanup_loop(self):
        while self._is_running:
            try:
                await asyncio.sleep(self._cleanup_interval)
                await self._cleanup_stale_connections()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in cleanup loop: {e}")

    async def _cleanup_stale_connections(self):
        now = datetime.now()
        timeout_delta = timedelta(seconds=self._connection_timeout)
        
        async with self._lock:
            stale_clients = [
                client_id
                for client_id, connection in self._connections.items()
                if (now - connection.last_activity) > timeout_delta
            ]
        
        for client_id in stale_clients:
            logger.info(f"Cleaning up stale connection: {client_id}")
            async with self._lock:
                await self._safe_disconnect(client_id, reason="timeout")
        
        if stale_clients:
            logger.info(f"Cleaned up {len(stale_clients)} stale connections")


_ws_manager_instance: Optional[WebSocketConnectionManager] = None


def get_ws_manager() -> WebSocketConnectionManager:
    global _ws_manager_instance
    if _ws_manager_instance is None:
        _ws_manager_instance = WebSocketConnectionManager()
    return _ws_manager_instance
