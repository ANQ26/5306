from fastapi import (
    APIRouter, 
    HTTPException, 
    Query, 
    WebSocket, 
    WebSocketDisconnect,
    Request,
    Depends,
    status
)
from fastapi.responses import JSONResponse
from typing import Optional, List, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager
import json
import asyncio
import logging
import uuid
import secrets

from ..data_manager import building_system
from ..utils.websocket_manager import WebSocketConnectionManager, get_ws_manager, ConnectionStatus
from ..utils.broadcast_service import (
    BroadcastService, 
    get_broadcast_service,
    DashboardDataAssembler,
    BroadcastPriority
)
from ..utils.security import (
    SecurityManager,
    get_security_manager,
    RateLimitTier,
    SecurityLevel,
    APIKeyValidator
)
from ..utils.validators import (
    ControlOverrideRequest,
    SimulationRequest,
    TimeSeriesRequest,
    PredictionRequest,
    APIResponse,
    ErrorResponse,
    validate_positive_float,
    validate_positive_int
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

_ws_manager: Optional[WebSocketConnectionManager] = None
_broadcast_service: Optional[BroadcastService] = None
_security_manager: Optional[SecurityManager] = None
_is_initialized = False


async def initialize_services():
    global _ws_manager, _broadcast_service, _security_manager, _is_initialized
    
    if _is_initialized:
        return
    
    _ws_manager = get_ws_manager()
    _broadcast_service = get_broadcast_service()
    _security_manager = get_security_manager()
    
    await _ws_manager.start()
    await _broadcast_service.start()
    await _security_manager.start()
    
    _broadcast_service.add_broadcast_callback(_on_broadcast_complete)
    _broadcast_service.add_error_callback(_on_broadcast_error)
    
    _is_initialized = True
    logger.info("Dashboard router services initialized")


async def shutdown_services():
    global _is_initialized
    
    if not _is_initialized:
        return
    
    if _broadcast_service:
        await _broadcast_service.stop()
    if _ws_manager:
        await _ws_manager.stop()
    if _security_manager:
        await _security_manager.stop()
    
    _is_initialized = False
    logger.info("Dashboard router services shutdown")


async def _on_broadcast_complete(result: Dict[str, Any]):
    logger.debug(
        f"Broadcast complete: {result['success']} success, "
        f"{result['failed']} failed, latency: {result['latency_ms']}ms"
    )


async def _on_broadcast_error(error: Exception, context: Dict[str, Any]):
    logger.error(f"Broadcast error in {context.get('action')}: {error}")


async def broadcast_update(state):
    if not _broadcast_service:
        logger.warning("Broadcast service not initialized")
        return
    
    try:
        success = await _broadcast_service.broadcast_state(state)
        if not success:
            logger.warning("Failed to queue broadcast state")
    except Exception as e:
        logger.error(f"Error broadcasting update: {e}")


def _generate_request_id() -> str:
    return uuid.uuid4().hex[:12]


def _log_request_start(request: Request, endpoint: str, request_id: str):
    client_ip = request.client.host if request.client else "unknown"
    logger.info(
        f"[{request_id}] Request started: {request.method} {endpoint} "
        f"from {client_ip}"
    )


def _log_request_end(request_id: str, status_code: int, duration_ms: float):
    logger.info(
        f"[{request_id}] Request completed with status {status_code} "
        f"in {duration_ms:.2f}ms"
    )


@asynccontextmanager
async def request_context(request: Request, endpoint: str):
    request_id = _generate_request_id()
    start_time = datetime.now()
    
    try:
        _log_request_start(request, endpoint, request_id)
        yield request_id
    finally:
        duration = (datetime.now() - start_time).total_seconds() * 1000
        _log_request_end(request_id, 200, duration)


async def validate_rate_limit(request: Request, tier: RateLimitTier = RateLimitTier.BASIC):
    if not _security_manager:
        return None
    return await _security_manager.check_rate_limit(request, tier)


async def authenticate(request: Request, required_level: SecurityLevel = SecurityLevel.PUBLIC):
    if not _security_manager:
        return {'authenticated': False, 'level': 'public'}
    return await _security_manager.authenticate_request(request, required_level)


@router.get("/status")
async def get_dashboard_status(request: Request):
    async with request_context(request, "/status") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            data = await building_system.get_dashboard_data()
            
            response = APIResponse(
                status="success",
                message="Dashboard status retrieved successfully",
                data=data
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_dashboard_status: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.get("/environment")
async def get_environment_data(request: Request):
    async with request_context(request, "/environment") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            data = await building_system.get_dashboard_data()
            
            response = APIResponse(
                status="success",
                message="Environment data retrieved successfully",
                data=data.get('environment', {})
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_environment_data: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.get("/occupancy")
async def get_occupancy_data(request: Request):
    async with request_context(request, "/occupancy") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            data = await building_system.get_dashboard_data()
            
            response = APIResponse(
                status="success",
                message="Occupancy data retrieved successfully",
                data=data.get('occupancy', {})
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_occupancy_data: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.get("/control")
async def get_control_status(request: Request):
    async with request_context(request, "/control") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            data = await building_system.get_dashboard_data()
            
            response = APIResponse(
                status="success",
                message="Control status retrieved successfully",
                data=data.get('control', {})
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_control_status: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.get("/energy")
async def get_energy_data(request: Request):
    async with request_context(request, "/energy") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            data = await building_system.get_dashboard_data()
            
            response = APIResponse(
                status="success",
                message="Energy data retrieved successfully",
                data=data.get('energy', {})
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_energy_data: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.get("/carbon")
async def get_carbon_data(request: Request):
    async with request_context(request, "/carbon") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            summary = await building_system.get_carbon_summary()
            
            response = APIResponse(
                status="success",
                message="Carbon data retrieved successfully",
                data=summary
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_carbon_data: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.get("/timeseries")
async def get_time_series(
    request: Request,
    period_minutes: float = Query(60.0, ge=1.0, le=1440.0, description="Time period in minutes (1-1440)"),
    interval_seconds: float = Query(60.0, ge=1.0, le=3600.0, description="Data interval in seconds (1-3600)")
):
    async with request_context(request, "/timeseries") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            try:
                validate_positive_float(period_minutes, "period_minutes")
                validate_positive_float(interval_seconds, "interval_seconds")
            except ValueError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error="validation_error",
                        detail=str(e),
                        request_id=request_id
                    ).dict()
                )
            
            data = await building_system.get_time_series_data(
                period_minutes=period_minutes,
                interval_seconds=interval_seconds
            )
            
            response = {
                "status": "success",
                "period_minutes": period_minutes,
                "interval_seconds": interval_seconds,
                "data": data,
                "timestamp": datetime.now().isoformat()
            }
            
            return JSONResponse(content=response)
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_time_series: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.get("/prediction")
async def get_prediction_data(
    request: Request,
    horizon_seconds: float = Query(300.0, ge=60.0, le=3600.0, description="Prediction horizon in seconds (60-3600)")
):
    async with request_context(request, "/prediction") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            data = await building_system.get_dashboard_data()
            prediction = data.get('prediction', None)
            
            response = APIResponse(
                status="success",
                message="Prediction data retrieved successfully",
                data=prediction
            )
            
            return JSONResponse(content={
                **response.dict(),
                "horizon_seconds": horizon_seconds
            })
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_prediction_data: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.get("/heatmap")
async def get_heatmap_data(request: Request):
    async with request_context(request, "/heatmap") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.BASIC)
            
            data = await building_system.get_dashboard_data()
            
            response = APIResponse(
                status="success",
                message="Heatmap data retrieved successfully",
                data={
                    "heatmap": data.get('infrared_heatmap', []),
                    "people_positions": data.get('occupancy', {}).get('people_positions', [])
                }
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_heatmap_data: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.post("/simulation/set")
async def set_simulation_state(
    request: Request,
    people_count: int = Query(0, ge=0, le=20, description="Number of people (0-20)"),
    activity_level: float = Query(0.0, ge=0.0, le=1.0, description="Activity intensity (0.0-1.0)")
):
    async with request_context(request, "/simulation/set") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.PRO)
            await authenticate(request, SecurityLevel.API_KEY)
            
            try:
                validate_positive_int(people_count, "people_count")
                validate_positive_float(activity_level, "activity_level")
            except ValueError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error="validation_error",
                        detail=str(e),
                        request_id=request_id
                    ).dict()
                )
            
            if people_count < 0 or people_count > 20:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error="validation_error",
                        detail="people_count must be between 0 and 20",
                        request_id=request_id
                    ).dict()
                )
            
            if activity_level < 0.0 or activity_level > 1.0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error="validation_error",
                        detail="activity_level must be between 0.0 and 1.0",
                        request_id=request_id
                    ).dict()
                )
            
            building_system.set_simulated_state(
                people_count=people_count,
                activity_level=activity_level
            )
            
            logger.info(
                f"[{request_id}] Simulation state set: "
                f"{people_count} people, activity={activity_level}"
            )
            
            response = APIResponse(
                status="success",
                message=f"Simulation state set: {people_count} people, activity={activity_level}",
                data={
                    "people_count": people_count,
                    "activity_level": activity_level
                }
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in set_simulation_state: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.post("/control/override")
async def override_control(
    request: Request,
    lighting_level: Optional[float] = Query(None, ge=0.0, le=1.0, description="Lighting level (0.0-1.0)"),
    lighting_status: Optional[bool] = Query(None, description="Lighting status"),
    temperature_target: Optional[float] = Query(None, ge=16.0, le=32.0, description="Target temperature (16-32°C)"),
    hvac_mode: Optional[str] = Query(None, description="HVAC mode"),
    hvac_status: Optional[bool] = Query(None, description="HVAC status"),
    ventilation_level: Optional[float] = Query(None, ge=0.0, le=1.0, description="Ventilation level (0.0-1.0)"),
    ventilation_status: Optional[bool] = Query(None, description="Ventilation status")
):
    async with request_context(request, "/control/override") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.PRO)
            await authenticate(request, SecurityLevel.API_KEY)
            
            if lighting_level is not None and (lighting_level < 0.0 or lighting_level > 1.0):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error="validation_error",
                        detail="lighting_level must be between 0.0 and 1.0",
                        request_id=request_id
                    ).dict()
                )
            
            if ventilation_level is not None and (ventilation_level < 0.0 or ventilation_level > 1.0):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error="validation_error",
                        detail="ventilation_level must be between 0.0 and 1.0",
                        request_id=request_id
                    ).dict()
                )
            
            if temperature_target is not None and (temperature_target < 16.0 or temperature_target > 32.0):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ErrorResponse(
                        error="validation_error",
                        detail="temperature_target must be between 16.0 and 32.0",
                        request_id=request_id
                    ).dict()
                )
            
            result = await building_system.override_control(
                lighting_level=lighting_level,
                lighting_status=lighting_status,
                temperature_target=temperature_target,
                hvac_mode=hvac_mode,
                hvac_status=hvac_status,
                ventilation_level=ventilation_level,
                ventilation_status=ventilation_status
            )
            
            logger.info(f"[{request_id}] Control override applied")
            
            response = APIResponse(
                status="success",
                message="Control parameters updated successfully",
                data=result
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in override_control: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.post("/control/reset")
async def reset_to_adaptive(request: Request):
    async with request_context(request, "/control/reset") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.PRO)
            await authenticate(request, SecurityLevel.API_KEY)
            
            result = await building_system.reset_to_adaptive()
            
            logger.info(f"[{request_id}] Control reset to adaptive mode")
            
            response = APIResponse(
                status="success",
                message="System reset to adaptive mode",
                data=result
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in reset_to_adaptive: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    if not _ws_manager:
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
        return
    
    client_id = _generate_client_id(websocket)
    
    try:
        await websocket.accept()
        
        connected = await _ws_manager.connect(
            websocket=websocket,
            client_id=client_id,
            metadata={
                'connected_at': datetime.now().isoformat(),
                'client_host': websocket.client.host if websocket.client else None
            }
        )
        
        if not connected:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return
        
        logger.info(f"WebSocket client {client_id} connected")
        
        try:
            while True:
                try:
                    data = await asyncio.wait_for(
                        websocket.receive_text(),
                        timeout=30.0
                    )
                    
                    await _ws_manager.update_activity(client_id)
                    
                    try:
                        message = json.loads(data)
                        
                        if message.get('type') == 'ping':
                            await websocket.send_json({
                                'type': 'pong',
                                'timestamp': datetime.now().isoformat()
                            })
                        
                        elif message.get('type') == 'subscribe':
                            channels = message.get('channels', ['all'])
                            logger.debug(f"Client {client_id} subscribed to channels: {channels}")
                    
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON from client {client_id}")
                
                except asyncio.TimeoutError:
                    try:
                        await websocket.send_json({'type': 'ping'})
                    except Exception:
                        raise WebSocketDisconnect()
        
        except WebSocketDisconnect:
            logger.info(f"WebSocket client {client_id} disconnected normally")
        except Exception as e:
            logger.error(f"WebSocket client {client_id} error: {e}")
        finally:
            await _ws_manager.disconnect(client_id, reason="disconnected")
    
    except WebSocketDisconnect:
        logger.info(f"WebSocket client {client_id} disconnected during handshake")
    except Exception as e:
        logger.error(f"WebSocket endpoint error for {client_id}: {e}")
        try:
            await _ws_manager.disconnect(client_id, reason="error")
        except Exception:
            pass


def _generate_client_id(websocket: WebSocket) -> str:
    if websocket.client:
        host = websocket.client.host
        port = websocket.client.port
        return f"{host}:{port}:{secrets.token_hex(4)}"
    return f"anon:{secrets.token_hex(8)}"


@router.get("/health")
async def health_check(request: Request):
    async with request_context(request, "/health") as request_id:
        try:
            ws_stats = _ws_manager.get_stats() if _ws_manager else {}
            broadcast_stats = _broadcast_service.get_metrics() if _broadcast_service else {}
            security_stats = _security_manager.get_rate_limiter().get_stats() if _security_manager else {}
            
            health_info = {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "system_running": building_system.is_running(),
                "services": {
                    "websocket_manager": {
                        "status": "running" if _ws_manager and _ws_manager._is_running else "stopped",
                        "stats": ws_stats
                    },
                    "broadcast_service": {
                        "status": "running" if _broadcast_service and _broadcast_service._is_running else "stopped",
                        "stats": broadcast_stats
                    },
                    "security_manager": {
                        "status": "running" if _security_manager and _security_manager._rate_limiter._is_running else "stopped",
                        "stats": security_stats
                    }
                },
                "request_id": request_id
            }
            
            return JSONResponse(content=health_info)
            
        except Exception as e:
            logger.error(f"[{request_id}] Health check error: {e}")
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "unhealthy",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                }
            )


@router.get("/monitoring/stats")
async def get_monitoring_stats(request: Request):
    async with request_context(request, "/monitoring/stats") as request_id:
        try:
            await validate_rate_limit(request, RateLimitTier.PRO)
            await authenticate(request, SecurityLevel.API_KEY)
            
            stats = {
                "websocket": _ws_manager.get_stats() if _ws_manager else {},
                "broadcast": _broadcast_service.get_metrics() if _broadcast_service else {},
                "security": _security_manager.get_rate_limiter().get_stats() if _security_manager else {},
                "connections": {
                    "active": len(_ws_manager.get_active_connections()) if _ws_manager else 0
                }
            }
            
            response = APIResponse(
                status="success",
                message="Monitoring stats retrieved successfully",
                data=stats
            )
            
            return JSONResponse(content=response.dict())
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"[{request_id}] Error in get_monitoring_stats: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="internal_server_error",
                    detail=str(e),
                    request_id=request_id
                ).dict()
            )
