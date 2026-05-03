from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from typing import Optional, List, Dict, Any
from datetime import datetime
import json
import asyncio

from ..data_manager import building_system

router = APIRouter(prefix="/dashboard", tags=["dashboard"])

active_connections: List[WebSocket] = []


async def broadcast_update(state):
    for connection in active_connections:
        try:
            dashboard_data = {
                'timestamp': state.timestamp.isoformat(),
                'environment': {
                    'temperature': state.sensor_data['environment'].get('temperature', 0),
                    'humidity': state.sensor_data['environment'].get('humidity', 0),
                    'co2': state.sensor_data['environment'].get('co2', 0),
                    'lux': state.sensor_data['environment'].get('lux', 0)
                },
                'occupancy': {
                    'person_count': state.occupancy_data.get('person_count', 0),
                    'activity_intensity': state.occupancy_data.get('activity_intensity', 0.0)
                },
                'control': {
                    'lighting': {
                        'level': state.control_state.lighting_level,
                        'status': state.control_state.lighting_status,
                        'power': state.control_state.lighting_power
                    },
                    'hvac': {
                        'target_temp': state.control_state.temperature_target,
                        'mode': state.control_state.hvac_mode,
                        'status': state.control_state.hvac_status,
                        'power': state.control_state.hvac_power
                    },
                    'ventilation': {
                        'level': state.control_state.ventilation_level,
                        'status': state.control_state.ventilation_status,
                        'power': state.control_state.ventilation_power
                    }
                },
                'energy': state.energy_data,
                'carbon': state.carbon_data
            }
            await connection.send_json(dashboard_data)
        except Exception:
            pass


@router.get("/status")
async def get_dashboard_status():
    try:
        data = await building_system.get_dashboard_data()
        return JSONResponse(content={"status": "success", "data": data})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/environment")
async def get_environment_data():
    try:
        data = await building_system.get_dashboard_data()
        return JSONResponse(content={
            "status": "success",
            "data": data.get('environment', {})
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/occupancy")
async def get_occupancy_data():
    try:
        data = await building_system.get_dashboard_data()
        return JSONResponse(content={
            "status": "success",
            "data": data.get('occupancy', {})
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/control")
async def get_control_status():
    try:
        data = await building_system.get_dashboard_data()
        return JSONResponse(content={
            "status": "success",
            "data": data.get('control', {})
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/energy")
async def get_energy_data():
    try:
        data = await building_system.get_dashboard_data()
        return JSONResponse(content={
            "status": "success",
            "data": data.get('energy', {})
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/carbon")
async def get_carbon_data():
    try:
        summary = await building_system.get_carbon_summary()
        return JSONResponse(content={
            "status": "success",
            "data": summary
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/timeseries")
async def get_time_series(
    period_minutes: float = Query(60.0, ge=1.0, le=1440.0),
    interval_seconds: float = Query(60.0, ge=1.0, le=3600.0)
):
    try:
        data = await building_system.get_time_series_data(
            period_minutes=period_minutes,
            interval_seconds=interval_seconds
        )
        return JSONResponse(content={
            "status": "success",
            "period_minutes": period_minutes,
            "interval_seconds": interval_seconds,
            "data": data
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/prediction")
async def get_prediction_data(
    horizon_seconds: float = Query(300.0, ge=60.0, le=3600.0)
):
    try:
        data = await building_system.get_dashboard_data()
        prediction = data.get('prediction', None)
        
        return JSONResponse(content={
            "status": "success",
            "horizon_seconds": horizon_seconds,
            "data": prediction
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/heatmap")
async def get_heatmap_data():
    try:
        data = await building_system.get_dashboard_data()
        return JSONResponse(content={
            "status": "success",
            "heatmap": data.get('infrared_heatmap', []),
            "people_positions": data.get('occupancy', {}).get('people_positions', [])
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/simulation/set")
async def set_simulation_state(
    people_count: int = Query(0, ge=0, le=20),
    activity_level: float = Query(0.0, ge=0.0, le=1.0)
):
    try:
        building_system.set_simulated_state(
            people_count=people_count,
            activity_level=activity_level
        )
        return JSONResponse(content={
            "status": "success",
            "message": f"Simulation state set: {people_count} people, activity={activity_level}"
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/control/override")
async def override_control(
    lighting_level: Optional[float] = Query(None, ge=0.0, le=1.0),
    lighting_status: Optional[bool] = Query(None),
    temperature_target: Optional[float] = Query(None, ge=16.0, le=32.0),
    hvac_mode: Optional[str] = Query(None),
    hvac_status: Optional[bool] = Query(None),
    ventilation_level: Optional[float] = Query(None, ge=0.0, le=1.0),
    ventilation_status: Optional[bool] = Query(None)
):
    try:
        result = await building_system.override_control(
            lighting_level=lighting_level,
            lighting_status=lighting_status,
            temperature_target=temperature_target,
            hvac_mode=hvac_mode,
            hvac_status=hvac_status,
            ventilation_level=ventilation_level,
            ventilation_status=ventilation_status
        )
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/control/reset")
async def reset_to_adaptive():
    try:
        result = await building_system.reset_to_adaptive()
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            try:
                message = json.loads(data)
                if message.get('type') == 'ping':
                    await websocket.send_json({'type': 'pong', 'timestamp': datetime.now().isoformat()})
            except json.JSONDecodeError:
                pass
    except WebSocketDisconnect:
        if websocket in active_connections:
            active_connections.remove(websocket)
    finally:
        if websocket in active_connections:
            active_connections.remove(websocket)


@router.get("/health")
async def health_check():
    return JSONResponse(content={
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "system_running": building_system.is_running(),
        "active_connections": len(active_connections)
    })
