from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import os
import logging
import sys

from app.config import settings
from app.database import init_db
from app.routers import dashboard
from app.routers.dashboard import (
    broadcast_update,
    initialize_services,
    shutdown_services
)
from app.data_manager import building_system
from app.utils.websocket_manager import get_ws_manager
from app.utils.broadcast_service import get_broadcast_service
from app.utils.security import get_security_manager, get_rate_limiter

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("Starting 灵动智碳 - 动态节能建筑系统")
    logger.info("=" * 60)
    
    logger.info("Step 1/5: Initializing database...")
    await init_db()
    logger.info("Database initialized successfully")
    
    logger.info("Step 2/5: Starting dashboard services...")
    await initialize_services()
    logger.info("Dashboard services started: WebSocket Manager, Broadcast Service, Security Manager")
    
    logger.info("Step 3/5: Starting building system...")
    if not building_system.is_running():
        await building_system.start()
        logger.info("Building system started with 100ms update interval")
    else:
        logger.info("Building system already running")
    
    logger.info("Step 4/5: Registering update callbacks...")
    building_system.add_update_callback(broadcast_update)
    logger.info("Broadcast callback registered")
    
    logger.info("=" * 60)
    logger.info("System startup complete!")
    logger.info(f"API endpoint: http://localhost:8000{settings.API_V1_STR}")
    logger.info(f"API docs: http://localhost:8000/docs")
    logger.info("=" * 60)
    
    yield
    
    logger.info("\n" + "=" * 60)
    logger.info("Shutting down system...")
    logger.info("=" * 60)
    
    logger.info("Step 1/3: Stopping dashboard services...")
    await shutdown_services()
    logger.info("Dashboard services stopped")
    
    logger.info("Step 2/3: Stopping building system...")
    if building_system.is_running():
        await building_system.stop()
        logger.info("Building system stopped")
    
    logger.info("Step 3/3: Cleanup complete")
    logger.info("=" * 60)
    logger.info("System shutdown complete")
    logger.info("=" * 60)


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="灵动智碳 - 动态节能建筑系统 API",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(dashboard.router, prefix=settings.API_V1_STR)

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def root():
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "api_docs": "/docs",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": __import__('datetime').datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
