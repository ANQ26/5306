from typing import Dict, Any, List, Optional, Callable, Awaitable
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import asyncio
import logging
import secrets
import hashlib
import time
from enum import Enum
from collections import defaultdict
from functools import wraps

from fastapi import Request, HTTPException, status, Depends
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel

from ..config import settings

logger = logging.getLogger(__name__)


class SecurityLevel(Enum):
    PUBLIC = "public"
    API_KEY = "api_key"
    JWT = "jwt"
    ADMIN = "admin"


class RateLimitTier(Enum):
    FREE = "free"
    BASIC = "basic"
    PRO = "pro"
    ENTERPRISE = "enterprise"


@dataclass
class RateLimitConfig:
    tier: RateLimitTier
    requests_per_second: float
    requests_per_minute: int
    requests_per_hour: int
    burst_limit: int


RATE_LIMIT_CONFIGS = {
    RateLimitTier.FREE: RateLimitConfig(
        tier=RateLimitTier.FREE,
        requests_per_second=1.0,
        requests_per_minute=30,
        requests_per_hour=1000,
        burst_limit=5
    ),
    RateLimitTier.BASIC: RateLimitConfig(
        tier=RateLimitTier.BASIC,
        requests_per_second=5.0,
        requests_per_minute=100,
        requests_per_hour=5000,
        burst_limit=20
    ),
    RateLimitTier.PRO: RateLimitConfig(
        tier=RateLimitTier.PRO,
        requests_per_second=20.0,
        requests_per_minute=500,
        requests_per_hour=20000,
        burst_limit=100
    ),
    RateLimitTier.ENTERPRISE: RateLimitConfig(
        tier=RateLimitTier.ENTERPRISE,
        requests_per_second=100.0,
        requests_per_minute=2000,
        requests_per_hour=100000,
        burst_limit=500
    ),
}


@dataclass
class APIKey:
    key: str
    name: str
    tier: RateLimitTier
    is_active: bool
    created_at: datetime
    last_used_at: Optional[datetime] = None
    permissions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenBucket:
    capacity: float
    tokens: float
    refill_rate: float
    last_refill: float
    request_timestamps: List[float] = field(default_factory=list)


class APIKeyValidator:
    def __init__(self):
        self._api_keys: Dict[str, APIKey] = {}
        self._key_hashes: Dict[str, str] = {}
        
        self._default_key = APIKey(
            key=settings.SECRET_KEY[:32] if hasattr(settings, 'SECRET_KEY') else secrets.token_hex(16),
            name="default-api-key",
            tier=RateLimitTier.PRO,
            is_active=True,
            created_at=datetime.now(),
            permissions=["read", "write", "control"]
        )
        self._add_key(self._default_key)
        
        logger.info(f"APIKeyValidator initialized. Default key: {self._default_key.key[:8]}...")

    def _hash_key(self, key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def _add_key(self, api_key: APIKey):
        key_hash = self._hash_key(api_key.key)
        self._api_keys[key_hash] = api_key
        self._key_hashes[api_key.key] = key_hash

    def validate_key(self, key: str) -> Optional[APIKey]:
        if not key:
            return None
        
        key_hash = self._hash_key(key)
        api_key = self._api_keys.get(key_hash)
        
        if api_key and api_key.is_active:
            api_key.last_used_at = datetime.now()
            return api_key
        
        return None

    def create_key(
        self,
        name: str,
        tier: RateLimitTier = RateLimitTier.BASIC,
        permissions: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        new_key = secrets.token_hex(32)
        
        api_key = APIKey(
            key=new_key,
            name=name,
            tier=tier,
            is_active=True,
            created_at=datetime.now(),
            permissions=permissions or ["read"],
            metadata=metadata or {}
        )
        
        self._add_key(api_key)
        logger.info(f"Created new API key: {name} (tier: {tier.value})")
        
        return new_key

    def revoke_key(self, key: str) -> bool:
        key_hash = self._hash_key(key)
        if key_hash in self._api_keys:
            self._api_keys[key_hash].is_active = False
            logger.info(f"Revoked API key: {self._api_keys[key_hash].name}")
            return True
        return False

    def get_key_info(self, key: str) -> Optional[Dict[str, Any]]:
        api_key = self.validate_key(key)
        if api_key:
            return {
                'name': api_key.name,
                'tier': api_key.tier.value,
                'permissions': api_key.permissions,
                'created_at': api_key.created_at.isoformat(),
                'last_used_at': api_key.last_used_at.isoformat() if api_key.last_used_at else None
            }
        return None

    def has_permission(self, key: str, permission: str) -> bool:
        api_key = self.validate_key(key)
        if api_key:
            return permission in api_key.permissions or "admin" in api_key.permissions
        return False


class RateLimiter:
    def __init__(self, clean_interval: float = 60.0):
        self._buckets: Dict[str, TokenBucket] = {}
        self._minute_requests: Dict[str, List[float]] = defaultdict(list)
        self._hourly_requests: Dict[str, List[float]] = defaultdict(list)
        self._clean_interval = clean_interval
        self._clean_task: Optional[asyncio.Task] = None
        self._is_running = False
        
        self._stats = {
            'total_requests': 0,
            'allowed_requests': 0,
            'blocked_requests': 0,
            'start_time': datetime.now()
        }

    async def start(self):
        if self._is_running:
            return
        
        self._is_running = True
        self._clean_task = asyncio.create_task(self._cleanup_loop())
        logger.info("RateLimiter started")

    async def stop(self):
        self._is_running = False
        if self._clean_task:
            self._clean_task.cancel()
            try:
                await self._clean_task
            except asyncio.CancelledError:
                pass
        logger.info("RateLimiter stopped")

    def _get_or_create_bucket(
        self,
        identifier: str,
        config: RateLimitConfig
    ) -> TokenBucket:
        if identifier not in self._buckets:
            self._buckets[identifier] = TokenBucket(
                capacity=config.burst_limit,
                tokens=config.burst_limit,
                refill_rate=config.requests_per_second,
                last_refill=time.time()
            )
        return self._buckets[identifier]

    def _refill_bucket(self, bucket: TokenBucket):
        now = time.time()
        time_passed = now - bucket.last_refill
        new_tokens = time_passed * bucket.refill_rate
        bucket.tokens = min(bucket.capacity, bucket.tokens + new_tokens)
        bucket.last_refill = now

    def check_rate_limit(
        self,
        identifier: str,
        config: RateLimitConfig,
        consume: bool = True
    ) -> Dict[str, Any]:
        now = time.time()
        self._stats['total_requests'] += 1
        
        bucket = self._get_or_create_bucket(identifier, config)
        self._refill_bucket(bucket)
        
        minute_ago = now - 60
        self._minute_requests[identifier] = [
            t for t in self._minute_requests[identifier] if t > minute_ago
        ]
        
        hour_ago = now - 3600
        self._hourly_requests[identifier] = [
            t for t in self._hourly_requests[identifier] if t > hour_ago
        ]
        
        minute_count = len(self._minute_requests[identifier])
        hourly_count = len(self._hourly_requests[identifier])
        
        retry_after = 0
        is_allowed = True
        reason = "allowed"
        
        if bucket.tokens < 1:
            is_allowed = False
            reason = "burst_limit_exceeded"
            retry_after = int((1 - bucket.tokens) / bucket.refill_rate) + 1
        
        if minute_count >= config.requests_per_minute:
            is_allowed = False
            reason = "minute_limit_exceeded"
            oldest_in_minute = min(self._minute_requests[identifier])
            retry_after = int(60 - (now - oldest_in_minute)) + 1
        
        if hourly_count >= config.requests_per_hour:
            is_allowed = False
            reason = "hourly_limit_exceeded"
            oldest_in_hour = min(self._hourly_requests[identifier])
            retry_after = int(3600 - (now - oldest_in_hour)) + 1
        
        if is_allowed and consume:
            bucket.tokens -= 1
            self._minute_requests[identifier].append(now)
            self._hourly_requests[identifier].append(now)
            self._stats['allowed_requests'] += 1
        elif not is_allowed:
            self._stats['blocked_requests'] += 1
        
        remaining_tokens = int(bucket.tokens)
        remaining_minute = config.requests_per_minute - minute_count - (1 if consume and is_allowed else 0)
        remaining_hourly = config.requests_per_hour - hourly_count - (1 if consume and is_allowed else 0)
        
        return {
            'allowed': is_allowed,
            'reason': reason,
            'retry_after': max(0, retry_after),
            'rate_limit': {
                'requests_per_second': config.requests_per_second,
                'requests_per_minute': config.requests_per_minute,
                'requests_per_hour': config.requests_per_hour,
                'burst_limit': config.burst_limit
            },
            'remaining': {
                'burst': remaining_tokens,
                'minute': max(0, remaining_minute),
                'hourly': max(0, remaining_hourly)
            },
            'reset': {
                'burst': 1.0 / config.requests_per_second,
                'minute': 60,
                'hourly': 3600
            }
        }

    async def _cleanup_loop(self):
        while self._is_running:
            try:
                await asyncio.sleep(self._clean_interval)
                await self._cleanup()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in rate limiter cleanup: {e}")

    async def _cleanup(self):
        now = time.time()
        hour_ago = now - 3600
        
        identifiers_to_remove = []
        for identifier, timestamps in self._hourly_requests.items():
            recent = [t for t in timestamps if t > hour_ago]
            if not recent:
                identifiers_to_remove.append(identifier)
            else:
                self._hourly_requests[identifier] = recent
        
        for identifier in identifiers_to_remove:
            del self._hourly_requests[identifier]
            if identifier in self._minute_requests:
                del self._minute_requests[identifier]
            if identifier in self._buckets:
                del self._buckets[identifier]
        
        if identifiers_to_remove:
            logger.debug(f"Cleaned up {len(identifiers_to_remove)} rate limit entries")

    def get_stats(self) -> Dict[str, Any]:
        return {
            **self._stats,
            'uptime_seconds': int((datetime.now() - self._stats['start_time']).total_seconds()),
            'active_identifiers': len(self._buckets),
            'allow_rate': (
                self._stats['allowed_requests'] / self._stats['total_requests'] * 100
                if self._stats['total_requests'] > 0 else 0
            ),
            'block_rate': (
                self._stats['blocked_requests'] / self._stats['total_requests'] * 100
                if self._stats['total_requests'] > 0 else 0
            )
        }


class SecurityManager:
    def __init__(
        self,
        api_key_validator: Optional[APIKeyValidator] = None,
        rate_limiter: Optional[RateLimiter] = None
    ):
        self._api_key_validator = api_key_validator or APIKeyValidator()
        self._rate_limiter = rate_limiter or RateLimiter()
        
        self._security_header = APIKeyHeader(name="X-API-Key", auto_error=False)
        self._bearer_header = HTTPBearer(auto_error=False)

    async def start(self):
        await self._rate_limiter.start()
        logger.info("SecurityManager started")

    async def stop(self):
        await self._rate_limiter.stop()
        logger.info("SecurityManager stopped")

    async def authenticate_request(
        self,
        request: Request,
        required_level: SecurityLevel = SecurityLevel.API_KEY
    ) -> Dict[str, Any]:
        if required_level == SecurityLevel.PUBLIC:
            return {'authenticated': False, 'level': 'public'}
        
        api_key = request.headers.get("X-API-Key")
        
        auth_result = {'authenticated': False, 'level': None}
        
        if api_key:
            key_info = self._api_key_validator.validate_key(api_key)
            if key_info:
                auth_result = {
                    'authenticated': True,
                    'level': 'api_key',
                    'api_key': key_info,
                    'permissions': key_info.permissions,
                    'tier': key_info.tier
                }
        
        if required_level == SecurityLevel.API_KEY and not auth_result['authenticated']:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key. Provide X-API-Key header."
            )
        
        return auth_result

    async def check_rate_limit(
        self,
        request: Request,
        tier: Optional[RateLimitTier] = None
    ) -> Dict[str, Any]:
        client_ip = self._get_client_ip(request)
        
        if tier is None:
            tier = RateLimitTier.BASIC
        
        config = RATE_LIMIT_CONFIGS[tier]
        identifier = f"ip:{client_ip}"
        
        result = self._rate_limiter.check_rate_limit(identifier, config)
        
        if not result['allowed']:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    'error': 'rate_limit_exceeded',
                    'reason': result['reason'],
                    'retry_after': result['retry_after'],
                    'rate_limit': result['rate_limit']
                }
            )
        
        return result

    def _get_client_ip(self, request: Request) -> str:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        
        real_ip = request.headers.get("X-Real-IP")
        if real_ip:
            return real_ip
        
        client = request.client
        if client:
            return client.host
        
        return "unknown"

    def get_api_key_validator(self) -> APIKeyValidator:
        return self._api_key_validator

    def get_rate_limiter(self) -> RateLimiter:
        return self._rate_limiter


_security_manager_instance: Optional[SecurityManager] = None
_rate_limiter_instance: Optional[RateLimiter] = None


def get_security_manager() -> SecurityManager:
    global _security_manager_instance
    if _security_manager_instance is None:
        _security_manager_instance = SecurityManager()
    return _security_manager_instance


def get_rate_limiter() -> RateLimiter:
    global _rate_limiter_instance
    if _rate_limiter_instance is None:
        _rate_limiter_instance = RateLimiter()
    return _rate_limiter_instance
