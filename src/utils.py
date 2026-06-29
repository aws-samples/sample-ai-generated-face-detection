"""Utility functions for the pipeline"""

import uuid
import time
import hashlib
from typing import Dict, Optional, Callable, Any
from datetime import datetime, timedelta
from functools import wraps
from src.logger import get_logger

logger = get_logger(__name__)


class RequestTracer:
    """Generate and propagate request IDs"""

    @staticmethod
    def generate_request_id() -> str:
        """Generate a unique request ID (UUID v4)"""
        return str(uuid.uuid4())

    @staticmethod
    def get_request_id_from_headers(headers: Optional[Dict]) -> str:
        """Extract request ID from headers or generate new one"""
        if headers and "X-Request-ID" in headers:
            return headers["X-Request-ID"]
        return RequestTracer.generate_request_id()


class RateLimiter:
    """Rate limiting implementation"""

    def __init__(self):
        self.quota_usage: Dict[str, Dict[str, int]] = {}
        self.quota_reset_time: Dict[str, datetime] = {}

    def check_rate_limit(self, service: str, tenant_id: str, limit: int, window_seconds: int = 60) -> bool:
        """Check if request is within rate limit"""
        key = f"{service}:{tenant_id}"

        # Initialize quota if not exists
        if key not in self.quota_usage:
            self.quota_usage[key] = {"count": 0, "window_start": time.time()}
            self.quota_reset_time[key] = datetime.utcnow() + timedelta(seconds=window_seconds)

        # Check if window has expired
        current_time = time.time()
        window_start = self.quota_usage[key]["window_start"]

        if current_time - window_start > window_seconds:
            # Reset quota
            self.quota_usage[key] = {"count": 1, "window_start": current_time}
            self.quota_reset_time[key] = datetime.utcnow() + timedelta(seconds=window_seconds)
            return True

        # Check if limit exceeded
        if self.quota_usage[key]["count"] >= limit:
            return False

        # Increment count
        self.quota_usage[key]["count"] += 1
        return True

    def get_retry_after(self, service: str, tenant_id: str) -> int:
        """Get retry-after seconds"""
        key = f"{service}:{tenant_id}"
        if key in self.quota_reset_time:
            retry_after = (self.quota_reset_time[key] - datetime.utcnow()).total_seconds()
            return max(1, int(retry_after))
        return 60


class CircuitBreaker:
    """Circuit breaker pattern for failing services"""

    def __init__(self, failure_threshold: int = 5, timeout_seconds: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout_seconds = timeout_seconds
        self.failure_count: Dict[str, int] = {}
        self.last_failure_time: Dict[str, datetime] = {}
        self.circuit_open: Dict[str, bool] = {}

    def record_success(self, service: str) -> None:
        """Record successful call"""
        self.failure_count[service] = 0
        self.circuit_open[service] = False

    def record_failure(self, service: str) -> None:
        """Record failed call"""
        self.failure_count[service] = self.failure_count.get(service, 0) + 1
        self.last_failure_time[service] = datetime.utcnow()

        if self.failure_count[service] >= self.failure_threshold:
            self.circuit_open[service] = True
            logger.warning(f"Circuit breaker opened for service: {service}")

    def is_open(self, service: str) -> bool:
        """Check if circuit is open"""
        if not self.circuit_open.get(service, False):
            return False

        # Check if timeout has expired
        if service in self.last_failure_time:
            elapsed = (datetime.utcnow() - self.last_failure_time[service]).total_seconds()
            if elapsed > self.timeout_seconds:
                self.circuit_open[service] = False
                self.failure_count[service] = 0
                logger.info(f"Circuit breaker closed for service: {service}")
                return False

        return True


def retry_with_backoff(max_retries: int = 3, base_delay: int = 1, max_delay: int = 8):
    """Decorator for retry logic with exponential backoff"""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries:
                        # Calculate exponential backoff delay
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logger.warning(
                            f"Attempt {attempt + 1} failed for {func.__name__}, retrying in {delay}s: {str(e)}"
                        )
                        time.sleep(delay)
                    else:
                        logger.error(f"All {max_retries + 1} attempts failed for {func.__name__}")

            raise last_exception

        return wrapper

    return decorator


def hash_prompt(prompt: str) -> str:
    """Generate hash of prompt for logging (without storing actual prompt)"""
    return hashlib.sha256(prompt.encode()).hexdigest()[:16]


def calculate_ttl(days: int) -> int:
    """Calculate TTL timestamp for DynamoDB.

    ``datetime.utcnow().timestamp()`` treats the naive object as local time
    and offsets by the local tz, which is wrong for UTC-based TTLs. Use a
    timezone-aware UTC datetime instead.
    """
    from datetime import timezone

    expiration_time = datetime.now(timezone.utc) + timedelta(days=days)
    return int(expiration_time.timestamp())


def format_s3_key(image_id: str, timestamp: datetime) -> str:
    """Format S3 object key"""
    year = timestamp.strftime("%Y")
    month = timestamp.strftime("%m")
    day = timestamp.strftime("%d")
    return f"generated/{year}/{month}/{day}/{image_id}.png"


def validate_image_format(image_format: str, supported_formats: list) -> bool:
    """Validate image format"""
    return image_format.upper() in [fmt.upper() for fmt in supported_formats]


def validate_image_size(size_bytes: int, max_size_mb: int) -> bool:
    """Validate image size"""
    max_size_bytes = max_size_mb * 1024 * 1024
    return size_bytes <= max_size_bytes


def validate_image_dimensions(width: int, height: int, max_dimensions: int) -> bool:
    """Validate image dimensions"""
    return width <= max_dimensions and height <= max_dimensions
