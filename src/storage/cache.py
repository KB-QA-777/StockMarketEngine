"""
Caching layer for market data
"""

import json
import pickle
from typing import Any, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class CacheManager:
    """In-memory cache manager with TTL support"""

    def __init__(self, default_ttl: int = 300):
        """
        Initialize cache manager

        Args:
            default_ttl: Default time-to-live in seconds
        """
        self.default_ttl = default_ttl
        self._cache = {}

    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/expired
        """
        if key not in self._cache:
            return None

        entry = self._cache[key]
        expiry = entry['expiry']

        # Check if expired
        if expiry and datetime.now() > expiry:
            del self._cache[key]
            return None

        return entry['value']

    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """
        Set value in cache

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds (None for no expiry)
        """
        if ttl is None:
            ttl = self.default_ttl

        expiry = datetime.now() + timedelta(seconds=ttl) if ttl > 0 else None

        self._cache[key] = {
            'value': value,
            'expiry': expiry,
            'created': datetime.now()
        }

    def delete(self, key: str) -> bool:
        """
        Delete value from cache

        Args:
            key: Cache key

        Returns:
            True if deleted, False if not found
        """
        if key in self._cache:
            del self._cache[key]
            return True
        return False

    def clear(self):
        """Clear all cache entries"""
        self._cache.clear()

    def cleanup_expired(self) -> int:
        """
        Remove expired entries

        Returns:
            Number of entries removed
        """
        now = datetime.now()
        expired_keys = [
            key for key, entry in self._cache.items()
            if entry['expiry'] and now > entry['expiry']
        ]

        for key in expired_keys:
            del self._cache[key]

        return len(expired_keys)

    def stats(self) -> dict:
        """
        Get cache statistics

        Returns:
            Dictionary with cache stats
        """
        now = datetime.now()
        expired = sum(
            1 for entry in self._cache.values()
            if entry['expiry'] and now > entry['expiry']
        )

        return {
            'total_entries': len(self._cache),
            'expired_entries': expired,
            'active_entries': len(self._cache) - expired,
        }


class RedisCacheManager:
    """Redis-based cache manager (requires redis-py)"""

    def __init__(self, host: str = 'localhost', port: int = 6379, db: int = 0,
                 password: Optional[str] = None, default_ttl: int = 300):
        """
        Initialize Redis cache manager

        Args:
            host: Redis host
            port: Redis port
            db: Redis database number
            password: Redis password
            default_ttl: Default TTL in seconds
        """
        try:
            import redis
            self.redis = redis.Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=False
            )
            self.default_ttl = default_ttl
            self._test_connection()

        except ImportError:
            logger.error("redis-py not installed. Install with: pip install redis")
            raise
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {str(e)}")
            raise

    def _test_connection(self):
        """Test Redis connection"""
        try:
            self.redis.ping()
        except Exception as e:
            raise ConnectionError(f"Cannot connect to Redis: {str(e)}")

    def get(self, key: str) -> Optional[Any]:
        """
        Get value from Redis cache

        Args:
            key: Cache key

        Returns:
            Cached value or None
        """
        try:
            value = self.redis.get(key)
            if value is None:
                return None
            return pickle.loads(value)

        except Exception as e:
            logger.error(f"Error getting from cache: {str(e)}")
            return None

    def set(self, key: str, value: Any, ttl: Optional[int] = None):
        """
        Set value in Redis cache

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds
        """
        if ttl is None:
            ttl = self.default_ttl

        try:
            serialized = pickle.dumps(value)
            if ttl > 0:
                self.redis.setex(key, ttl, serialized)
            else:
                self.redis.set(key, serialized)

        except Exception as e:
            logger.error(f"Error setting cache: {str(e)}")

    def delete(self, key: str) -> bool:
        """
        Delete value from cache

        Args:
            key: Cache key

        Returns:
            True if deleted
        """
        try:
            return self.redis.delete(key) > 0
        except Exception as e:
            logger.error(f"Error deleting from cache: {str(e)}")
            return False

    def clear(self):
        """Clear all cache entries"""
        try:
            self.redis.flushdb()
        except Exception as e:
            logger.error(f"Error clearing cache: {str(e)}")

    def stats(self) -> dict:
        """Get Redis cache statistics"""
        try:
            info = self.redis.info()
            return {
                'total_keys': self.redis.dbsize(),
                'used_memory': info.get('used_memory_human'),
                'connected_clients': info.get('connected_clients'),
            }
        except Exception as e:
            logger.error(f"Error getting cache stats: {str(e)}")
            return {}
