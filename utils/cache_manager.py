"""Caching system for HR chatbot to reduce token usage and latency."""

import hashlib
import json
import time
from typing import Optional, Dict, Any
from pathlib import Path
from datetime import datetime, timedelta
import pickle


class ResponseCache:
    """Cache manager for storing and retrieving chatbot responses."""
    
    def __init__(
        self,
        cache_dir: str = "cache",
        ttl_seconds: int = 86400,  # 24 hours default
        max_cache_size_mb: int = 100,
        enable_semantic_matching: bool = True,
        similarity_threshold: float = 0.95
    ):
        """Initialize cache manager.
        
        Args:
            cache_dir: Directory to store cache files
            ttl_seconds: Time-to-live for cache entries in seconds
            max_cache_size_mb: Maximum cache size in megabytes
            enable_semantic_matching: Enable fuzzy matching for similar queries
            similarity_threshold: Minimum similarity score for cache hit (0-1)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self.max_cache_size_mb = max_cache_size_mb
        self.enable_semantic_matching = enable_semantic_matching
        self.similarity_threshold = similarity_threshold
        
        # In-memory cache for fast access
        self.memory_cache: Dict[str, Dict[str, Any]] = {}
        
        # Cache statistics
        self.stats = {
            "hits": 0,
            "misses": 0,
            "saves": 0,
            "evictions": 0
        }
        
        # Load existing cache from disk
        self._load_cache_from_disk()
    
    def _generate_cache_key(self, query: str, context: Optional[Dict] = None) -> str:
        """Generate a unique cache key for a query.
        
        Args:
            query: The user's query
            context: Optional context (user_id, session_id, etc.)
            
        Returns:
            Cache key (hash)
        """
        # Normalize query
        normalized_query = query.lower().strip()
        
        # Include context in key if provided
        if context:
            cache_input = f"{normalized_query}|{json.dumps(context, sort_keys=True)}"
        else:
            cache_input = normalized_query
        
        # Generate hash
        return hashlib.sha256(cache_input.encode()).hexdigest()
    
    def _calculate_similarity(self, query1: str, query2: str) -> float:
        """Calculate similarity between two queries using simple token overlap.
        
        Args:
            query1: First query
            query2: Second query
            
        Returns:
            Similarity score (0-1)
        """
        # Simple token-based similarity (can be enhanced with embeddings)
        tokens1 = set(query1.lower().split())
        tokens2 = set(query2.lower().split())
        
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def get(self, query: str, context: Optional[Dict] = None) -> Optional[Dict[str, Any]]:
        """Retrieve cached response for a query.
        
        Args:
            query: The user's query
            context: Optional context
            
        Returns:
            Cached response dict or None if not found
        """
        # Try exact match first
        cache_key = self._generate_cache_key(query, context)
        
        if cache_key in self.memory_cache:
            entry = self.memory_cache[cache_key]
            
            # Check if entry is expired
            if self._is_expired(entry):
                self._evict(cache_key)
                self.stats["misses"] += 1
                return None
            
            # Cache hit
            self.stats["hits"] += 1
            entry["last_accessed"] = time.time()
            entry["access_count"] += 1
            
            print(f"✅ Cache HIT (exact match) - Saved tokens and latency!")
            return entry["response"]
        
        # Try semantic matching if enabled
        if self.enable_semantic_matching:
            best_match = None
            best_similarity = 0.0
            
            for key, entry in self.memory_cache.items():
                if self._is_expired(entry):
                    continue
                
                similarity = self._calculate_similarity(query, entry["query"])
                
                if similarity > best_similarity and similarity >= self.similarity_threshold:
                    best_similarity = similarity
                    best_match = entry
            
            if best_match:
                self.stats["hits"] += 1
                best_match["last_accessed"] = time.time()
                best_match["access_count"] += 1
                
                print(f"✅ Cache HIT (semantic match: {best_similarity:.2%}) - Saved tokens and latency!")
                return best_match["response"]
        
        # Cache miss
        self.stats["misses"] += 1
        return None
    
    def set(
        self,
        query: str,
        response: Dict[str, Any],
        context: Optional[Dict] = None,
        metadata: Optional[Dict] = None
    ):
        """Store a response in cache.
        
        Args:
            query: The user's query
            response: The response to cache
            context: Optional context
            metadata: Optional metadata (tokens used, latency, etc.)
        """
        cache_key = self._generate_cache_key(query, context)
        
        entry = {
            "query": query,
            "response": response,
            "context": context,
            "metadata": metadata or {},
            "created_at": time.time(),
            "last_accessed": time.time(),
            "access_count": 0
        }
        
        self.memory_cache[cache_key] = entry
        self.stats["saves"] += 1
        
        # Check cache size and evict if necessary
        self._check_and_evict()
        
        # Persist to disk periodically
        if self.stats["saves"] % 10 == 0:
            self._save_cache_to_disk()
    
    def _is_expired(self, entry: Dict) -> bool:
        """Check if a cache entry is expired.
        
        Args:
            entry: Cache entry
            
        Returns:
            True if expired
        """
        age = time.time() - entry["created_at"]
        return age > self.ttl_seconds
    
    def _evict(self, cache_key: str):
        """Evict a cache entry.
        
        Args:
            cache_key: Key to evict
        """
        if cache_key in self.memory_cache:
            del self.memory_cache[cache_key]
            self.stats["evictions"] += 1
    
    def _check_and_evict(self):
        """Check cache size and evict entries if necessary."""
        # Calculate current cache size
        cache_size_bytes = len(pickle.dumps(self.memory_cache))
        cache_size_mb = cache_size_bytes / (1024 * 1024)
        
        if cache_size_mb > self.max_cache_size_mb:
            # Evict least recently used entries
            sorted_entries = sorted(
                self.memory_cache.items(),
                key=lambda x: x[1]["last_accessed"]
            )
            
            # Remove oldest 20% of entries
            num_to_remove = max(1, len(sorted_entries) // 5)
            for key, _ in sorted_entries[:num_to_remove]:
                self._evict(key)
            
            print(f"⚠️  Cache size exceeded {self.max_cache_size_mb}MB. Evicted {num_to_remove} entries.")
    
    def _save_cache_to_disk(self):
        """Persist cache to disk."""
        cache_file = self.cache_dir / "response_cache.pkl"
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(self.memory_cache, f)
        except Exception as e:
            print(f"⚠️  Failed to save cache to disk: {e}")
    
    def _load_cache_from_disk(self):
        """Load cache from disk."""
        cache_file = self.cache_dir / "response_cache.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    self.memory_cache = pickle.load(f)
                
                # Clean expired entries
                expired_keys = [
                    key for key, entry in self.memory_cache.items()
                    if self._is_expired(entry)
                ]
                for key in expired_keys:
                    self._evict(key)
                
                print(f"✅ Loaded {len(self.memory_cache)} entries from cache")
            except Exception as e:
                print(f"⚠️  Failed to load cache from disk: {e}")
                self.memory_cache = {}
    
    def clear(self):
        """Clear all cache entries."""
        self.memory_cache.clear()
        self.stats = {
            "hits": 0,
            "misses": 0,
            "saves": 0,
            "evictions": 0
        }
        print("✅ Cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        total_requests = self.stats["hits"] + self.stats["misses"]
        hit_rate = (self.stats["hits"] / total_requests * 100) if total_requests > 0 else 0
        
        return {
            **self.stats,
            "total_requests": total_requests,
            "hit_rate_percent": round(hit_rate, 2),
            "cache_size": len(self.memory_cache)
        }
    
    def print_stats(self):
        """Print cache statistics."""
        stats = self.get_stats()
        print("\n" + "="*60)
        print("📊 CACHE STATISTICS")
        print("="*60)
        print(f"Total Requests:    {stats['total_requests']}")
        print(f"Cache Hits:        {stats['hits']}")
        print(f"Cache Misses:      {stats['misses']}")
        print(f"Hit Rate:          {stats['hit_rate_percent']}%")
        print(f"Cache Size:        {stats['cache_size']} entries")
        print(f"Saves:             {stats['saves']}")
        print(f"Evictions:         {stats['evictions']}")
        print("="*60 + "\n")


# Global cache instance
response_cache = ResponseCache(
    cache_dir="cache",
    ttl_seconds=86400,  # 24 hours
    max_cache_size_mb=100,
    enable_semantic_matching=True,
    similarity_threshold=0.95
)


def get_cached_response(query: str, context: Optional[Dict] = None) -> Optional[Dict]:
    """Convenience function to get cached response.
    
    Args:
        query: User's query
        context: Optional context
        
    Returns:
        Cached response or None
    """
    return response_cache.get(query, context)


def cache_response(
    query: str,
    response: Dict[str, Any],
    context: Optional[Dict] = None,
    metadata: Optional[Dict] = None
):
    """Convenience function to cache a response.
    
    Args:
        query: User's query
        response: Response to cache
        context: Optional context
        metadata: Optional metadata
    """
    response_cache.set(query, response, context, metadata)


def get_cache_stats() -> Dict[str, Any]:
    """Get cache statistics.
    
    Returns:
        Cache statistics dictionary
    """
    return response_cache.get_stats()


def print_cache_stats():
    """Print cache statistics."""
    response_cache.print_stats()
