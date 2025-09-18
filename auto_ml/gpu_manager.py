import torch
import psutil
import gc
import logging
import time
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass
from contextlib import contextmanager
import threading

@dataclass
class GPUMemoryInfo:
    """GPU memory information structure"""
    total: float
    used: float
    free: float
    utilization: float
    temperature: Optional[float] = None

@dataclass
class FallbackConfig:
    """Configuration for GPU/CPU fallback behavior"""
    gpu_memory_threshold: float = 0.85  # 85% memory usage triggers fallback
    cpu_memory_threshold: float = 0.90  # 90% system memory usage
    enable_dynamic_batching: bool = True
    min_batch_size: int = 32
    max_batch_size: int = 1024
    memory_check_interval: float = 1.0  # seconds
    enable_memory_profiling: bool = True
    auto_cleanup: bool = True

class GPUMemoryManager:
    """Advanced GPU/CPU fallback manager with intelligent memory monitoring"""
    
    def __init__(self, config: Optional[FallbackConfig] = None):
        self.config = config or FallbackConfig()
        self.logger = logging.getLogger(__name__)
        self._memory_history = []
        self._monitoring_active = False
        self._monitor_thread = None
        self._lock = threading.Lock()
        
        # Initialize device information
        self.cuda_available = torch.cuda.is_available()
        self.device_count = torch.cuda.device_count() if self.cuda_available else 0
        self.current_device = 0
        
        if self.cuda_available:
            self.logger.info(f"CUDA available with {self.device_count} device(s)")
            for i in range(self.device_count):
                props = torch.cuda.get_device_properties(i)
                self.logger.info(f"GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
        else:
            self.logger.info("CUDA not available, using CPU only")
    
    def get_gpu_memory_info(self, device_id: int = 0) -> Optional[GPUMemoryInfo]:
        """Get detailed GPU memory information"""
        if not self.cuda_available or device_id >= self.device_count:
            return None
        
        try:
            torch.cuda.set_device(device_id)
            total = torch.cuda.get_device_properties(device_id).total_memory
            allocated = torch.cuda.memory_allocated(device_id)
            cached = torch.cuda.memory_reserved(device_id)
            free = total - cached
            
            return GPUMemoryInfo(
                total=total / 1024**3,  # Convert to GB
                used=allocated / 1024**3,
                free=free / 1024**3,
                utilization=allocated / total,
                temperature=self._get_gpu_temperature(device_id)
            )
        except Exception as e:
            self.logger.warning(f"Failed to get GPU memory info: {e}")
            return None
    
    def _get_gpu_temperature(self, device_id: int) -> Optional[float]:
        """Get GPU temperature if available"""
        try:
            # This would require nvidia-ml-py package for real temperature monitoring
            # For now, return None as it's optional
            return None
        except:
            return None
    
    def get_system_memory_info(self) -> Dict[str, float]:
        """Get system memory information"""
        memory = psutil.virtual_memory()
        return {
            'total': memory.total / 1024**3,  # GB
            'used': memory.used / 1024**3,
            'free': memory.free / 1024**3,
            'utilization': memory.percent / 100.0
        }
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get comprehensive device information for debugging and monitoring"""
        info = {
            'cuda_available': self.cuda_available,
            'device_count': self.device_count,
            'current_device': self.current_device,
            'devices': []
        }
        
        if self.cuda_available:
            for device_id in range(self.device_count):
                props = torch.cuda.get_device_properties(device_id)
                gpu_info = self.get_gpu_memory_info(device_id)
                device_details = {
                    'device_id': device_id,
                    'name': props.name,
                    'total_memory_gb': props.total_memory / 1024**3,
                    'major': props.major,
                    'minor': props.minor,
                    'multi_processor_count': props.multi_processor_count,
                    'memory_info': gpu_info.__dict__ if gpu_info else None
                }
                info['devices'].append(device_details)
        
        # Add system memory info
        info['system_memory'] = self.get_system_memory_info()
        
        # Add configuration
        info['config'] = self.config.__dict__
        
        return info
        
    def should_use_gpu(self, required_memory_gb: float = 0) -> Tuple[bool, str]:
        """
        Determine if GPU should be used based on memory availability
        
        Returns:
            Tuple of (should_use_gpu, reason)
        """
        if not self.cuda_available:
            return False, "CUDA not available"
        
        # Check GPU memory
        gpu_info = self.get_gpu_memory_info(self.current_device)
        if gpu_info is None:
            return False, "Cannot get GPU memory info"
        
        # Check if GPU memory usage is below threshold
        if gpu_info.utilization > self.config.gpu_memory_threshold:
            return False, f"GPU memory usage ({gpu_info.utilization:.1%}) exceeds threshold ({self.config.gpu_memory_threshold:.1%})"
        
        # Check if required memory is available
        if required_memory_gb > 0 and gpu_info.free < required_memory_gb:
            return False, f"Insufficient GPU memory: need {required_memory_gb:.1f}GB, have {gpu_info.free:.1f}GB"
        
        # Check system memory as backup
        sys_info = self.get_system_memory_info()
        if sys_info['utilization'] > self.config.cpu_memory_threshold:
            return False, f"System memory usage ({sys_info['utilization']:.1%}) too high"
        
        return True, "GPU memory available"
    
    def get_optimal_device(self, required_memory_gb: float = 0) -> torch.device:
        """Get the optimal device (GPU or CPU) based on current conditions"""
        use_gpu, reason = self.should_use_gpu(required_memory_gb)
        
        if use_gpu:
            device = torch.device(f"cuda:{self.current_device}")
            self.logger.info(f"Using GPU device: {device} - {reason}")
        else:
            device = torch.device("cpu")
            self.logger.info(f"Using CPU device - {reason}")
        
        return device
    
    def clear_gpu_cache(self, device_id: Optional[int] = None):
        """Clear GPU cache to free memory"""
        if not self.cuda_available:
            return
        
        try:
            if device_id is not None:
                torch.cuda.set_device(device_id)
            
            # Clear cache
            torch.cuda.empty_cache()
            
            # Force garbage collection
            if self.config.auto_cleanup:
                gc.collect()
            
            self.logger.info("GPU cache cleared")
            
        except Exception as e:
            self.logger.warning(f"Failed to clear GPU cache: {e}")
    
    def optimize_batch_size(self, initial_batch_size: int, model_size_mb: float = 0) -> int:
        """Dynamically optimize batch size based on available memory"""
        if not self.config.enable_dynamic_batching:
            return initial_batch_size
        
        gpu_info = self.get_gpu_memory_info()
        if gpu_info is None:
            return max(self.config.min_batch_size, initial_batch_size // 2)
        
        # Estimate memory usage per sample (rough heuristic)
        memory_per_sample_mb = max(1.0, model_size_mb / 100)  # Rough estimate
        available_memory_mb = gpu_info.free * 1024
        
        # Calculate optimal batch size with safety margin
        safety_margin = 0.8  # Use 80% of available memory
        optimal_batch_size = int((available_memory_mb * safety_margin) / memory_per_sample_mb)
        
        # Clamp to configured limits
        optimal_batch_size = max(self.config.min_batch_size, 
                               min(self.config.max_batch_size, optimal_batch_size))
        
        if optimal_batch_size != initial_batch_size:
            self.logger.info(f"Optimized batch size: {initial_batch_size} -> {optimal_batch_size}")
        
        return optimal_batch_size
    
    @contextmanager
    def memory_monitor(self, operation_name: str = "operation"):
        """Context manager for monitoring memory usage during operations"""
        if not self.config.enable_memory_profiling:
            yield
            return
        
        # Record initial state
        initial_gpu = self.get_gpu_memory_info() if self.cuda_available else None
        initial_sys = self.get_system_memory_info()
        start_time = time.time()
        
        self.logger.info(f"Starting {operation_name}")
        if initial_gpu:
            self.logger.info(f"Initial GPU memory: {initial_gpu.used:.1f}GB used, {initial_gpu.free:.1f}GB free")
        self.logger.info(f"Initial system memory: {initial_sys['used']:.1f}GB used")
        
        try:
            yield
        finally:
            # Record final state
            final_gpu = self.get_gpu_memory_info() if self.cuda_available else None
            final_sys = self.get_system_memory_info()
            duration = time.time() - start_time
            
            self.logger.info(f"Completed {operation_name} in {duration:.2f}s")
            
            if initial_gpu and final_gpu:
                gpu_delta = final_gpu.used - initial_gpu.used
                self.logger.info(f"GPU memory change: {gpu_delta:+.1f}GB")
            
            sys_delta = final_sys['used'] - initial_sys['used']
            self.logger.info(f"System memory change: {sys_delta:+.1f}GB")
    
    def start_monitoring(self):
        """Start continuous memory monitoring in background thread"""
        if self._monitoring_active:
            return
        
        self._monitoring_active = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        self.logger.info("Started memory monitoring")
    
    def stop_monitoring(self):
        """Stop continuous memory monitoring"""
        self._monitoring_active = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        self.logger.info("Stopped memory monitoring")
    
    def _monitor_loop(self):
        """Background monitoring loop"""
        while self._monitoring_active:
            try:
                with self._lock:
                    timestamp = time.time()
                    gpu_info = self.get_gpu_memory_info() if self.cuda_available else None
                    sys_info = self.get_system_memory_info()
                    
                    # Store in history (keep last 100 entries)
                    self._memory_history.append({
                        'timestamp': timestamp,
                        'gpu': gpu_info,
                        'system': sys_info
                    })
                    
                    if len(self._memory_history) > 100:
                        self._memory_history.pop(0)
                    
                    # Check for memory pressure and auto-cleanup
                    if gpu_info and gpu_info.utilization > self.config.gpu_memory_threshold:
                        self.logger.warning(f"High GPU memory usage detected: {gpu_info.utilization:.1%}")
                        if self.config.auto_cleanup:
                            self.clear_gpu_cache()
                
                time.sleep(self.config.memory_check_interval)
                
            except Exception as e:
                self.logger.error(f"Error in memory monitoring: {e}")
                time.sleep(self.config.memory_check_interval)
    
    def get_memory_history(self) -> list:
        """Get memory usage history"""
        with self._lock:
            return self._memory_history.copy()
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get comprehensive memory statistics"""
        stats = {
            'cuda_available': self.cuda_available,
            'device_count': self.device_count,
            'current_device': self.current_device,
            'config': self.config.__dict__
        }
        
        if self.cuda_available:
            gpu_info = self.get_gpu_memory_info()
            if gpu_info:
                stats['gpu'] = gpu_info.__dict__
        
        stats['system'] = self.get_system_memory_info()
        
        # Add history statistics if available
        if self._memory_history:
            with self._lock:
                history = self._memory_history.copy()
            
            if history:
                gpu_utilizations = [h['gpu'].utilization for h in history if h['gpu']]
                sys_utilizations = [h['system']['utilization'] for h in history]
                
                if gpu_utilizations:
                    stats['gpu_utilization_avg'] = sum(gpu_utilizations) / len(gpu_utilizations)
                    stats['gpu_utilization_max'] = max(gpu_utilizations)
                
                stats['system_utilization_avg'] = sum(sys_utilizations) / len(sys_utilizations)
                stats['system_utilization_max'] = max(sys_utilizations)
        
        return stats

# Global instance for easy access
gpu_manager = GPUMemoryManager()

# Convenience functions for backward compatibility
def get_optimal_device(required_memory_gb: float = 0) -> torch.device:
    """Get optimal device based on memory availability"""
    return gpu_manager.get_optimal_device(required_memory_gb)

def should_use_gpu(required_memory_gb: float = 0) -> Tuple[bool, str]:
    """Check if GPU should be used"""
    return gpu_manager.should_use_gpu(required_memory_gb)

def clear_gpu_cache():
    """Clear GPU cache"""
    gpu_manager.clear_gpu_cache()

def get_memory_stats() -> Dict[str, Any]:
    """Get memory statistics"""
    return gpu_manager.get_memory_stats()

def get_device_info() -> Dict[str, Any]:
    """Get comprehensive device information for debugging and monitoring"""
    return gpu_manager.get_device_info()