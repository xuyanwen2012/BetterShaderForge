"""
GPU profile detection for ShaderForge.

Probes the Vulkan device via the harness binary (--probe flag) or falls
back to vulkaninfo parsing. Stores the result in gpu_profile.json so
all agent prompts get accurate hardware constraints.
"""

import json
import subprocess
import shutil
from pathlib import Path


def detect_gpu_profile(harness_binary: str | None = None) -> dict:
    """Detect GPU capabilities. Tries harness --probe first, then vulkaninfo."""

    profile = {
        "device_name": "unknown",
        "vendor": "unknown",
        "driver_version": "unknown",
        "api_version": "1.2",
        "vram_mb": 0,
        "compute": {
            "max_workgroup_size": [1024, 1024, 64],
            "max_workgroup_invocations": 1024,
            "max_shared_memory_bytes": 49152,
            "subgroup_size": 32,
            "subgroup_supported_operations": [],
        },
        "timestamp_period_ns": 1.0,
        "supported_extensions": [],
        "peak_theoretical_gflops": None,  # user can fill this in
    }

    # Strategy 1: harness --probe (preferred — you control the output format)
    if harness_binary and Path(harness_binary).exists():
        try:
            result = subprocess.run(
                [harness_binary, "--probe"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                probed = json.loads(result.stdout)
                profile.update(probed)
                return profile
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            pass

    # Strategy 2: parse vulkaninfo --json (fallback)
    vulkaninfo = shutil.which("vulkaninfo")
    if vulkaninfo:
        try:
            result = subprocess.run(
                [vulkaninfo, "--json"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode == 0:
                info = json.loads(result.stdout)
                props = info.get("VkPhysicalDeviceProperties", {})
                limits = props.get("limits", {})

                profile["device_name"] = props.get("deviceName", "unknown")
                profile["vendor"] = _vendor_name(props.get("vendorID", 0))
                profile["driver_version"] = str(props.get("driverVersion", ""))
                profile["api_version"] = props.get("apiVersion", "1.2")

                profile["compute"]["max_workgroup_size"] = limits.get(
                    "maxComputeWorkGroupSize", [1024, 1024, 64]
                )
                profile["compute"]["max_workgroup_invocations"] = limits.get(
                    "maxComputeWorkGroupInvocations", 1024
                )
                profile["compute"]["max_shared_memory_bytes"] = limits.get(
                    "maxComputeSharedMemorySize", 49152
                )
                profile["timestamp_period_ns"] = limits.get("timestampPeriod", 1.0)

                # Memory heaps — find device-local heap
                mem = info.get("VkPhysicalDeviceMemoryProperties", {})
                heaps = mem.get("memoryHeaps", [])
                for heap in heaps:
                    flags = heap.get("flags", 0)
                    if flags & 1:  # VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
                        profile["vram_mb"] = heap.get("size", 0) // (1024 * 1024)
                        break

                # Extensions
                exts = info.get("ArrayOfVkExtensionProperties", [])
                profile["supported_extensions"] = [
                    e.get("extensionName", "") for e in exts
                ]
        except (subprocess.TimeoutExpired, json.JSONDecodeError, KeyError):
            pass

    return profile


def _vendor_name(vendor_id: int) -> str:
    vendors = {0x10DE: "nvidia", 0x1002: "amd", 0x8086: "intel", 0x13B5: "arm"}
    return vendors.get(vendor_id, f"0x{vendor_id:04X}")


def save_profile(profile: dict, path: str = "gpu_profile.json"):
    Path(path).write_text(json.dumps(profile, indent=2))


def load_profile(path: str = "gpu_profile.json") -> dict:
    return json.loads(Path(path).read_text())


if __name__ == "__main__":
    import sys

    binary = sys.argv[1] if len(sys.argv) > 1 else None
    p = detect_gpu_profile(binary)
    save_profile(p)
    print(json.dumps(p, indent=2))
