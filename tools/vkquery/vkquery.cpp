/*
 * vkquery — Standalone Vulkan GPU capability query for ShaderForge.
 *
 * Prints device info, compute limits, subgroup/warp properties,
 * cooperative matrix support (shapes/types), memory info, and
 * relevant extensions as structured JSON.
 *
 * Usage: vkquery [--json] [--device <index>]
 *   --json     Output raw JSON (default is human-readable)
 *   --device   Select GPU by index (default: 0)
 */

#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#define VK_CHECK(x)                                                            \
    do {                                                                       \
        VkResult _r = (x);                                                     \
        if (_r != VK_SUCCESS) {                                                \
            fprintf(stderr, "Vulkan error %d at %s:%d\n", _r, __FILE__,        \
                    __LINE__);                                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static const char* vendor_name(uint32_t id) {
    switch (id) {
    case 0x1002: return "AMD";
    case 0x10DE: return "NVIDIA";
    case 0x8086: return "Intel";
    case 0x13B5: return "ARM";
    case 0x106B: return "Apple";
    default: return "unknown";
    }
}

static const char* device_type_str(VkPhysicalDeviceType t) {
    switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "cpu";
    default: return "other";
    }
}

static const char* subgroup_op_name(VkSubgroupFeatureFlagBits bit) {
    switch (bit) {
    case VK_SUBGROUP_FEATURE_BASIC_BIT:            return "basic";
    case VK_SUBGROUP_FEATURE_VOTE_BIT:             return "vote";
    case VK_SUBGROUP_FEATURE_ARITHMETIC_BIT:       return "arithmetic";
    case VK_SUBGROUP_FEATURE_BALLOT_BIT:           return "ballot";
    case VK_SUBGROUP_FEATURE_SHUFFLE_BIT:          return "shuffle";
    case VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT: return "shuffle_relative";
    case VK_SUBGROUP_FEATURE_CLUSTERED_BIT:        return "clustered";
    case VK_SUBGROUP_FEATURE_QUAD_BIT:             return "quad";
    default: return "unknown";
    }
}

static const char* scope_name(VkScopeKHR s) {
    switch (s) {
    case VK_SCOPE_DEVICE_KHR:    return "device";
    case VK_SCOPE_WORKGROUP_KHR: return "workgroup";
    case VK_SCOPE_SUBGROUP_KHR:  return "subgroup";
    case VK_SCOPE_QUEUE_FAMILY_KHR: return "queue_family";
    default: return "unknown";
    }
}

static const char* component_type_name(VkComponentTypeKHR t) {
    switch (t) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "float16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "float32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR: return "float64";
    case VK_COMPONENT_TYPE_SINT8_KHR:   return "sint8";
    case VK_COMPONENT_TYPE_SINT16_KHR:  return "sint16";
    case VK_COMPONENT_TYPE_SINT32_KHR:  return "sint32";
    case VK_COMPONENT_TYPE_SINT64_KHR:  return "sint64";
    case VK_COMPONENT_TYPE_UINT8_KHR:   return "uint8";
    case VK_COMPONENT_TYPE_UINT16_KHR:  return "uint16";
    case VK_COMPONENT_TYPE_UINT32_KHR:  return "uint32";
    case VK_COMPONENT_TYPE_UINT64_KHR:  return "uint64";
    default: return "unknown";
    }
}

static std::string api_version_str(uint32_t v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%u.%u.%u",
             VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
    return buf;
}

static std::string driver_version_str(uint32_t vendor_id, uint32_t v) {
    char buf[64];
    if (vendor_id == 0x10DE) { // NVIDIA
        snprintf(buf, sizeof(buf), "%u.%u.%u.%u",
                 (v >> 22) & 0x3FF, (v >> 14) & 0xFF, (v >> 6) & 0xFF, v & 0x3F);
    } else {
        snprintf(buf, sizeof(buf), "%u.%u.%u",
                 VK_API_VERSION_MAJOR(v), VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
    }
    return buf;
}

static bool has_extension(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (auto& e : exts)
        if (strcmp(e.extensionName, name) == 0) return true;
    return false;
}

// JSON output helpers
static void json_str(FILE* f, const char* key, const char* val, bool comma = true) {
    fprintf(f, "  \"%s\": \"%s\"%s\n", key, val, comma ? "," : "");
}
static void json_str(FILE* f, const char* key, const std::string& val, bool comma = true) {
    json_str(f, key, val.c_str(), comma);
}
static void json_uint(FILE* f, const char* key, uint64_t val, bool comma = true) {
    fprintf(f, "  \"%s\": %llu%s\n", key, (unsigned long long)val, comma ? "," : "");
}
static void json_float(FILE* f, const char* key, double val, bool comma = true) {
    fprintf(f, "  \"%s\": %.6f%s\n", key, val, comma ? "," : "");
}
static void json_bool(FILE* f, const char* key, bool val, bool comma = true) {
    fprintf(f, "  \"%s\": %s%s\n", key, val ? "true" : "false", comma ? "," : "");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    int device_index = 0;
    bool json_mode = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) json_mode = true;
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc)
            device_index = atoi(argv[++i]);
    }

    // --- Create instance ---
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "vkquery";
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo inst_info{};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.pApplicationInfo = &app_info;

#ifdef __APPLE__
    inst_info.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    const char* inst_exts[] = {
        VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME,
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
    };
    inst_info.enabledExtensionCount = 2;
    inst_info.ppEnabledExtensionNames = inst_exts;
#else
    const char* inst_exts[] = {
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
    };
    inst_info.enabledExtensionCount = 1;
    inst_info.ppEnabledExtensionNames = inst_exts;
#endif

    VkInstance instance;
    VK_CHECK(vkCreateInstance(&inst_info, nullptr, &instance));

    // --- Enumerate devices ---
    uint32_t dev_count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, nullptr));
    if (dev_count == 0) {
        fprintf(stderr, "No Vulkan devices found.\n");
        return 1;
    }
    std::vector<VkPhysicalDevice> devices(dev_count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, devices.data()));

    if (device_index >= (int)dev_count) {
        fprintf(stderr, "Device index %d out of range (have %u devices).\n",
                device_index, dev_count);
        return 1;
    }

    VkPhysicalDevice phys = devices[device_index];

    // --- Basic properties ---
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

    // --- Subgroup properties ---
    VkPhysicalDeviceSubgroupProperties subgroup_props{};
    subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroup_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    // --- Extensions ---
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data());

    // --- Features ---
    VkPhysicalDeviceFeatures features;
    vkGetPhysicalDeviceFeatures(phys, &features);

    // 16-bit / 8-bit storage features
    VkPhysicalDevice16BitStorageFeatures storage16{};
    storage16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

    VkPhysicalDevice8BitStorageFeatures storage8{};
    storage8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    storage16.pNext = &storage8;

    VkPhysicalDeviceShaderFloat16Int8Features float16int8{};
    float16int8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    storage8.pNext = &float16int8;

    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &storage16;
    vkGetPhysicalDeviceFeatures2(phys, &features2);

    // --- Cooperative matrix (VK_KHR_cooperative_matrix) ---
    bool has_coop_matrix = has_extension(exts, "VK_KHR_cooperative_matrix");

    // We need the function pointer since it's an extension
    struct CoopMatrixProp {
        VkScopeKHR MScope, NScope;
        uint32_t MSize, NSize, KSize;
        VkComponentTypeKHR AType, BType, CType, ResultType;
        bool saturating;
    };
    std::vector<CoopMatrixProp> coop_props;

    if (has_coop_matrix) {
        auto vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
                vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

        if (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
            uint32_t prop_count = 0;
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys, &prop_count, nullptr);

            if (prop_count > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> raw_props(prop_count);
                for (auto& p : raw_props) {
                    p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    p.pNext = nullptr;
                }
                vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys, &prop_count, raw_props.data());

                for (auto& p : raw_props) {
                    CoopMatrixProp cm;
                    cm.MScope = p.scope;
                    cm.NScope = p.scope;
                    cm.MSize = p.MSize;
                    cm.NSize = p.NSize;
                    cm.KSize = p.KSize;
                    cm.AType = p.AType;
                    cm.BType = p.BType;
                    cm.CType = p.CType;
                    cm.ResultType = p.ResultType;
                    cm.saturating = p.saturatingAccumulation == VK_TRUE;
                    coop_props.push_back(cm);
                }
            }
        }
    }

    // --- VRAM ---
    uint64_t vram_bytes = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; i++) {
        if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            vram_bytes = mem_props.memoryHeaps[i].size;
            break;
        }
    }

    // --- Compute queue family ---
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qf_props.data());

    int compute_queue_family = -1;
    uint32_t compute_queue_count = 0;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_queue_family = (int)i;
            compute_queue_count = qf_props[i].queueCount;
            break;
        }
    }

    // --- Subgroup operations list ---
    std::vector<const char*> subgroup_ops;
    const VkSubgroupFeatureFlagBits all_subgroup_bits[] = {
        VK_SUBGROUP_FEATURE_BASIC_BIT,
        VK_SUBGROUP_FEATURE_VOTE_BIT,
        VK_SUBGROUP_FEATURE_ARITHMETIC_BIT,
        VK_SUBGROUP_FEATURE_BALLOT_BIT,
        VK_SUBGROUP_FEATURE_SHUFFLE_BIT,
        VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
        VK_SUBGROUP_FEATURE_CLUSTERED_BIT,
        VK_SUBGROUP_FEATURE_QUAD_BIT,
    };
    for (auto b : all_subgroup_bits) {
        if (subgroup_props.supportedOperations & b)
            subgroup_ops.push_back(subgroup_op_name(b));
    }

    // --- Relevant extensions for compute/GEMM ---
    const char* interesting_exts[] = {
        "VK_KHR_cooperative_matrix",
        "VK_KHR_shader_float16_int8",
        "VK_KHR_16bit_storage",
        "VK_KHR_8bit_storage",
        "VK_KHR_shader_subgroup_extended_types",
        "VK_KHR_shader_subgroup_rotate",
        "VK_KHR_shader_atomic_int64",
        "VK_KHR_spirv_1_4",
        "VK_KHR_vulkan_memory_model",
        "VK_KHR_zero_initialize_workgroup_memory",
        "VK_KHR_buffer_device_address",
        "VK_KHR_shader_integer_dot_product",
        "VK_EXT_shader_atomic_float",
        "VK_EXT_subgroup_size_control",
        "VK_EXT_scalar_block_layout",
        "VK_KHR_portability_subset",
        "VK_KHR_shader_float_controls",
        "VK_KHR_shader_float_controls2",
    };

    // ======================================================================
    // Output
    // ======================================================================

    FILE* out = stdout;

    if (json_mode) {
        // --- JSON output ---
        fprintf(out, "{\n");
        json_str(out, "device_name", props.deviceName);
        json_str(out, "device_type", device_type_str(props.deviceType));
        json_str(out, "vendor", vendor_name(props.vendorID));
        json_uint(out, "vendor_id", props.vendorID);
        json_str(out, "api_version", api_version_str(props.apiVersion));
        json_str(out, "driver_version", driver_version_str(props.vendorID, props.driverVersion));
        json_uint(out, "vram_mb", vram_bytes / (1024 * 1024));

        fprintf(out, "  \"compute\": {\n");
        fprintf(out, "    \"max_workgroup_size\": [%u, %u, %u],\n",
                props.limits.maxComputeWorkGroupSize[0],
                props.limits.maxComputeWorkGroupSize[1],
                props.limits.maxComputeWorkGroupSize[2]);
        fprintf(out, "    \"max_workgroup_invocations\": %u,\n",
                props.limits.maxComputeWorkGroupInvocations);
        fprintf(out, "    \"max_workgroup_count\": [%u, %u, %u],\n",
                props.limits.maxComputeWorkGroupCount[0],
                props.limits.maxComputeWorkGroupCount[1],
                props.limits.maxComputeWorkGroupCount[2]);
        fprintf(out, "    \"max_shared_memory_bytes\": %u,\n",
                props.limits.maxComputeSharedMemorySize);
        fprintf(out, "    \"subgroup_size\": %u,\n", subgroup_props.subgroupSize);
        fprintf(out, "    \"subgroup_supported_stages\": %u,\n",
                subgroup_props.supportedStages);
        fprintf(out, "    \"subgroup_operations\": [");
        for (size_t i = 0; i < subgroup_ops.size(); i++) {
            fprintf(out, "\"%s\"%s", subgroup_ops[i],
                    i + 1 < subgroup_ops.size() ? ", " : "");
        }
        fprintf(out, "],\n");
        fprintf(out, "    \"compute_queue_family\": %d,\n", compute_queue_family);
        fprintf(out, "    \"compute_queue_count\": %u\n", compute_queue_count);
        fprintf(out, "  },\n");

        fprintf(out, "  \"timestamp_period_ns\": %.1f,\n", props.limits.timestampPeriod);

        // Precision/type support
        fprintf(out, "  \"type_support\": {\n");
        fprintf(out, "    \"shader_float16\": %s,\n",
                float16int8.shaderFloat16 ? "true" : "false");
        fprintf(out, "    \"shader_int8\": %s,\n",
                float16int8.shaderInt8 ? "true" : "false");
        fprintf(out, "    \"shader_int16\": %s,\n",
                features.shaderInt16 ? "true" : "false");
        fprintf(out, "    \"shader_int64\": %s,\n",
                features.shaderInt64 ? "true" : "false");
        fprintf(out, "    \"shader_float64\": %s,\n",
                features.shaderFloat64 ? "true" : "false");
        fprintf(out, "    \"storage_buffer_16bit\": %s,\n",
                storage16.storageBuffer16BitAccess ? "true" : "false");
        fprintf(out, "    \"storage_buffer_8bit\": %s\n",
                storage8.storageBuffer8BitAccess ? "true" : "false");
        fprintf(out, "  },\n");

        // Cooperative matrix
        fprintf(out, "  \"cooperative_matrix\": {\n");
        fprintf(out, "    \"supported\": %s", has_coop_matrix ? "true" : "false");
        if (!coop_props.empty()) {
            fprintf(out, ",\n    \"configurations\": [\n");
            for (size_t i = 0; i < coop_props.size(); i++) {
                auto& cm = coop_props[i];
                fprintf(out, "      {\"M\": %u, \"N\": %u, \"K\": %u, "
                        "\"A\": \"%s\", \"B\": \"%s\", \"C\": \"%s\", \"Result\": \"%s\", "
                        "\"scope\": \"%s\", \"saturating\": %s}%s\n",
                        cm.MSize, cm.NSize, cm.KSize,
                        component_type_name(cm.AType),
                        component_type_name(cm.BType),
                        component_type_name(cm.CType),
                        component_type_name(cm.ResultType),
                        scope_name(cm.MScope),
                        cm.saturating ? "true" : "false",
                        i + 1 < coop_props.size() ? "," : "");
            }
            fprintf(out, "    ]\n");
        } else {
            fprintf(out, "\n");
        }
        fprintf(out, "  },\n");

        // Relevant extensions
        fprintf(out, "  \"relevant_extensions\": {\n");
        bool first = true;
        for (auto ext_name : interesting_exts) {
            if (!first) fprintf(out, ",\n");
            fprintf(out, "    \"%s\": %s", ext_name,
                    has_extension(exts, ext_name) ? "true" : "false");
            first = false;
        }
        fprintf(out, "\n  },\n");

        // Limits useful for shader optimization
        fprintf(out, "  \"limits\": {\n");
        fprintf(out, "    \"max_bound_descriptor_sets\": %u,\n",
                props.limits.maxBoundDescriptorSets);
        fprintf(out, "    \"max_push_constants_size\": %u,\n",
                props.limits.maxPushConstantsSize);
        fprintf(out, "    \"max_storage_buffer_range\": %u,\n",
                props.limits.maxStorageBufferRange);
        fprintf(out, "    \"max_per_stage_descriptor_storage_buffers\": %u,\n",
                props.limits.maxPerStageDescriptorStorageBuffers);
        fprintf(out, "    \"non_coherent_atom_size\": %llu\n",
                (unsigned long long)props.limits.nonCoherentAtomSize);
        fprintf(out, "  }\n");

        fprintf(out, "}\n");
    } else {
        // --- Human-readable output ---
        fprintf(out, "╔══════════════════════════════════════════════════════════╗\n");
        fprintf(out, "║  vkquery — Vulkan GPU Capabilities                     ║\n");
        fprintf(out, "╚══════════════════════════════════════════════════════════╝\n\n");

        fprintf(out, "Device:          %s\n", props.deviceName);
        fprintf(out, "Type:            %s\n", device_type_str(props.deviceType));
        fprintf(out, "Vendor:          %s (0x%04X)\n", vendor_name(props.vendorID), props.vendorID);
        fprintf(out, "API version:     %s\n", api_version_str(props.apiVersion).c_str());
        fprintf(out, "Driver version:  %s\n",
                driver_version_str(props.vendorID, props.driverVersion).c_str());
        fprintf(out, "VRAM:            %llu MB\n", (unsigned long long)(vram_bytes / (1024 * 1024)));

        fprintf(out, "\n── Compute ────────────────────────────────────────────────\n");
        fprintf(out, "Max workgroup size:        %u x %u x %u\n",
                props.limits.maxComputeWorkGroupSize[0],
                props.limits.maxComputeWorkGroupSize[1],
                props.limits.maxComputeWorkGroupSize[2]);
        fprintf(out, "Max workgroup invocations: %u\n",
                props.limits.maxComputeWorkGroupInvocations);
        fprintf(out, "Max workgroup count:       %u x %u x %u\n",
                props.limits.maxComputeWorkGroupCount[0],
                props.limits.maxComputeWorkGroupCount[1],
                props.limits.maxComputeWorkGroupCount[2]);
        fprintf(out, "Max shared memory:         %u bytes (%.1f KB)\n",
                props.limits.maxComputeSharedMemorySize,
                props.limits.maxComputeSharedMemorySize / 1024.0);
        fprintf(out, "Compute queue family:      %d (%u queues)\n",
                compute_queue_family, compute_queue_count);

        fprintf(out, "\n── Subgroup (Warp/Wave) ───────────────────────────────────\n");
        fprintf(out, "Subgroup size:             %u\n", subgroup_props.subgroupSize);
        fprintf(out, "Supported operations:      ");
        for (size_t i = 0; i < subgroup_ops.size(); i++) {
            fprintf(out, "%s%s", subgroup_ops[i],
                    i + 1 < subgroup_ops.size() ? ", " : "");
        }
        fprintf(out, "\n");

        fprintf(out, "\n── Type Support ───────────────────────────────────────────\n");
        fprintf(out, "float16 (shader):          %s\n",
                float16int8.shaderFloat16 ? "YES" : "no");
        fprintf(out, "float64 (shader):          %s\n",
                features.shaderFloat64 ? "YES" : "no");
        fprintf(out, "int8 (shader):             %s\n",
                float16int8.shaderInt8 ? "YES" : "no");
        fprintf(out, "int16 (shader):            %s\n",
                features.shaderInt16 ? "YES" : "no");
        fprintf(out, "int64 (shader):            %s\n",
                features.shaderInt64 ? "YES" : "no");
        fprintf(out, "16-bit storage buffer:     %s\n",
                storage16.storageBuffer16BitAccess ? "YES" : "no");
        fprintf(out, "8-bit storage buffer:      %s\n",
                storage8.storageBuffer8BitAccess ? "YES" : "no");

        fprintf(out, "\n── Cooperative Matrix ─────────────────────────────────────\n");
        if (!has_coop_matrix) {
            fprintf(out, "Not supported (VK_KHR_cooperative_matrix not available)\n");
        } else if (coop_props.empty()) {
            fprintf(out, "Extension present but no configurations reported.\n");
        } else {
            fprintf(out, "Supported! %zu configuration(s):\n\n", coop_props.size());
            fprintf(out, "  %-6s %-6s %-6s %-10s %-10s %-10s %-10s %-12s %s\n",
                    "M", "N", "K", "A type", "B type", "C type", "Result", "Scope", "Saturating");
            fprintf(out, "  %-6s %-6s %-6s %-10s %-10s %-10s %-10s %-12s %s\n",
                    "──", "──", "──", "────────", "────────", "────────", "────────", "──────────", "──────────");
            for (auto& cm : coop_props) {
                fprintf(out, "  %-6u %-6u %-6u %-10s %-10s %-10s %-10s %-12s %s\n",
                        cm.MSize, cm.NSize, cm.KSize,
                        component_type_name(cm.AType),
                        component_type_name(cm.BType),
                        component_type_name(cm.CType),
                        component_type_name(cm.ResultType),
                        scope_name(cm.MScope),
                        cm.saturating ? "yes" : "no");
            }
        }

        fprintf(out, "\n── Timing ─────────────────────────────────────────────────\n");
        fprintf(out, "Timestamp period:          %.1f ns\n", props.limits.timestampPeriod);

        fprintf(out, "\n── Relevant Extensions ────────────────────────────────────\n");
        for (auto ext_name : interesting_exts) {
            bool present = has_extension(exts, ext_name);
            fprintf(out, "  %s %s\n", present ? "[x]" : "[ ]", ext_name);
        }

        fprintf(out, "\n── Limits (Shader Optimization) ───────────────────────────\n");
        fprintf(out, "Max bound descriptor sets:                  %u\n",
                props.limits.maxBoundDescriptorSets);
        fprintf(out, "Max push constants size:                    %u bytes\n",
                props.limits.maxPushConstantsSize);
        fprintf(out, "Max storage buffer range:                   %u bytes (%.0f MB)\n",
                props.limits.maxStorageBufferRange,
                props.limits.maxStorageBufferRange / (1024.0 * 1024.0));
        fprintf(out, "Max per-stage storage buffers:              %u\n",
                props.limits.maxPerStageDescriptorStorageBuffers);

        fprintf(out, "\n");
    }

    vkDestroyInstance(instance, nullptr);
    return 0;
}
