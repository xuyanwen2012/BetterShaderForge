/*
 * shader_bench — Vulkan compute shader benchmark harness for ShaderForge.
 *
 * CLI contract:
 *   shader_bench --shader <path.spv> --size <N> --warmup 20 --dispatches 100
 *                --output metrics.json [--verify] [--probe] [--renderdoc]
 */

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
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

struct Args {
    std::string shader_path;
    int size       = 0;
    int warmup     = 20;
    int dispatches = 100;
    std::string output_path;
    bool verify   = false;
    bool probe    = false;
    bool renderdoc = false;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        auto arg = std::string(argv[i]);
        if (arg == "--shader"     && i + 1 < argc) a.shader_path  = argv[++i];
        else if (arg == "--size"       && i + 1 < argc) a.size         = std::atoi(argv[++i]);
        else if (arg == "--warmup"     && i + 1 < argc) a.warmup       = std::atoi(argv[++i]);
        else if (arg == "--dispatches" && i + 1 < argc) a.dispatches   = std::atoi(argv[++i]);
        else if (arg == "--output"     && i + 1 < argc) a.output_path  = argv[++i];
        else if (arg == "--verify")   a.verify   = true;
        else if (arg == "--probe")    a.probe    = true;
        else if (arg == "--renderdoc") a.renderdoc = true;
        else { fprintf(stderr, "Unknown argument: %s\n", argv[i]); exit(1); }
    }
    if (!a.probe && (a.shader_path.empty() || a.size <= 0 || a.output_path.empty())) {
        fprintf(stderr,
            "Usage: shader_bench --shader <path.spv> --size <N> "
            "--output <metrics.json> [--warmup W] [--dispatches D] "
            "[--verify] [--probe] [--renderdoc]\n");
        exit(1);
    }
    return a;
}

// ---------------------------------------------------------------------------
// SPIR-V loading + local_size extraction
// ---------------------------------------------------------------------------

static std::vector<uint32_t> load_spirv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        fprintf(stderr, "Cannot open SPIR-V file: %s\n", path.c_str());
        exit(1);
    }
    size_t bytes = f.tellg();
    f.seekg(0);
    std::vector<uint32_t> spirv(bytes / 4);
    f.read(reinterpret_cast<char*>(spirv.data()), bytes);
    return spirv;
}

struct LocalSize { uint32_t x = 1, y = 1, z = 1; };

static LocalSize parse_local_size(const std::vector<uint32_t>& spirv) {
    // Scan for OpExecutionMode (opcode 16) with LocalSize mode (17).
    // Format: [wordcount<<16 | 16] [entry_point_id] [17] [x] [y] [z]
    LocalSize ls;
    size_t i = 5; // skip SPIR-V header (5 words)
    while (i < spirv.size()) {
        uint32_t word0     = spirv[i];
        uint16_t opcode    = word0 & 0xFFFF;
        uint16_t wordcount = word0 >> 16;
        if (wordcount == 0) break;
        if (opcode == 16 && wordcount >= 6 && i + 5 < spirv.size()) {
            uint32_t mode = spirv[i + 2];
            if (mode == 17) { // LocalSize
                ls.x = spirv[i + 3];
                ls.y = spirv[i + 4];
                ls.z = spirv[i + 5];
                return ls;
            }
        }
        i += wordcount;
    }
    fprintf(stderr, "Warning: could not find LocalSize in SPIR-V, using 1,1,1\n");
    return ls;
}

// ---------------------------------------------------------------------------
// Vulkan context
// ---------------------------------------------------------------------------

struct Ctx {
    VkInstance                       instance       = VK_NULL_HANDLE;
    VkPhysicalDevice                 physical       = VK_NULL_HANDLE;
    VkDevice                         device         = VK_NULL_HANDLE;
    VkQueue                          queue          = VK_NULL_HANDLE;
    uint32_t                         queue_family   = 0;
    VkCommandPool                    cmd_pool       = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties       props          = {};
    VkPhysicalDeviceMemoryProperties mem_props      = {};
    bool                             has_stats      = false; // pipeline statistics support
    float                            ts_period      = 1.0f;  // nanoseconds per tick
    uint32_t                         ts_valid_bits  = 0;
};

static void init_vulkan(Ctx& ctx) {
    // Instance
    VkApplicationInfo app_info = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ci = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app_info;

#ifdef __APPLE__
    // MoltenVK portability
    ci.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    const char* inst_exts[] = {
        VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME,
    };
    ci.enabledExtensionCount   = 1;
    ci.ppEnabledExtensionNames = inst_exts;
#endif

    VK_CHECK(vkCreateInstance(&ci, nullptr, &ctx.instance));

    // Physical device — prefer discrete GPU
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(ctx.instance, &count, nullptr);
    if (count == 0) { fprintf(stderr, "No Vulkan devices found\n"); exit(1); }

    std::vector<VkPhysicalDevice> devs(count);
    vkEnumeratePhysicalDevices(ctx.instance, &count, devs.data());

    ctx.physical = devs[0];
    for (auto& d : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            ctx.physical = d;
            break;
        }
    }

    vkGetPhysicalDeviceProperties(ctx.physical, &ctx.props);
    vkGetPhysicalDeviceMemoryProperties(ctx.physical, &ctx.mem_props);
    ctx.ts_period = ctx.props.limits.timestampPeriod;

    // Find compute queue family
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &qf_count, qf_props.data());

    ctx.queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            ctx.queue_family = i;
            ctx.ts_valid_bits = qf_props[i].timestampValidBits;
            // Prefer dedicated compute (no graphics)
            if (!(qf_props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break;
        }
    }
    if (ctx.queue_family == UINT32_MAX) {
        fprintf(stderr, "No compute queue family found\n"); exit(1);
    }

    // Check pipeline statistics support
    VkPhysicalDeviceFeatures features;
    vkGetPhysicalDeviceFeatures(ctx.physical, &features);
    ctx.has_stats = features.pipelineStatisticsQuery;

    // Logical device
    float priority = 1.0f;
    VkDeviceQueueCreateInfo dq = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dq.queueFamilyIndex = ctx.queue_family;
    dq.queueCount       = 1;
    dq.pQueuePriorities = &priority;

    VkPhysicalDeviceFeatures enabled_features = {};
    enabled_features.pipelineStatisticsQuery = ctx.has_stats;

    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos    = &dq;
    dci.pEnabledFeatures     = &enabled_features;

    VK_CHECK(vkCreateDevice(ctx.physical, &dci, nullptr, &ctx.device));
    vkGetDeviceQueue(ctx.device, ctx.queue_family, 0, &ctx.queue);

    // Command pool
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = ctx.queue_family;
    VK_CHECK(vkCreateCommandPool(ctx.device, &pi, nullptr, &ctx.cmd_pool));
}

static void cleanup_vulkan(Ctx& ctx) {
    if (ctx.cmd_pool) vkDestroyCommandPool(ctx.device, ctx.cmd_pool, nullptr);
    if (ctx.device)   vkDestroyDevice(ctx.device, nullptr);
    if (ctx.instance) vkDestroyInstance(ctx.instance, nullptr);
}

// ---------------------------------------------------------------------------
// Buffer helpers
// ---------------------------------------------------------------------------

struct Buffer {
    VkBuffer       buf  = VK_NULL_HANDLE;
    VkDeviceMemory mem  = VK_NULL_HANDLE;
    VkDeviceSize   size = 0;
};

static uint32_t find_memory_type(const Ctx& ctx, uint32_t filter,
                                  VkMemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; i++) {
        if ((filter & (1 << i)) &&
            (ctx.mem_props.memoryTypes[i].propertyFlags & flags) == flags) {
            return i;
        }
    }
    fprintf(stderr, "Failed to find suitable memory type\n");
    exit(1);
}

static Buffer create_buffer(Ctx& ctx, VkDeviceSize size,
                             VkBufferUsageFlags usage,
                             VkMemoryPropertyFlags mem_flags) {
    Buffer b;
    b.size = size;

    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size        = size;
    bi.usage       = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &b.buf));

    VkMemoryRequirements reqs;
    vkGetBufferMemoryRequirements(ctx.device, b.buf, &reqs);

    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize  = reqs.size;
    ai.memoryTypeIndex = find_memory_type(ctx, reqs.memoryTypeBits, mem_flags);
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(ctx.device, b.buf, b.mem, 0));

    return b;
}

static void destroy_buffer(Ctx& ctx, Buffer& b) {
    if (b.buf) vkDestroyBuffer(ctx.device, b.buf, nullptr);
    if (b.mem) vkFreeMemory(ctx.device, b.mem, nullptr);
    b = {};
}

static void upload_buffer(Ctx& ctx, Buffer& staging, Buffer& dst,
                           const void* data, VkDeviceSize size) {
    // Map → copy → unmap
    void* mapped;
    VK_CHECK(vkMapMemory(ctx.device, staging.mem, 0, size, 0, &mapped));
    memcpy(mapped, data, size);
    vkUnmapMemory(ctx.device, staging.mem);

    // Record copy command
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool        = ctx.cmd_pool;
    ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;

    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &cmd));

    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    VkBufferCopy region = {0, 0, size};
    vkCmdCopyBuffer(cmd, staging.buf, dst.buf, 1, &region);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));

    vkFreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &cmd);
}

static void download_buffer(Ctx& ctx, Buffer& src, Buffer& staging,
                              void* data, VkDeviceSize size) {
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool        = ctx.cmd_pool;
    ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;

    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &cmd));

    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    VkBufferCopy region = {0, 0, size};
    vkCmdCopyBuffer(cmd, src.buf, staging.buf, 1, &region);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(ctx.queue));

    void* mapped;
    VK_CHECK(vkMapMemory(ctx.device, staging.mem, 0, size, 0, &mapped));
    memcpy(data, mapped, size);
    vkUnmapMemory(ctx.device, staging.mem);

    vkFreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &cmd);
}

// ---------------------------------------------------------------------------
// Probe mode — dump GPU profile JSON to stdout
// ---------------------------------------------------------------------------

static const char* vendor_name(uint32_t id) {
    switch (id) {
        case 0x10DE: return "nvidia";
        case 0x1002: return "amd";
        case 0x8086: return "intel";
        case 0x13B5: return "arm";
        default:     return "unknown";
    }
}

static std::string decode_driver_version(uint32_t vendor_id, uint32_t ver) {
    char buf[64];
    if (vendor_id == 0x10DE) { // NVIDIA
        snprintf(buf, sizeof(buf), "%u.%u.%u",
                 ver >> 22, (ver >> 14) & 0xFF, (ver >> 6) & 0xFF);
    } else {
        snprintf(buf, sizeof(buf), "%u.%u.%u",
                 VK_API_VERSION_MAJOR(ver), VK_API_VERSION_MINOR(ver),
                 VK_API_VERSION_PATCH(ver));
    }
    return buf;
}

static void run_probe(Ctx& ctx) {
    auto& p   = ctx.props;
    auto& lim = p.limits;

    // Subgroup properties (Vulkan 1.1+)
    VkPhysicalDeviceSubgroupProperties sg = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sg;
    vkGetPhysicalDeviceProperties2(ctx.physical, &p2);

    // Extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &ext_count, exts.data());

    // VRAM — largest device-local heap
    uint64_t vram_bytes = 0;
    for (uint32_t i = 0; i < ctx.mem_props.memoryHeapCount; i++) {
        if (ctx.mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            vram_bytes = std::max(vram_bytes, ctx.mem_props.memoryHeaps[i].size);
        }
    }

    // Subgroup operation names
    struct { VkSubgroupFeatureFlagBits bit; const char* name; } sg_ops[] = {
        {VK_SUBGROUP_FEATURE_BASIC_BIT,            "basic"},
        {VK_SUBGROUP_FEATURE_VOTE_BIT,             "vote"},
        {VK_SUBGROUP_FEATURE_ARITHMETIC_BIT,       "arithmetic"},
        {VK_SUBGROUP_FEATURE_BALLOT_BIT,           "ballot"},
        {VK_SUBGROUP_FEATURE_SHUFFLE_BIT,          "shuffle"},
        {VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT, "shuffle_relative"},
        {VK_SUBGROUP_FEATURE_CLUSTERED_BIT,        "clustered"},
        {VK_SUBGROUP_FEATURE_QUAD_BIT,             "quad"},
    };

    std::string api_ver;
    {
        char buf[32];
        snprintf(buf, sizeof(buf), "%u.%u.%u",
                 VK_API_VERSION_MAJOR(p.apiVersion),
                 VK_API_VERSION_MINOR(p.apiVersion),
                 VK_API_VERSION_PATCH(p.apiVersion));
        api_ver = buf;
    }

    // --- Output JSON ---
    printf("{\n");
    printf("  \"device_name\": \"%s\",\n", p.deviceName);
    printf("  \"vendor\": \"%s\",\n", vendor_name(p.vendorID));
    printf("  \"vendor_id\": %u,\n", p.vendorID);
    printf("  \"driver_version\": \"%s\",\n",
           decode_driver_version(p.vendorID, p.driverVersion).c_str());
    printf("  \"api_version\": \"%s\",\n", api_ver.c_str());
    printf("  \"vram_mb\": %llu,\n", (unsigned long long)(vram_bytes / (1024 * 1024)));
    printf("  \"compute\": {\n");
    printf("    \"max_workgroup_size\": [%u, %u, %u],\n",
           lim.maxComputeWorkGroupSize[0],
           lim.maxComputeWorkGroupSize[1],
           lim.maxComputeWorkGroupSize[2]);
    printf("    \"max_workgroup_invocations\": %u,\n",
           lim.maxComputeWorkGroupInvocations);
    printf("    \"max_shared_memory_bytes\": %u,\n",
           lim.maxComputeSharedMemorySize);
    printf("    \"subgroup_size\": %u,\n", sg.subgroupSize);

    printf("    \"subgroup_supported_operations\": [");
    bool first = true;
    for (auto& op : sg_ops) {
        if (sg.supportedOperations & op.bit) {
            if (!first) printf(", ");
            printf("\"%s\"", op.name);
            first = false;
        }
    }
    printf("]\n");

    printf("  },\n");
    printf("  \"timestamp_period_ns\": %.1f,\n", (double)lim.timestampPeriod);

    printf("  \"supported_extensions\": [");
    for (uint32_t i = 0; i < ext_count; i++) {
        if (i > 0) printf(", ");
        printf("\"%s\"", exts[i].extensionName);
    }
    printf("],\n");

    printf("  \"peak_theoretical_gflops\": null\n");
    printf("}\n");
}

// ---------------------------------------------------------------------------
// CPU reference matmul (double precision)
// ---------------------------------------------------------------------------

static void cpu_matmul(const float* A, const float* B, double* C,
                        int M, int N, int K) {
    for (int r = 0; r < M; r++) {
        for (int c = 0; c < N; c++) {
            double sum = 0.0;
            for (int i = 0; i < K; i++) {
                sum += (double)A[r * K + i] * (double)B[i * N + c];
            }
            C[r * N + c] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------

struct PushConstants {
    uint32_t M, N, K;
};

static void run_benchmark(Ctx& ctx, const Args& args) {
    int M = args.size, N = args.size, K = args.size;
    size_t mat_elems = (size_t)M * N;
    size_t mat_bytes = mat_elems * sizeof(float);

    // --- Load SPIR-V ---
    auto spirv = load_spirv(args.shader_path);
    auto ls    = parse_local_size(spirv);
    fprintf(stderr, "Local size: %u x %u x %u\n", ls.x, ls.y, ls.z);

    uint32_t dispatch_x = (N + ls.x - 1) / ls.x;
    uint32_t dispatch_y = (M + ls.y - 1) / ls.y;

    // --- Shader module + pipeline ---
    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spirv.size() * sizeof(uint32_t);
    smi.pCode    = spirv.data();
    VkShaderModule shader_mod;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &shader_mod));

    // Descriptor set layout: 3 storage buffers at set=0, binding=0,1,2
    VkDescriptorSetLayoutBinding bindings[3] = {};
    for (int i = 0; i < 3; i++) {
        bindings[i].binding         = i;
        bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = 3;
    dsl_ci.pBindings    = bindings;
    VkDescriptorSetLayout desc_layout;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dsl_ci, nullptr, &desc_layout));

    // Push constant range
    VkPushConstantRange pc_range = {};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset     = 0;
    pc_range.size       = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo pl_ci = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount         = 1;
    pl_ci.pSetLayouts            = &desc_layout;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges    = &pc_range;
    VkPipelineLayout pipe_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pl_ci, nullptr, &pipe_layout));

    VkComputePipelineCreateInfo cp_ci = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_ci.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = shader_mod;
    cp_ci.stage.pName  = "main";
    cp_ci.layout       = pipe_layout;
    VkPipeline pipeline;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cp_ci,
                                       nullptr, &pipeline));

    // --- Buffers ---
    const VkBufferUsageFlags dev_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const VkBufferUsageFlags stg_usage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    Buffer dev_a = create_buffer(ctx, mat_bytes, dev_usage,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer dev_b = create_buffer(ctx, mat_bytes, dev_usage,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer dev_c = create_buffer(ctx, mat_bytes, dev_usage,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    Buffer staging = create_buffer(ctx, mat_bytes, stg_usage,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    // Fill & upload A and B
    std::vector<float> host_a(mat_elems), host_b(mat_elems);
    {
        std::mt19937 rng(42 + args.size);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : host_a) v = dist(rng);
        for (auto& v : host_b) v = dist(rng);
    }
    upload_buffer(ctx, staging, dev_a, host_a.data(), mat_bytes);
    upload_buffer(ctx, staging, dev_b, host_b.data(), mat_bytes);

    // --- Descriptor set ---
    VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dp_ci = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp_ci.maxSets       = 1;
    dp_ci.poolSizeCount = 1;
    dp_ci.pPoolSizes    = &pool_size;
    VkDescriptorPool desc_pool;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dp_ci, nullptr, &desc_pool));

    VkDescriptorSetAllocateInfo ds_ai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool     = desc_pool;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts        = &desc_layout;
    VkDescriptorSet desc_set;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ds_ai, &desc_set));

    VkDescriptorBufferInfo buf_infos[3] = {
        {dev_a.buf, 0, VK_WHOLE_SIZE},
        {dev_b.buf, 0, VK_WHOLE_SIZE},
        {dev_c.buf, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet writes[3] = {};
    for (int i = 0; i < 3; i++) {
        writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet          = desc_set;
        writes[i].dstBinding      = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo     = &buf_infos[i];
    }
    vkUpdateDescriptorSets(ctx.device, 3, writes, 0, nullptr);

    // --- Query pools ---
    VkQueryPool ts_pool = VK_NULL_HANDLE;
    if (ctx.ts_valid_bits > 0) {
        VkQueryPoolCreateInfo qp = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qp.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qp.queryCount = 2 * args.dispatches;
        VK_CHECK(vkCreateQueryPool(ctx.device, &qp, nullptr, &ts_pool));
    }

    VkQueryPool stats_pool = VK_NULL_HANDLE;
    if (ctx.has_stats) {
        VkQueryPoolCreateInfo qp = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qp.queryType           = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        qp.queryCount          = 1;
        qp.pipelineStatistics  =
            VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
        VK_CHECK(vkCreateQueryPool(ctx.device, &qp, nullptr, &stats_pool));
    }

    // --- Allocate command buffer ---
    VkCommandBufferAllocateInfo cb_ai = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cb_ai.commandPool        = ctx.cmd_pool;
    cb_ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &cb_ai, &cmd));

    PushConstants pc = {(uint32_t)M, (uint32_t)N, (uint32_t)K};

    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;

    // --- Warmup ---
    {
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 pipe_layout, 0, 1, &desc_set, 0, nullptr);
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, sizeof(pc), &pc);

        for (int i = 0; i < args.warmup; i++) {
            vkCmdDispatch(cmd, dispatch_x, dispatch_y, 1);
            if (i + 1 < args.warmup) {
                vkCmdPipelineBarrier(cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &barrier, 0, nullptr, 0, nullptr);
            }
        }

        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cmd;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
    }

    // --- Timed dispatches ---
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    {
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 pipe_layout, 0, 1, &desc_set, 0, nullptr);
        vkCmdPushConstants(cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                            0, sizeof(pc), &pc);

        if (ts_pool) vkCmdResetQueryPool(cmd, ts_pool, 0, 2 * args.dispatches);
        if (stats_pool) {
            vkCmdResetQueryPool(cmd, stats_pool, 0, 1);
            vkCmdBeginQuery(cmd, stats_pool, 0, 0);
        }

        for (int i = 0; i < args.dispatches; i++) {
            if (ts_pool)
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                    ts_pool, 2 * i);
            vkCmdDispatch(cmd, dispatch_x, dispatch_y, 1);
            if (ts_pool)
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                    ts_pool, 2 * i + 1);
            if (i + 1 < args.dispatches) {
                vkCmdPipelineBarrier(cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &barrier, 0, nullptr, 0, nullptr);
            }
        }

        if (stats_pool) vkCmdEndQuery(cmd, stats_pool, 0);

        VK_CHECK(vkEndCommandBuffer(cmd));

        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cmd;
        VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(ctx.queue));
    }

    // --- Read timestamps ---
    std::vector<double> dispatch_times_us;
    if (ts_pool) {
        std::vector<uint64_t> timestamps(2 * args.dispatches);
        VK_CHECK(vkGetQueryPoolResults(
            ctx.device, ts_pool, 0, 2 * args.dispatches,
            timestamps.size() * sizeof(uint64_t), timestamps.data(),
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));

        for (int i = 0; i < args.dispatches; i++) {
            uint64_t start = timestamps[2 * i];
            uint64_t end   = timestamps[2 * i + 1];
            double ns = (double)(end - start) * ctx.ts_period;
            dispatch_times_us.push_back(ns / 1000.0);
        }
    }

    // --- Read pipeline statistics ---
    uint64_t compute_invocations = 0;
    if (stats_pool) {
        vkGetQueryPoolResults(
            ctx.device, stats_pool, 0, 1,
            sizeof(uint64_t), &compute_invocations,
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }

    // --- Compute metrics ---
    double mean_us = 0, std_us = 0, gflops = 0, efficiency = 0;
    if (!dispatch_times_us.empty()) {
        mean_us = std::accumulate(dispatch_times_us.begin(),
                                   dispatch_times_us.end(), 0.0)
                  / dispatch_times_us.size();
        double sq_sum = 0;
        for (auto t : dispatch_times_us) sq_sum += (t - mean_us) * (t - mean_us);
        std_us = std::sqrt(sq_sum / dispatch_times_us.size());

        double flops = 2.0 * M * N * K;
        gflops = flops / (mean_us * 1000.0); // µs → ns scaling
    }

    // --- Verify ---
    bool correct    = true;
    double max_err  = 0.0;
    if (args.verify) {
        std::vector<float> host_c(mat_elems);
        download_buffer(ctx, dev_c, staging, host_c.data(), mat_bytes);

        std::vector<double> ref_c(mat_elems);
        cpu_matmul(host_a.data(), host_b.data(), ref_c.data(), M, N, K);

        for (size_t i = 0; i < mat_elems; i++) {
            double err = std::abs((double)host_c[i] - ref_c[i])
                         / std::max(1.0, std::abs(ref_c[i]));
            max_err = std::max(max_err, err);
        }
        correct = (max_err < 1e-3);
    }

    // --- Write JSON ---
    FILE* fp = fopen(args.output_path.c_str(), "w");
    if (!fp) {
        fprintf(stderr, "Cannot open output file: %s\n", args.output_path.c_str());
        exit(1);
    }

    fprintf(fp, "{\n");
    fprintf(fp, "  \"size\": %d,\n", args.size);
    fprintf(fp, "  \"m\": %d, \"n\": %d, \"k\": %d,\n", M, N, K);

    fprintf(fp, "  \"dispatch_times_us\": [");
    for (size_t i = 0; i < dispatch_times_us.size(); i++) {
        if (i > 0) fprintf(fp, ", ");
        fprintf(fp, "%.2f", dispatch_times_us[i]);
    }
    fprintf(fp, "],\n");

    fprintf(fp, "  \"mean_time_us\": %.2f,\n", mean_us);
    fprintf(fp, "  \"std_time_us\": %.2f,\n", std_us);
    fprintf(fp, "  \"gflops\": %.2f,\n", gflops);
    fprintf(fp, "  \"efficiency\": %.4f,\n", efficiency);
    fprintf(fp, "  \"correct\": %s,\n", correct ? "true" : "false");
    fprintf(fp, "  \"max_error\": %.6e,\n", max_err);
    fprintf(fp, "  \"pipeline_stats\": { \"compute_invocations\": %llu }\n",
            (unsigned long long)compute_invocations);
    fprintf(fp, "}\n");
    fclose(fp);

    fprintf(stderr, "Wrote %s  (%.1f GFLOP/s, mean %.1f µs)\n",
            args.output_path.c_str(), gflops, mean_us);

    // --- Cleanup ---
    if (ts_pool)    vkDestroyQueryPool(ctx.device, ts_pool, nullptr);
    if (stats_pool) vkDestroyQueryPool(ctx.device, stats_pool, nullptr);
    vkFreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &cmd);
    vkDestroyDescriptorPool(ctx.device, desc_pool, nullptr);
    destroy_buffer(ctx, staging);
    destroy_buffer(ctx, dev_c);
    destroy_buffer(ctx, dev_b);
    destroy_buffer(ctx, dev_a);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, pipe_layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, desc_layout, nullptr);
    vkDestroyShaderModule(ctx.device, shader_mod, nullptr);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    Ctx ctx;
    init_vulkan(ctx);

    if (args.probe) {
        run_probe(ctx);
    } else {
        if (args.renderdoc) {
            fprintf(stderr, "Warning: --renderdoc not yet implemented\n");
        }
        run_benchmark(ctx, args);
    }

    cleanup_vulkan(ctx);
    return 0;
}
