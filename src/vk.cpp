#include "vk.hpp"

#include "platform.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>

namespace vk {

void check(VkResult r, const char *what) {
  if (r != VK_SUCCESS)
    throw Error(std::string(what) + " failed: VkResult " + std::to_string(r));
}

namespace {
constexpr std::size_t stagingBytes = 64ull << 20;
constexpr uint32_t maxTimestamps = 2048;
constexpr uint32_t maxProfile = 32768;

bool has_ext(const std::vector<VkExtensionProperties> &all, const char *name) {
  for (auto &e : all)
    if (!std::strcmp(e.extensionName, name))
      return true;
  return false;
}

std::string lower(std::string v) {
  for (auto &c : v)
    c = char(std::tolower(static_cast<unsigned char>(c)));
  return v;
}

// SHIFTER_GPU picks a device by enumeration index or by part of its name.
// Otherwise prefer the AMD integrated GPU the kernels are written for: on a
// laptop that also has a discrete GPU it is often not the first device.
VkPhysicalDevice pick_device(const std::vector<VkPhysicalDevice> &devs) {
  if (const char *e = std::getenv("SHIFTER_GPU"); e && e[0]) {
    const std::string want = lower(e);
    if (std::all_of(want.begin(), want.end(), [](unsigned char c) { return std::isdigit(c); })) {
      const unsigned long idx = std::stoul(want);
      if (idx >= devs.size())
        throw Error("SHIFTER_GPU=" + want + " but there are only " + std::to_string(devs.size()) +
                    " Vulkan devices");
      return devs[idx];
    }
    for (auto d : devs) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(d, &p);
      if (lower(p.deviceName).find(want) != std::string::npos)
        return d;
    }
    throw Error(std::string("SHIFTER_GPU matches no Vulkan device: ") + e);
  }
  VkPhysicalDevice best = devs[0];
  int bestRank = 99;
  for (auto d : devs) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(d, &p);
    const bool amd = p.vendorID == 0x1002;
    int rank = 4;
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
      rank = amd ? 0 : 1;
    else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
      rank = amd ? 2 : 3;
    if (rank < bestRank) {
      bestRank = rank;
      best = d;
    }
  }
  return best;
}

std::string gib(uint64_t bytes) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2f GiB", double(bytes) / 1073741824.0);
  return b;
}
} // namespace

// Storage a module declares in the Workgroup class (GLSL `shared`), its local
// size and whether it uses cooperative matrices. Array lengths may come from
// specialization constants, so the pipeline's values are applied first.
ShaderNeeds shader_needs(const std::vector<uint32_t> &w, const std::vector<uint32_t> &spec) {
  ShaderNeeds out;
  if (w.size() < 5 || w[0] != 0x07230203u) {
    out.sharedKnown = false;
    return out;
  }
  std::map<uint32_t, uint32_t> specId;          // constant id -> SpecId
  std::map<uint32_t, uint32_t> constant;        // resolved integer constants
  std::map<uint32_t, uint32_t> size;            // type id -> bytes
  std::map<uint32_t, uint32_t> pointee;         // Workgroup pointer type -> pointee
  auto known = [&](uint32_t id, uint32_t &v) {
    auto it = constant.find(id);
    if (it == constant.end())
      return false;
    v = it->second;
    return true;
  };
  for (std::size_t i = 5; i < w.size();) {
    const uint32_t op = w[i] & 0xFFFFu, n = w[i] >> 16;
    if (n == 0 || i + n > w.size())
      break;
    const uint32_t *a = &w[i + 1];
    switch (op) {
    case 10: // OpExtension
      if (std::strncmp(reinterpret_cast<const char *>(a), "SPV_KHR_cooperative_matrix",
                       (n - 1) * 4) == 0)
        out.cooperativeMatrix = true;
      break;
    case 16: // OpExecutionMode LocalSize
      if (n >= 6 && a[1] == 17)
        out.invocations = a[2] * a[3] * a[4];
      break;
    case 71: // OpDecorate SpecId
      if (n >= 4 && a[1] == 1)
        specId[a[0]] = a[2];
      break;
    case 20: size[a[0]] = 4; break;        // bool counts as 32 bits
    case 21:
    case 22: size[a[0]] = a[1] / 8; break; // int, float
    case 23:
    case 24: size[a[0]] = size[a[1]] * a[2]; break; // vector, matrix
    case 28: { // array
      uint32_t len = 0;
      if (known(a[2], len) && size.count(a[1]))
        size[a[0]] = size[a[1]] * len;
      break;
    }
    case 30: { // struct (members laid out back to back)
      uint32_t total = 0;
      bool ok = true;
      for (uint32_t m = 1; m + 1 < n; ++m) {
        auto it = size.find(a[m]);
        if (it == size.end())
          ok = false;
        else
          total += it->second;
      }
      if (ok)
        size[a[0]] = total;
      break;
    }
    case 32: // pointer
      if (a[1] == 4)
        pointee[a[0]] = a[2];
      break;
    case 43: constant[a[1]] = a[2]; break; // OpConstant (low word)
    case 50: {                             // OpSpecConstant
      auto it = specId.find(a[1]);
      constant[a[1]] = (it != specId.end() && it->second < spec.size()) ? spec[it->second] : a[2];
      break;
    }
    case 52: { // OpSpecConstantOp: integer arithmetic, comparisons, Select
      uint32_t x = 0, y = 0, z = 0;
      if (n < 6 || !known(a[3], x) || !known(a[4], y))
        break;
      switch (a[2]) {
      case 169: if (n >= 7 && known(a[5], z)) constant[a[1]] = x ? y : z; break;
      case 170: constant[a[1]] = x == y; break;
      case 171: constant[a[1]] = x != y; break;
      case 172: constant[a[1]] = x > y; break;
      case 174: constant[a[1]] = x >= y; break;
      case 176: constant[a[1]] = x < y; break;
      case 178: constant[a[1]] = x <= y; break;
      case 128: constant[a[1]] = x + y; break;
      case 130: constant[a[1]] = x - y; break;
      case 132: constant[a[1]] = x * y; break;
      case 134: if (y) constant[a[1]] = x / y; break;
      case 137: if (y) constant[a[1]] = x % y; break;
      case 194: constant[a[1]] = x >> (y & 31u); break;
      case 196: constant[a[1]] = x << (y & 31u); break;
      default: break;
      }
      break;
    }
    case 59: // OpVariable
      if (n >= 4 && a[2] == 4) {
        auto pt = pointee.find(a[0]);
        auto sz = pt == pointee.end() ? size.end() : size.find(pt->second);
        if (sz == size.end())
          out.sharedKnown = false;
        else
          out.sharedBytes += sz->second;
      }
      break;
    default: break;
    }
    i += n;
  }
  return out;
}

namespace {
std::vector<uint32_t> read_spirv(const std::filesystem::path &spv) {
  std::ifstream in(spv, std::ios::binary);
  if (!in)
    throw Error("cannot open shader " + spv.string());
  std::vector<char> code((std::istreambuf_iterator<char>(in)), {});
  std::vector<uint32_t> words(code.size() / 4);
  std::memcpy(words.data(), code.data(), words.size() * 4);
  return words;
}
} // namespace

Gpu::Gpu(bool verbose) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "shifter-780m";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

  uint32_t n = 0;
  vkEnumeratePhysicalDevices(instance_, &n, nullptr);
  if (!n)
    throw Error("no Vulkan device");
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(instance_, &n, devs.data());
  phys_ = pick_device(devs);

  VkPhysicalDeviceShaderIntegerDotProductProperties dotp{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
  VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
                                         &dotp};
  VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
                                         &p12};
  VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p11};
  vkGetPhysicalDeviceProperties2(phys_, &props);
  info_.name = props.properties.deviceName;
  info_.vendor = props.properties.vendorID;
  info_.apiVersion = props.properties.apiVersion;
  if (info_.apiVersion < VK_API_VERSION_1_3)
    throw Error("Vulkan device '" + info_.name + "' offers Vulkan " +
                std::to_string(VK_API_VERSION_MAJOR(info_.apiVersion)) + "." +
                std::to_string(VK_API_VERSION_MINOR(info_.apiVersion)) +
                "; 1.3 is required (update the GPU driver, or pick another device with SHIFTER_GPU)");
  info_.driverName = p12.driverName;
  info_.driverInfo = p12.driverInfo;
  info_.maxPush = props.properties.limits.maxPushConstantsSize;
  info_.maxSharedMemory = props.properties.limits.maxComputeSharedMemorySize;
  info_.maxWorkGroupInvocations = props.properties.limits.maxComputeWorkGroupInvocations;
  info_.maxAllocation = p11.maxMemoryAllocationSize;
  info_.integerDot4x8Accelerated = dotp.integerDotProduct4x8BitPackedSignedAccelerated;
  tsPeriod_ = props.properties.limits.timestampPeriod;
  if (const char *ov = std::getenv("SHIFTER_ALLOW_OVER_LIMIT"); ov && ov[0] && ov[0] != '0')
    allowOverLimit_ = true;
  // Lower two limits to another driver's values, to exercise its code paths
  // on this one (AMD's Windows driver: 32768 B shared memory, 2048 MiB).
  if (const char *e = std::getenv("SHIFTER_MAX_SHARED_BYTES"); e && e[0])
    info_.maxSharedMemory = std::min<uint32_t>(info_.maxSharedMemory, uint32_t(std::strtoul(e, nullptr, 10)));
  if (const char *e = std::getenv("SHIFTER_MAX_ALLOC_MIB"); e && e[0])
    info_.maxAllocation = std::min<uint64_t>(info_.maxAllocation, std::strtoull(e, nullptr, 10) << 20);

  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, exts.data());
  std::vector<const char *> want;
  if (has_ext(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
    want.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    info_.cooperativeMatrix = true;
  }
  if (has_ext(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
    want.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  if (has_ext(exts, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
      has_ext(exts, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
    want.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    want.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    canExport_ = true;
  }
  if (const char *ds = std::getenv("SHIFTER_DUMP_STATS"); ds && ds[0] && ds[0] != '0')
    dumpStats_ = true;
  if (const char *di = std::getenv("SHIFTER_DUMP_ISA"); di && di[0])
    dumpIsaFilter_ = di;
  if ((dumpStats_ || !dumpIsaFilter_.empty()) &&
      has_ext(exts, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
    want.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    hasExecProps_ = true;
  }
  const char *prioExt = nullptr;
  if (has_ext(exts, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME))
    prioExt = VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
  else if (has_ext(exts, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME))
    prioExt = VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
  if (prioExt)
    want.push_back(prioExt);

  vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                        &budget};
  vkGetPhysicalDeviceMemoryProperties2(phys_, &mp2);
  if (std::getenv("SHIFTER_DUMP_ALLOC"))
    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i)
      std::fprintf(stderr, "memory type %u: flags 0x%x heap %u\n", i, unsigned(mem_.memoryTypes[i].propertyFlags),
                   mem_.memoryTypes[i].heapIndex);
  for (uint32_t i = 0; i < mem_.memoryHeapCount; ++i) {
    bool local = mem_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    (local ? info_.deviceLocalBytes : info_.hostBytes) += mem_.memoryHeaps[i].size;
    (local ? info_.deviceLocalBudget : info_.hostBudget) += budget.heapBudget[i];
    info_.heaps.push_back("heap " + std::to_string(i) + (local ? " device-local " : " host         ") +
                          gib(mem_.memoryHeaps[i].size) + ", budget " + gib(budget.heapBudget[i]) +
                          ", in use " + gib(budget.heapUsage[i]));
  }

  if (info_.cooperativeMatrix) {
    auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    uint32_t nc = 0;
    if (query && query(phys_, &nc, nullptr) == VK_SUCCESS && nc) {
      std::vector<VkCooperativeMatrixPropertiesKHR> combos(
          nc, VkCooperativeMatrixPropertiesKHR{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
      query(phys_, &nc, combos.data());
      for (uint32_t i = 0; i < nc; ++i) {
        const auto &m = combos[i];
        if (m.MSize != 16 || m.NSize != 16 || m.KSize != 16 || !(m.scope & VK_SCOPE_SUBGROUP_KHR))
          continue;
        if (m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
            m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
          info_.coopF16 = true;
        if (m.AType == VK_COMPONENT_TYPE_SINT8_KHR && m.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
            m.CType == VK_COMPONENT_TYPE_SINT32_KHR && m.ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
          info_.coopI8 = true;
      }
    }
  }

  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties2(phys_, &nq, nullptr);
  std::vector<VkQueueFamilyGlobalPriorityPropertiesKHR> qgp(
      nq, VkQueueFamilyGlobalPriorityPropertiesKHR{
              VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR});
  std::vector<VkQueueFamilyProperties2> qf2(nq);
  for (uint32_t i = 0; i < nq; ++i)
    qf2[i] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, prioExt ? &qgp[i] : nullptr};
  vkGetPhysicalDeviceQueueFamilyProperties2(phys_, &nq, qf2.data());

  const char *queueEnv = std::getenv("ENGINE_GPU_QUEUE");
  const bool preferGfx = queueEnv && std::strcmp(queueEnv, "gfx") == 0;
  uint32_t asyncFam = UINT32_MAX, gfxFam = UINT32_MAX, anyFam = UINT32_MAX;
  for (uint32_t i = 0; i < nq; ++i) {
    const auto &p = qf2[i].queueFamilyProperties;
    if (!(p.queueFlags & VK_QUEUE_COMPUTE_BIT))
      continue;
    if (anyFam == UINT32_MAX)
      anyFam = i;
    if ((p.queueFlags & VK_QUEUE_GRAPHICS_BIT) && gfxFam == UINT32_MAX)
      gfxFam = i;
    if (!(p.queueFlags & VK_QUEUE_GRAPHICS_BIT) && (p.queueFlags & VK_QUEUE_TRANSFER_BIT) &&
        p.timestampValidBits > 0 && asyncFam == UINT32_MAX)
      asyncFam = i;
  }
  family_ = preferGfx ? (gfxFam != UINT32_MAX ? gfxFam : anyFam)
                      : (asyncFam != UINT32_MAX ? asyncFam
                                                : (gfxFam != UINT32_MAX ? gfxFam : anyFam));
  if (family_ == UINT32_MAX)
    throw Error("no compute queue");
  const auto &famProps = qf2[family_].queueFamilyProperties;
  const bool isAsyncCompute = !(famProps.queueFlags & VK_QUEUE_GRAPHICS_BIT);

  // Name what is missing instead of letting vkCreateDevice fail with
  // VK_ERROR_FEATURE_NOT_PRESENT.
  VkPhysicalDeviceVulkan13Features a13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features a12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &a13};
  VkPhysicalDeviceVulkan11Features a11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &a12};
  VkPhysicalDeviceFeatures2 a2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &a11};
  vkGetPhysicalDeviceFeatures2(phys_, &a2);
  const VkPhysicalDeviceFeatures &availFeats = a2.features;
  {
    std::string missing;
    auto need = [&](VkBool32 have, const char *name) {
      if (!have)
        missing += std::string(missing.empty() ? "" : ", ") + name;
    };
    need(availFeats.shaderInt64, "shaderInt64");
    need(availFeats.shaderInt16, "shaderInt16");
    need(availFeats.shaderFloat64, "shaderFloat64");
    need(a11.storageBuffer16BitAccess, "storageBuffer16BitAccess");
    need(a12.bufferDeviceAddress, "bufferDeviceAddress");
    need(a12.storageBuffer8BitAccess, "storageBuffer8BitAccess");
    need(a12.shaderInt8, "shaderInt8");
    need(a12.shaderFloat16, "shaderFloat16");
    need(a12.scalarBlockLayout, "scalarBlockLayout");
    need(a12.vulkanMemoryModel, "vulkanMemoryModel");
    need(a13.synchronization2, "synchronization2");
    need(a13.subgroupSizeControl, "subgroupSizeControl");
    need(a13.computeFullSubgroups, "computeFullSubgroups");
    need(a13.shaderIntegerDotProduct, "shaderIntegerDotProduct");
    need(a13.maintenance4, "maintenance4");
    if (!missing.empty())
      throw Error("Vulkan device '" + info_.name + "' lacks required features: " + missing +
                  " (update the GPU driver, or pick another device with SHIFTER_GPU)");
  }
  info_.sparseBuffer = availFeats.sparseBinding && availFeats.sparseResidencyBuffer &&
                       (famProps.queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);

  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR execProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
  execProps.pipelineExecutableInfo = VK_TRUE;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  coop.cooperativeMatrix = VK_TRUE;
  void *tail = nullptr;
  if (hasExecProps_) {
    execProps.pNext = tail;
    tail = &execProps;
  }
  if (info_.cooperativeMatrix) {
    coop.pNext = tail;
    tail = &coop;
  }
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  f13.pNext = tail;
  f13.synchronization2 = VK_TRUE;
  f13.subgroupSizeControl = VK_TRUE;
  f13.computeFullSubgroups = VK_TRUE;
  f13.shaderIntegerDotProduct = VK_TRUE;
  f13.maintenance4 = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
  f12.bufferDeviceAddress = VK_TRUE;
  f12.storageBuffer8BitAccess = VK_TRUE;
  f12.shaderInt8 = VK_TRUE;
  f12.shaderFloat16 = VK_TRUE;
  f12.scalarBlockLayout = VK_TRUE;
  f12.vulkanMemoryModel = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
  f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
  f2.features.shaderInt64 = VK_TRUE;
  f2.features.shaderInt16 = VK_TRUE;
  f2.features.shaderFloat64 = VK_TRUE;
  if (info_.sparseBuffer) {
    f2.features.sparseBinding = VK_TRUE;
    f2.features.sparseResidencyBuffer = VK_TRUE;
  }

  const char *prioEnv = std::getenv("ENGINE_GPU_PRIORITY");
  const bool wantMedium =
      prioEnv && (std::strcmp(prioEnv, "medium") == 0 || std::strcmp(prioEnv, "normal") == 0);
  bool useLowPrio = false;
  if (prioExt && !wantMedium) {
    for (uint32_t j = 0; j < qgp[family_].priorityCount; ++j)
      if (qgp[family_].priorities[j] == VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR)
        useLowPrio = true;
  }
  VkDeviceQueueGlobalPriorityCreateInfoKHR gpci{
      VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR};
  gpci.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;

  float prio = useLowPrio ? 0.0f : 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                              useLowPrio ? &gpci : nullptr};
  qci.queueFamilyIndex = family_;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = uint32_t(want.size());
  dci.ppEnabledExtensionNames = want.data();
  info_.asyncCompute = isAsyncCompute;
  info_.lowPriority = useLowPrio;
  check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice");
  vkGetDeviceQueue(device_, family_, 0, &queue_);
  if (canExport_)
    getMemoryFd_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
  if (hasExecProps_) {
    getExecProps_ = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
    getExecStats_ = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
    getExecIRs_ = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableInternalRepresentationsKHR"));
  }

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = family_;
  check(vkCreateCommandPool(device_, &pci, nullptr, &pool_), "vkCreateCommandPool");
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool_;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 2;
  VkCommandBuffer cbs[2] = {};
  check(vkAllocateCommandBuffers(device_, &cai, cbs), "vkAllocateCommandBuffers");
  cmdMain_ = cbs[0];
  cmdAux_ = cbs[1];
  cmd_ = cmdMain_;
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  check(vkCreateFence(device_, &fci, nullptr, &fence_), "vkCreateFence");

  for (int i = 0; i < 5; ++i) {
    VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT, 0, layoutPush_[i]};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &r;
    if (layoutPush_[i] <= info_.maxPush)
      check(vkCreatePipelineLayout(device_, &lci, nullptr, &layouts_[i]), "vkCreatePipelineLayout");
  }
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpi.queryCount = maxTimestamps;
  check(vkCreateQueryPool(device_, &qpi, nullptr, &timestamps_), "vkCreateQueryPool");
  if (const char *e = std::getenv("SHIFTER_PROBE_MEM"); e && e[0])
    probeDir_ = e;
  if (const char *e = std::getenv("SHIFTER_PROFILE"); e && e[0] && e[0] != '0') {
    qpi.queryCount = maxProfile;
    check(vkCreateQueryPool(device_, &qpi, nullptr, &prof_), "vkCreateQueryPool(profile)");
    profile_ = true;
  }

  // Persistent disk pipeline cache (speeds up shader creation across runs).
  {
    if (auto dir = plat::cache_dir(); !dir.empty())
      pipeCachePath_ = dir / "pipeline.cache";
    std::vector<char> cacheBytes;
    if (!pipeCachePath_.empty()) {
      std::ifstream cin(pipeCachePath_, std::ios::binary);
      if (cin)
        cacheBytes.assign((std::istreambuf_iterator<char>(cin)), {});
    }
    pipeCacheInitSize_ = cacheBytes.size();
    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pcci.initialDataSize = cacheBytes.size();
    pcci.pInitialData = cacheBytes.empty() ? nullptr : cacheBytes.data();
    if (vkCreatePipelineCache(device_, &pcci, nullptr, &pipeCache_) != VK_SUCCESS)
      pipeCache_ = VK_NULL_HANDLE;
  }

  staging_ = alloc_host(stagingBytes, "staging");
  if (verbose)
    std::fprintf(stderr,
                 "vk: %s, device-local %.2f GiB (budget %.2f), host %.2f GiB (budget %.2f), "
                 "int8 dot accelerated %d, cooperative matrix %d, sparse %d, push %u, "
                 "shared %u B, max alloc %.2f GiB, queue %s (prio %s)\n",
                 info_.name.c_str(), info_.deviceLocalBytes / 1073741824.0,
                 info_.deviceLocalBudget / 1073741824.0, info_.hostBytes / 1073741824.0,
                 info_.hostBudget / 1073741824.0, info_.integerDot4x8Accelerated,
                 info_.cooperativeMatrix, info_.sparseBuffer, info_.maxPush,
                 info_.maxSharedMemory, info_.maxAllocation / 1073741824.0,
                 isAsyncCompute ? "async-compute" : "gfx", useLowPrio ? "low" : "medium");
}

Gpu::~Gpu() {
  if (!device_)
    return;
  vkDeviceWaitIdle(device_);
  if (pipeCache_) {
    if (!pipeCachePath_.empty()) {
      std::size_t sz = 0;
      if (vkGetPipelineCacheData(device_, pipeCache_, &sz, nullptr) == VK_SUCCESS &&
          sz > 0 && sz != pipeCacheInitSize_) {
        std::vector<char> data(sz);
        if (vkGetPipelineCacheData(device_, pipeCache_, &sz, data.data()) == VK_SUCCESS) {
          std::error_code ec;
          std::filesystem::create_directories(pipeCachePath_.parent_path(), ec);
          auto tmp = pipeCachePath_;
          tmp += ".tmp";
          std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
          if (out.write(data.data(), std::streamsize(sz))) {
            out.close();
            std::filesystem::rename(tmp, pipeCachePath_, ec);
          }
        }
      }
    }
    vkDestroyPipelineCache(device_, pipeCache_, nullptr);
  }
  free(staging_);
  for (auto p : pipelines_)
    vkDestroyPipeline(device_, p, nullptr);
  for (auto m : modules_)
    vkDestroyShaderModule(device_, m, nullptr);
  for (auto l : layouts_)
    if (l)
      vkDestroyPipelineLayout(device_, l, nullptr);
  if (profile_) {
    std::vector<std::pair<std::string, ProfAcc>> rows(profAcc_.begin(), profAcc_.end());
    std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.second.ns > b.second.ns; });
    double total = 0;
    for (auto &r : rows) total += r.second.ns;
    std::fprintf(stderr, "kernel profile (a barrier after every dispatch; %.1f ms in total):\n", total / 1e6);
    for (auto &r : rows)
      std::fprintf(stderr, "  %-34s %10.1f ms %5.1f%% %8llu calls\n", r.first.c_str(), r.second.ns / 1e6,
                   total > 0 ? 100.0 * r.second.ns / total : 0.0, static_cast<unsigned long long>(r.second.calls));
    vkDestroyQueryPool(device_, prof_, nullptr);
  }
  vkDestroyQueryPool(device_, timestamps_, nullptr);
  vkDestroyFence(device_, fence_, nullptr);
  vkDestroyCommandPool(device_, pool_, nullptr);
  vkDestroyDevice(device_, nullptr);
  vkDestroyInstance(instance_, nullptr);
}

uint32_t Gpu::find_memory(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
  for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
    auto f = mem_.memoryTypes[i].propertyFlags;
    if ((bits & (1u << i)) && (f & want) == want && !(f & avoid))
      return i;
  }
  return UINT32_MAX;
}

Buffer Gpu::make(std::size_t bytes, VkMemoryPropertyFlags props, uint32_t type, const char *what,
                 bool exportable) {
  Buffer b;
  b.size = bytes;
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, exportable ? &ext : nullptr};
  bci.size = bytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), what);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device_, b.buffer, &req);
  if (type == UINT32_MAX)
    type = find_memory(req.memoryTypeBits, props, 0);
  if (type == UINT32_MAX)
    throw Error(std::string("no memory type for ") + what);
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, exportable ? &exp : nullptr};
  flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  VkResult r = vkAllocateMemory(device_, &mai, nullptr, &b.memory);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(device_, b.buffer, nullptr);
    b.buffer = VK_NULL_HANDLE;
    return b;
  }
  check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), what);
  VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  ai.buffer = b.buffer;
  b.address = vkGetBufferDeviceAddress(device_, &ai);
  allocLog_.push_back({what, b.address, bytes, type});
  if (std::getenv("SHIFTER_DUMP_ALLOC"))
    std::fprintf(stderr, "alloc %-22s %10.1f MiB  type %u (flags 0x%x) heap %u  addr 0x%llx\n", what,
                 double(bytes) / 1048576.0, type, unsigned(mem_.memoryTypes[type].propertyFlags),
                 mem_.memoryTypes[type].heapIndex, static_cast<unsigned long long>(b.address));
  if (mem_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
    check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
  allocated_ += bytes;
  return b;
}

VkDeviceMemory Gpu::alloc_slab(uint64_t bytes, uint32_t typeBits, uint32_t preferred,
                               const char *what) {
  VkMemoryAllocateFlagsInfo mafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &mafi};
  mai.allocationSize = bytes;
  VkDeviceMemory slab = VK_NULL_HANDLE;
  VkResult r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
  // The preferred type first; when its heap is full (a small dedicated
  // segment on an APU under Windows), any other type the buffer accepts.
  for (uint32_t pass = 0; pass < 2 && r != VK_SUCCESS; ++pass)
    for (uint32_t t = 0; t < mem_.memoryTypeCount && r != VK_SUCCESS; ++t) {
      if (!(typeBits & (1u << t)) || (pass == 0) != (t == preferred))
        continue;
      mai.memoryTypeIndex = t;
      r = vkAllocateMemory(device_, &mai, nullptr, &slab);
      if (r == VK_SUCCESS && std::getenv("SHIFTER_DUMP_ALLOC"))
        std::fprintf(stderr, "slab  %-22s %10.1f MiB  type %u (flags 0x%x) heap %u\n", what,
                     double(bytes) / 1048576.0, t, unsigned(mem_.memoryTypes[t].propertyFlags),
                     mem_.memoryTypes[t].heapIndex);
    }
  if (r != VK_SUCCESS)
    throw Error(std::string("out of GPU memory allocating ") + what + " (" +
                std::to_string(bytes >> 20) + " MiB)");
  return slab;
}

// A buffer larger than the driver's maxMemoryAllocationSize (2 GiB on AMD's
// Windows driver, about 4 GiB on RADV): one sparse-binding buffer, fully bound
// up front to several allocations. Shaders address it like any other buffer.
Buffer Gpu::alloc_chunked(std::size_t bytes, const char *what) {
  Buffer b;
  b.size = bytes;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT;
  bci.size = bytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), what);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device_, b.buffer, &req);
  uint32_t t = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
  const uint64_t align = std::max<uint64_t>(req.alignment, 1);
  const uint64_t chunk = std::min<uint64_t>(info_.maxAllocation, 1ull << 30) / align * align;
  if (t == UINT32_MAX || chunk == 0) {
    vkDestroyBuffer(device_, b.buffer, nullptr);
    throw Error(std::string("no memory type for ") + what);
  }
  std::vector<VkSparseMemoryBind> binds;
  try {
    for (uint64_t off = 0; off < req.size; off += chunk) {
      VkSparseMemoryBind bind{};
      bind.resourceOffset = off;
      bind.size = std::min<uint64_t>(chunk, req.size - off);
      bind.memory = alloc_slab(bind.size, req.memoryTypeBits, t, what);
      b.sparseSlabs.push_back(bind.memory);
      binds.push_back(bind);
    }
  } catch (...) {
    for (auto m : b.sparseSlabs)
      vkFreeMemory(device_, m, nullptr);
    vkDestroyBuffer(device_, b.buffer, nullptr);
    throw;
  }
  VkSparseBufferMemoryBindInfo bbi{};
  bbi.buffer = b.buffer;
  bbi.bindCount = uint32_t(binds.size());
  bbi.pBinds = binds.data();
  VkBindSparseInfo bsi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
  bsi.bufferBindCount = 1;
  bsi.pBufferBinds = &bbi;
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  check(vkQueueBindSparse(queue_, 1, &bsi, fence_), "vkQueueBindSparse");
  check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  ai.buffer = b.buffer;
  b.address = vkGetBufferDeviceAddress(device_, &ai);
  b.sparseCommitted = bytes;
  allocated_ += bytes;
  allocLog_.push_back({what, b.address, bytes, t});
  return b;
}

Buffer Gpu::alloc(std::size_t bytes, const char *what) {
  bytes = (bytes + 255) & ~std::size_t(255);
  if (info_.maxAllocation && bytes > info_.maxAllocation) {
    if (!info_.sparseBuffer)
      throw Error(std::string(what) + " needs " + gib(bytes) + " in one piece but this driver allows " +
                  gib(info_.maxAllocation) + " per allocation and has no sparse binding");
    return alloc_chunked(bytes, what);
  }
  Buffer b = make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, UINT32_MAX, what);
  if (!b.buffer) {
    // Device-local heap is full: GTT (host-visible) memory is the same DRAM on an APU.
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what);
  }
  if (!b.buffer)
    throw Error(std::string("out of GPU memory allocating ") + what + " (" +
                std::to_string(bytes >> 20) + " MiB)");
  return b;
}

Buffer Gpu::alloc_exportable(std::size_t bytes, const char *what) {
  if (!canExport_)
    throw Error("dma-buf export not supported by this Vulkan driver");
  bytes = (bytes + 4095) & ~std::size_t(4095);
  Buffer b = make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, UINT32_MAX, what, true);
  if (!b.buffer)
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what, true);
  if (!b.buffer)
    throw Error(std::string("out of GPU memory allocating ") + what);
  return b;
}

int Gpu::export_fd(const Buffer &b) {
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = b.memory;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd = -1;
  check(getMemoryFd_(device_, &gi, &fd), "vkGetMemoryFdKHR");
  return fd;
}

Buffer Gpu::alloc_host(std::size_t bytes, const char *what) {
  bytes = (bytes + 255) & ~std::size_t(255);
  Buffer b = make(bytes,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                  UINT32_MAX, what);
  if (!b.buffer)
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what);
  if (!b.buffer)
    throw Error(std::string("out of host memory allocating ") + what);
  return b;
}

Buffer Gpu::alloc_sparse(std::size_t virtualBytes, const char *what) {
  Buffer b;
  b.size = virtualBytes;
  b.sparse = true;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
  bci.size = virtualBytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), what);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device_, b.buffer, &req);
  uint32_t t = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  if (t == UINT32_MAX)
    t = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
  if (t == UINT32_MAX) {
    vkDestroyBuffer(device_, b.buffer, nullptr);
    throw Error(std::string("no device-local sparse memory type for ") + what);
  }
  b.sparseMemType = t;
  b.sparseTypeBits = req.memoryTypeBits;
  b.sparseAlign = req.alignment;
  VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  ai.buffer = b.buffer;
  b.address = vkGetBufferDeviceAddress(device_, &ai);
  return b;
}

void Gpu::bind_sparse_slices(Buffer &b, uint32_t nSlices, uint64_t sliceStride,
                             uint64_t oldOff, uint64_t newOff, const char *what) {
  if (!b.sparse || newOff <= oldOff)
    return;
  const uint64_t perSlice = newOff - oldOff;
  if ((sliceStride % b.sparseAlign) != 0 || (oldOff % b.sparseAlign) != 0 ||
      (perSlice % b.sparseAlign) != 0)
    throw Error(std::string("unaligned sparse bind for ") + what);
  const uint64_t slabBytes = uint64_t(nSlices) * perSlice;
  VkDeviceMemory slab = alloc_slab(slabBytes, b.sparseTypeBits, b.sparseMemType, what);

  std::vector<VkSparseMemoryBind> binds(nSlices);
  for (uint32_t s = 0; s < nSlices; ++s) {
    binds[s].resourceOffset = uint64_t(s) * sliceStride + oldOff;
    binds[s].size = perSlice;
    binds[s].memory = slab;
    binds[s].memoryOffset = uint64_t(s) * perSlice;
    binds[s].flags = 0;
  }
  VkSparseBufferMemoryBindInfo bbi{};
  bbi.buffer = b.buffer;
  bbi.bindCount = nSlices;
  bbi.pBinds = binds.data();
  VkBindSparseInfo bsi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
  bsi.bufferBindCount = 1;
  bsi.pBufferBinds = &bbi;
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  check(vkQueueBindSparse(queue_, 1, &bsi, fence_), "vkQueueBindSparse");
  check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  // The zero-fill below submits with fence_ again, which must be unsignaled:
  // left signaled, its wait returns at once and the fill races what follows.
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  // Zero newly bound physical pages so uninitialized VRAM (e.g. NaNs) can never
  // enter WMMA tiles or readback paths.
  begin();
  for (uint32_t s = 0; s < nSlices; ++s)
    vkCmdFillBuffer(cmd_, b.buffer, uint64_t(s) * sliceStride + oldOff, perSlice, 0);
  submit_wait();
  b.sparseSlabs.push_back(slab);
  b.sparseCommitted += slabBytes;
  allocated_ += slabBytes;
}

void Gpu::free(Buffer &b) {
  if (!b.buffer)
    return;
  if (b.map)
    vkUnmapMemory(device_, b.memory);
  vkDestroyBuffer(device_, b.buffer, nullptr);
  if (b.sparse || !b.sparseSlabs.empty()) { // paged KV, or a chunked large buffer
    for (auto m : b.sparseSlabs)
      vkFreeMemory(device_, m, nullptr);
    allocated_ -= b.sparseCommitted;
  } else {
    vkFreeMemory(device_, b.memory, nullptr);
    allocated_ -= b.size;
  }
  b = Buffer{};
}

void Gpu::begin() {
  if (recording_)
    throw Error("begin() while recording");
  cmd_ = cmdMain_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  vkCmdResetQueryPool(cmd_, timestamps_, 0, maxTimestamps);
  recording_ = true;
  prof_begin();
}

void Gpu::begin_aux() {
  if (recording_)
    throw Error("begin_aux() while recording");
  cmd_ = cmdAux_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  vkCmdResetQueryPool(cmd_, timestamps_, 0, maxTimestamps);
  recording_ = true;
  prof_begin();
}

void Gpu::submit_aux() {
  check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
  recording_ = false;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit(aux)");
}

void Gpu::begin_cont() {
  if (recording_)
    throw Error("begin_cont() while recording");
  cmd_ = cmdMain_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  recording_ = true;
  barrier();
}

void Gpu::submit() {
  check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
  recording_ = false;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
}

void Gpu::wait() {
  check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  prof_collect();
  if (!probeDir_.empty() && sawDispatch_ && !probed_) {
    probed_ = true;
    probe_memory();
  }
}

void Gpu::probe_memory() {
  struct Push { uint64_t buf, outp; uint32_t stride, pad; };
  const bool wasProfiling = profile_;
  profile_ = false;
  Pipeline pipe = pipeline(std::filesystem::path(probeDir_) / "mem_probe.spv", sizeof(Push));
  const uint64_t wgBytes = 256 * 64, pieceMax = 256ull << 20;
  Buffer out = alloc(pieceMax / wgBytes * 4, "probe out");
  const std::vector<AllocRec> log = allocLog_;
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpi.queryCount = 2;
  VkQueryPool qp = VK_NULL_HANDLE;
  check(vkCreateQueryPool(device_, &qpi, nullptr, &qp), "vkCreateQueryPool(probe)");
  double best = 0;
  struct Row { std::string what; uint64_t off; uint64_t bytes; double rate; uint32_t type; double pageNs; };
  std::vector<Row> rows;
  for (const AllocRec &a : log) {
    if (a.bytes < (4ull << 20) || a.address == out.address || !a.address)
      continue;
    for (uint64_t off = 0; off + (4ull << 20) <= a.bytes; off += pieceMax) {
      const uint64_t piece = std::min(pieceMax, a.bytes - off) / wgBytes * wgBytes;
      const int reps = int(std::max<uint64_t>(4, (512ull << 20) / piece));
      double res[2] = {0, 0};
      for (int mode = 0; mode < 2; ++mode) {
      // mode 0: streaming read. mode 1: 64 B from every 4 KiB page, which
      // costs a page-table lookup per read when the pages are not contiguous.
      const uint32_t stride = mode ? 4096u : 64u;
      const uint32_t groups = uint32_t(piece / (256ull * stride));
      if (!groups) continue;
      Push p{a.address + off, out.address, stride, 0};
      // Own query pool and no begin(): the caller may still have to read the
      // timestamps of the submission that triggered the probe.
      cmd_ = cmdMain_;
      check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
      recording_ = true;
      vkCmdResetQueryPool(cmd_, qp, 0, 2);
      dispatch(pipe, p, groups);
      barrier();
      vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
      for (int r = 0; r < reps; ++r) {
        dispatch(pipe, p, groups);
        barrier();
      }
      vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
      submit();
      check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
      check(vkResetFences(device_, 1, &fence_), "vkResetFences");
      uint64_t raw[2] = {};
      check(vkGetQueryPoolResults(device_, qp, 0, 2, sizeof(raw), raw, 8,
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
            "vkGetQueryPoolResults(probe)");
      const double ms = double(raw[1] - raw[0]) * tsPeriod_ / 1e6 / reps;
      res[mode] = mode ? ms * 1e6 / (double(groups) * 256.0) : double(piece) / (ms * 1e6);
      }
      rows.push_back({a.what, off, piece, res[0], a.type, res[1]});
      best = std::max(best, rows.back().rate);
    }
  }
  uint64_t slow = 0, total = 0;
  for (const Row &r : rows) {
    total += r.bytes;
    if (r.rate < 0.75 * best)
      slow += r.bytes;
    std::fprintf(stderr, "probe %-24s +%6llu MiB %6llu MiB  type %u  %5.1f GB/s  %6.2f ns/page%s\n", r.what.c_str(),
                 static_cast<unsigned long long>(r.off >> 20), static_cast<unsigned long long>(r.bytes >> 20),
                 r.type, r.rate, r.pageNs, r.rate < 0.75 * best ? "  SLOW" : "");
  }
  std::fprintf(stderr, "probe: fastest %.1f GB/s; %.2f of %.2f GiB reads below 75%% of that\n", best,
               double(slow) / 1073741824.0, double(total) / 1073741824.0);
  vkDestroyQueryPool(device_, qp, nullptr);
  free(out);
  profile_ = wasProfiling;
}

void Gpu::prof_begin() {
  if (!profile_)
    return;
  prof_collect(); // anything a caller submitted without wait()
  vkCmdResetQueryPool(cmd_, prof_, 0, maxProfile);
  profN_ = 0;
  profLabel_.clear();
  prof_mark("");
}

void Gpu::prof_mark(const std::string &label) {
  if (!profile_ || profN_ >= maxProfile)
    return;
  if (!label.empty())
    barrier();
  vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, prof_, profN_++);
  profLabel_.push_back(label);
}

void Gpu::prof_collect() {
  if (!profile_ || profN_ < 2) {
    profN_ = 0;
    profLabel_.clear();
    return;
  }
  std::vector<uint64_t> raw(profN_);
  check(vkGetQueryPoolResults(device_, prof_, 0, profN_, profN_ * 8, raw.data(), 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
        "vkGetQueryPoolResults(profile)");
  for (uint32_t i = 1; i < profN_; ++i) {
    auto &a = profAcc_[profLabel_[i]];
    a.ns += double(raw[i] - raw[i - 1]) * tsPeriod_;
    ++a.calls;
  }
  profN_ = 0;
  profLabel_.clear();
}

void Gpu::submit_wait() {
  submit();
  wait();
}

void Gpu::barrier() {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                     VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                     VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cmd_, &di);
}

void Gpu::host_barrier() {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cmd_, &di);
}

void Gpu::copy(const Buffer &src, std::size_t so, const Buffer &dst, std::size_t dof, std::size_t n) {
  VkBufferCopy c{so, dof, n};
  vkCmdCopyBuffer(cmd_, src.buffer, dst.buffer, 1, &c);
}

void Gpu::upload(const Buffer &dst, std::size_t offset, const void *src, std::size_t n) {
  if (dst.map) {
    if (!plat::read_uncached(static_cast<char *>(dst.map) + offset, src, n))
      std::memcpy(static_cast<char *>(dst.map) + offset, src, n);
    return;
  }
  auto *p = static_cast<const char *>(src);
  while (n) {
    std::size_t step = std::min(n, staging_.size);
    // Weights come from a mapped model file: on Windows read them from the
    // file itself so the model does not also fill the file cache.
    if (!plat::read_uncached(staging_.map, p, step))
      std::memcpy(staging_.map, p, step);
    begin();
    copy(staging_, 0, dst, offset, step);
    submit_wait();
    p += step;
    offset += step;
    n -= step;
  }
}

void Gpu::download(const Buffer &src, std::size_t offset, void *dst, std::size_t n) {
  if (src.map) {
    std::memcpy(dst, static_cast<const char *>(src.map) + offset, n);
    return;
  }
  auto *p = static_cast<char *>(dst);
  while (n) {
    std::size_t step = std::min(n, staging_.size);
    begin();
    copy(src, offset, staging_, 0, step);
    host_barrier();
    submit_wait();
    std::memcpy(p, staging_.map, step);
    p += step;
    offset += step;
    n -= step;
  }
}

void Gpu::fill_zero(const Buffer &dst) {
  begin();
  vkCmdFillBuffer(cmd_, dst.buffer, 0, VK_WHOLE_SIZE, 0);
  submit_wait();
}

void Gpu::fill_zero_slices(const Buffer &dst, uint32_t nSlices, uint64_t sliceStride,
                           uint64_t sliceBytes) {
  if (sliceBytes == 0)
    return;
  begin();
  for (uint32_t s = 0; s < nSlices; ++s)
    vkCmdFillBuffer(cmd_, dst.buffer, uint64_t(s) * sliceStride, sliceBytes, 0);
  submit_wait();
}

Pipeline Gpu::pipeline(const std::filesystem::path &spv, uint32_t pushBytes,
                       std::vector<uint32_t> specialization) {
  const std::vector<uint32_t> code = read_spirv(spv);
  const std::string spvName = spv.filename().string();
  {
    // The kernels are sized for RADV's limits. Another driver for the same
    // GPU may allow less; running past a limit is undefined behaviour, so
    // refuse unless SHIFTER_ALLOW_OVER_LIMIT=1 asks to try it anyway.
    const ShaderNeeds needs = shader_needs(code, specialization);
    std::string problem;
    if (needs.cooperativeMatrix && !info_.cooperativeMatrix)
      throw Error(spvName + " needs VK_KHR_cooperative_matrix, which '" + info_.name +
                  "' does not offer with this driver");
    if (needs.sharedBytes > info_.maxSharedMemory)
      problem = "declares " + std::to_string(needs.sharedBytes) +
                " B of workgroup shared memory but the driver allows " +
                std::to_string(info_.maxSharedMemory) + " B (maxComputeSharedMemorySize)";
    else if (needs.invocations > info_.maxWorkGroupInvocations)
      problem = "has " + std::to_string(needs.invocations) +
                " invocations per workgroup but the driver allows " +
                std::to_string(info_.maxWorkGroupInvocations);
    if (!problem.empty()) {
      if (!allowOverLimit_)
        throw Error(spvName + " " + problem +
                    ". Run `engine --doctor` for the full list; SHIFTER_ALLOW_OVER_LIMIT=1 creates the "
                    "pipeline anyway (outside the Vulkan spec, check results with --check-decode)");
      std::fprintf(stderr, "vk: warning: %s %s; continuing (SHIFTER_ALLOW_OVER_LIMIT)\n",
                   spvName.c_str(), problem.c_str());
    }
  }
  VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  sci.codeSize = code.size() * 4;
  sci.pCode = code.data();
  VkShaderModule module;
  check(vkCreateShaderModule(device_, &sci, nullptr, &module), spvName.c_str());
  modules_.push_back(module);

  int bucket = 0;
  while (bucket < 5 && layoutPush_[bucket] < pushBytes)
    ++bucket;
  if (bucket == 5 || !layouts_[bucket])
    throw Error("push constants too large for " + spv.string());

  std::vector<VkSpecializationMapEntry> entries;
  for (uint32_t i = 0; i < specialization.size(); ++i)
    entries.push_back({i, i * 4, 4});
  VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(),
                            specialization.size() * 4, specialization.data()};

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sub{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  sub.requiredSubgroupSize = 32;
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  bool wantIsa = hasExecProps_ && !dumpIsaFilter_.empty() &&
                 (dumpIsaFilter_ == "*" || spvName.find(dumpIsaFilter_) != std::string::npos);
  if (hasExecProps_ && (dumpStats_ || wantIsa)) {
    cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    if (wantIsa)
      cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
  }
  cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sub};
  cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = module;
  cpi.stage.pName = "main";
  cpi.stage.pSpecializationInfo = entries.empty() ? nullptr : &spec;
  cpi.layout = layouts_[bucket];
  Pipeline p;
  VkPipelineCache cache = (hasExecProps_ && (dumpStats_ || wantIsa)) ? VK_NULL_HANDLE : pipeCache_;
  check(vkCreateComputePipelines(device_, cache, 1, &cpi, nullptr, &p.pipeline),
        spvName.c_str());
  pipelines_.push_back(p.pipeline);
  p.push = pushBytes;
  p.name = spvName;
  p.label = spvName;
  for (std::size_t i = 0; i < specialization.size(); ++i)
    p.label += (i ? "," : "{") + std::to_string(specialization[i]) + (i + 1 == specialization.size() ? "}" : "");
  p.layout = layouts_[bucket];
  if (hasExecProps_ && (dumpStats_ || wantIsa))
    dump_pipeline_info(p.pipeline, p.name, specialization);
  return p;
}

void Gpu::dump_pipeline_info(VkPipeline pipe, const std::string &name,
                             const std::vector<uint32_t> &spec) const {
  if (!getExecProps_ || !getExecStats_)
    return;
  VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
  pi.pipeline = pipe;
  uint32_t ne = 0;
  if (getExecProps_(device_, &pi, &ne, nullptr) != VK_SUCCESS || ne == 0)
    return;
  std::vector<VkPipelineExecutablePropertiesKHR> props(
      ne, VkPipelineExecutablePropertiesKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
  if (getExecProps_(device_, &pi, &ne, props.data()) != VK_SUCCESS)
    return;
  std::string label = name;
  if (!spec.empty()) {
    label += "[";
    for (size_t i = 0; i < spec.size(); ++i) {
      if (i) label += ",";
      label += std::to_string(spec[i]);
    }
    label += "]";
  }
  for (uint32_t ei = 0; ei < ne; ++ei) {
    VkPipelineExecutableInfoKHR eiInfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
    eiInfo.pipeline = pipe;
    eiInfo.executableIndex = ei;
    uint32_t ns = 0;
    if (getExecStats_(device_, &eiInfo, &ns, nullptr) == VK_SUCCESS && ns > 0) {
      std::vector<VkPipelineExecutableStatisticKHR> st(
          ns, VkPipelineExecutableStatisticKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
      if (getExecStats_(device_, &eiInfo, &ns, st.data()) == VK_SUCCESS) {
        std::fprintf(stderr, "pipe-stats %-34s sg=%2u", label.c_str(), props[ei].subgroupSize);
        for (auto &s : st) {
          switch (s.format) {
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            std::fprintf(stderr, " | %s=%lld", s.name, static_cast<long long>(s.value.i64));
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
            std::fprintf(stderr, " | %s=%llu", s.name, static_cast<unsigned long long>(s.value.u64));
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            std::fprintf(stderr, " | %s=%.2f", s.name, s.value.f64);
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            std::fprintf(stderr, " | %s=%u", s.name, s.value.b32);
            break;
          default:
            break;
          }
        }
        std::fprintf(stderr, "\n");
      }
    }
    bool wantIsa = !dumpIsaFilter_.empty() &&
                   (dumpIsaFilter_ == "*" || name.find(dumpIsaFilter_) != std::string::npos);
    if (wantIsa && getExecIRs_) {
      uint32_t nr = 0;
      if (getExecIRs_(device_, &eiInfo, &nr, nullptr) == VK_SUCCESS && nr > 0) {
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(
            nr, VkPipelineExecutableInternalRepresentationKHR{
                    VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        if (getExecIRs_(device_, &eiInfo, &nr, irs.data()) == VK_SUCCESS) {
          for (auto &r : irs) {
            if (!r.isText || r.dataSize == 0) continue;
            if (std::strstr(r.name, "Disassembly") == nullptr &&
                std::strstr(r.name, "Assembly") == nullptr && std::strstr(r.name, "ISA") == nullptr)
              continue;
            std::string buf(r.dataSize, '\0');
            r.pData = buf.data();
            if (getExecIRs_(device_, &eiInfo, &nr, irs.data()) == VK_SUCCESS) {
              std::fprintf(stderr, "=== ISA %s (%s) ===\n%s\n", label.c_str(), r.name, buf.c_str());
            }
            break;
          }
        }
      }
    }
  }
}

int Gpu::doctor(const std::filesystem::path &spvDir, std::FILE *out) const {
  std::fprintf(out, "device    %s (vendor 0x%04x)\n", info_.name.c_str(), info_.vendor);
  std::fprintf(out, "driver    %s %s, Vulkan %u.%u.%u\n", info_.driverName.c_str(),
               info_.driverInfo.c_str(), VK_API_VERSION_MAJOR(info_.apiVersion),
               VK_API_VERSION_MINOR(info_.apiVersion), VK_API_VERSION_PATCH(info_.apiVersion));
  for (const auto &h : info_.heaps)
    std::fprintf(out, "memory    %s\n", h.c_str());
  std::fprintf(out, "limits    shared memory %u B, one allocation %s, push constants %u B, "
                    "%u invocations per workgroup\n",
               info_.maxSharedMemory, gib(info_.maxAllocation).c_str(), info_.maxPush,
               info_.maxWorkGroupInvocations);
  std::fprintf(out, "matrices  VK_KHR_cooperative_matrix %s, FP16 16x16x16 %s, INT8 16x16x16 %s\n",
               info_.cooperativeMatrix ? "yes" : "NO", info_.coopF16 ? "yes" : "NO",
               info_.coopI8 ? "yes" : "NO");
  std::fprintf(out, "queue     %s, %s priority; sparse paged KV %s; packed INT8 dot %s\n",
               info_.asyncCompute ? "async compute" : "graphics", info_.lowPriority ? "low" : "medium",
               info_.sparseBuffer ? "yes" : "NO (KV is allocated up front)",
               info_.integerDot4x8Accelerated ? "accelerated" : "not accelerated");

  std::vector<std::filesystem::path> files;
  std::error_code ec;
  for (const auto &e : std::filesystem::directory_iterator(spvDir, ec))
    if (e.path().extension() == ".spv")
      files.push_back(e.path());
  std::sort(files.begin(), files.end());
  if (files.empty()) {
    std::fprintf(out, "shaders   none found in %s\n", spvDir.string().c_str());
    return 1;
  }
  int bad = 0;
  uint32_t maxShared = 0, maxInv = 0;
  for (const auto &f : files) {
    const ShaderNeeds n = shader_needs(read_spirv(f));
    maxShared = std::max(maxShared, n.sharedBytes);
    maxInv = std::max(maxInv, n.invocations);
    std::string why;
    if (n.cooperativeMatrix && !info_.cooperativeMatrix)
      why = "needs VK_KHR_cooperative_matrix";
    else if (n.sharedBytes > info_.maxSharedMemory)
      why = "shared memory " + std::to_string(n.sharedBytes) + " B > " +
            std::to_string(info_.maxSharedMemory) + " B";
    else if (n.invocations > info_.maxWorkGroupInvocations)
      why = std::to_string(n.invocations) + " invocations > " +
            std::to_string(info_.maxWorkGroupInvocations);
    if (!why.empty()) {
      ++bad;
      std::fprintf(out, "  OVER    %-28s %s\n", f.stem().string().c_str(), why.c_str());
    }
  }
  std::fprintf(out, "shaders   %zu checked at default specialization: largest shared memory %u B, "
                    "largest workgroup %u\n",
               files.size(), maxShared, maxInv);
  if (info_.maxPush < 144)
    std::fprintf(out, "  OVER    push constants: kernels use up to 144 B, driver allows %u B\n",
                 info_.maxPush);
  if (info_.cooperativeMatrix && !(info_.coopF16 && info_.coopI8)) {
    ++bad;
    std::fprintf(out, "  OVER    the driver lacks a cooperative matrix type the GEMM and attention "
                      "kernels use\n");
  }
  if (bad)
    std::fprintf(out, "result    %d kernel(s) exceed what this driver allows; the engine refuses them "
                      "unless SHIFTER_ALLOW_OVER_LIMIT=1\n", bad);
  else
    std::fprintf(out, "result    every kernel fits this driver's limits\n");
  return bad;
}

void Gpu::dispatch(const Pipeline &p, const void *push, uint32_t gx, uint32_t gy, uint32_t gz) {
  vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
  vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push, push);
  vkCmdDispatch(cmd_, gx, gy, gz);
  sawDispatch_ = true;
  prof_mark(p.label);
}

void Gpu::dispatch_indirect(const Pipeline &p, const void *push, const Buffer &buf,
                            std::size_t off) {
  vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
  vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push, push);
  vkCmdDispatchIndirect(cmd_, buf.buffer, off);
  prof_mark(p.label);
}

void Gpu::write_ts(uint32_t index) {
  vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamps_, index);
}

std::vector<double> Gpu::read_ts(uint32_t count) {
  std::vector<uint64_t> raw(count);
  check(vkGetQueryPoolResults(device_, timestamps_, 0, count, count * 8, raw.data(), 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
        "vkGetQueryPoolResults");
  std::vector<double> ns(count);
  for (uint32_t i = 0; i < count; ++i)
    ns[i] = double(raw[i] - raw[0]) * tsPeriod_;
  return ns;
}

} // namespace vk
