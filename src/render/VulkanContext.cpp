#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "render/VulkanContext.hpp"
#include "render/RenderGraph.hpp"
#include "render/ViewFrustum.hpp"
#include "render/EnvironmentMap.hpp"
#include "render/PhysicalAtmosphere.hpp"
#include "render/ScreenSpaceSettings.hpp"

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_vulkan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <limits>
#include <vector>
#include <unordered_set>
#include <system_error>
#include <new>

#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace rage {
namespace {

constexpr const char* kSwapchainExtension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;

struct Vertex {
  glm::vec3 position;
  glm::vec3 color;
  glm::vec3 normal;
  glm::vec2 texCoord{0.0F};
  glm::vec4 tangent{1.0F, 0.0F, 0.0F, 1.0F};
};
static_assert(sizeof(MeshVertex) == sizeof(Vertex),
              "Scene and Vulkan vertex structures must have identical layouts.");

constexpr std::array<Vertex, 24> kCubeVertices{{
  // Negative Z face
  {{-1.0F, -1.0F, -1.0F}, {0.34F, 0.39F, 0.44F}, {0.0F, 0.0F, -1.0F}},
  {{ 1.0F, -1.0F, -1.0F}, {0.34F, 0.39F, 0.44F}, {0.0F, 0.0F, -1.0F}},
  {{ 1.0F,  1.0F, -1.0F}, {0.34F, 0.39F, 0.44F}, {0.0F, 0.0F, -1.0F}},
  {{-1.0F,  1.0F, -1.0F}, {0.34F, 0.39F, 0.44F}, {0.0F, 0.0F, -1.0F}},
  // Positive Z face
  {{-1.0F, -1.0F,  1.0F}, {0.43F, 0.49F, 0.55F}, {0.0F, 0.0F,  1.0F}},
  {{ 1.0F, -1.0F,  1.0F}, {0.43F, 0.49F, 0.55F}, {0.0F, 0.0F,  1.0F}},
  {{ 1.0F,  1.0F,  1.0F}, {0.43F, 0.49F, 0.55F}, {0.0F, 0.0F,  1.0F}},
  {{-1.0F,  1.0F,  1.0F}, {0.43F, 0.49F, 0.55F}, {0.0F, 0.0F,  1.0F}},
  // Negative Y face
  {{-1.0F, -1.0F, -1.0F}, {0.25F, 0.29F, 0.34F}, {0.0F, -1.0F, 0.0F}},
  {{ 1.0F, -1.0F, -1.0F}, {0.25F, 0.29F, 0.34F}, {0.0F, -1.0F, 0.0F}},
  {{ 1.0F, -1.0F,  1.0F}, {0.25F, 0.29F, 0.34F}, {0.0F, -1.0F, 0.0F}},
  {{-1.0F, -1.0F,  1.0F}, {0.25F, 0.29F, 0.34F}, {0.0F, -1.0F, 0.0F}},
  // Positive Y face
  {{-1.0F,  1.0F, -1.0F}, {0.62F, 0.67F, 0.70F}, {0.0F,  1.0F, 0.0F}},
  {{ 1.0F,  1.0F, -1.0F}, {0.62F, 0.67F, 0.70F}, {0.0F,  1.0F, 0.0F}},
  {{ 1.0F,  1.0F,  1.0F}, {0.62F, 0.67F, 0.70F}, {0.0F,  1.0F, 0.0F}},
  {{-1.0F,  1.0F,  1.0F}, {0.62F, 0.67F, 0.70F}, {0.0F,  1.0F, 0.0F}},
  // Negative X face
  {{-1.0F, -1.0F, -1.0F}, {0.29F, 0.34F, 0.39F}, {-1.0F, 0.0F, 0.0F}},
  {{-1.0F, -1.0F,  1.0F}, {0.29F, 0.34F, 0.39F}, {-1.0F, 0.0F, 0.0F}},
  {{-1.0F,  1.0F,  1.0F}, {0.29F, 0.34F, 0.39F}, {-1.0F, 0.0F, 0.0F}},
  {{-1.0F,  1.0F, -1.0F}, {0.29F, 0.34F, 0.39F}, {-1.0F, 0.0F, 0.0F}},
  // Positive X face
  {{ 1.0F, -1.0F, -1.0F}, {0.51F, 0.56F, 0.60F}, {1.0F, 0.0F, 0.0F}},
  {{ 1.0F,  1.0F, -1.0F}, {0.51F, 0.56F, 0.60F}, {1.0F, 0.0F, 0.0F}},
  {{ 1.0F,  1.0F,  1.0F}, {0.51F, 0.56F, 0.60F}, {1.0F, 0.0F, 0.0F}},
  {{ 1.0F, -1.0F,  1.0F}, {0.51F, 0.56F, 0.60F}, {1.0F, 0.0F, 0.0F}}
}};

constexpr std::array<std::uint16_t, 36> kCubeIndices{{
  0, 2, 1, 0, 3, 2,
  4, 5, 6, 4, 6, 7,
  8, 9, 10, 8, 10, 11,
  12, 15, 14, 12, 14, 13,
  16, 17, 18, 16, 18, 19,
  20, 21, 22, 20, 22, 23
}};

struct TransformPushConstants {
  glm::mat4 modelViewProjection;
};

struct alignas(16) SkyPushConstants {
  glm::mat4 inverseViewProjection{1.0F};
  glm::vec4 cameraPosition{0.0F};
};
static_assert(sizeof(SkyPushConstants) == 80,
              "Sky push constants must match the fullscreen atmosphere shader.");
static_assert(sizeof(TransformPushConstants) == 64,
              "Transform push constants must fit Vulkan's guaranteed 128-byte limit.");

struct alignas(16) ToneMapPushConstants {
  std::int32_t swapchainIsSrgb{1};
  float exposureMultiplier{1.0F};
  float ssgiStrength{0.45F};
  float ssrStrength{1.0F};
  glm::vec4 viewportUvTransform{0.0F, 0.0F, 1.0F, 1.0F};
};
static_assert(sizeof(ToneMapPushConstants) == 32,
              "Tone-mapping push constants must match the fragment shader.");
static_assert(offsetof(ToneMapPushConstants, viewportUvTransform) == 16,
              "Tone-map viewport UV transform must keep std430 vec4 alignment.");

struct alignas(16) ScreenSpaceUniformData {
  glm::mat4 inverseViewProjection{1.0F};
  glm::mat4 viewProjection{1.0F};
  glm::vec4 cameraPosition{0.0F};
  glm::vec4 viewportUvTransform{0.0F, 0.0F, 1.0F, 1.0F};
  glm::vec4 screenInfo{1.0F, 1.0F, 1.0F, 1.0F};
  glm::vec4 traceParameters{80.0F, 0.14F, 48.0F, 0.45F};
};
static_assert(sizeof(ScreenSpaceUniformData) == 192,
              "Screen-space uniform block must match SSR/SSGI std140 layout.");
static_assert(offsetof(ScreenSpaceUniformData, viewportUvTransform) == 144 &&
              offsetof(ScreenSpaceUniformData, screenInfo) == 160 &&
              offsetof(ScreenSpaceUniformData, traceParameters) == 176,
              "Screen-space uniform fields must match shader std140 offsets.");

struct alignas(16) DrawUniformData {
  glm::mat4 model{1.0F};
  glm::vec4 baseColor{1.0F};
  glm::vec4 materialParams{0.0F, 0.75F, 1.0F, 0.0F};
  glm::vec4 emissiveData{0.0F};
  glm::vec4 lightDirectionIntensity{-0.4F, -1.0F, -0.3F, 1.0F};
  glm::vec4 lightColor{1.0F};
  glm::vec4 cameraPosition{0.0F, 0.0F, 0.0F, 1.0F};
  glm::vec4 cameraForward{0.0F, 0.0F, -1.0F, 0.0F};
  std::array<glm::mat4, 4> lightViewProjection{
    glm::mat4(1.0F), glm::mat4(1.0F), glm::mat4(1.0F), glm::mat4(1.0F)};
  glm::vec4 shadowCascadeSplits{35.0F, 100.0F, 180.0F, 300.0F};
  glm::vec4 shadowCascadeTexelWorldSize{0.0F};
  glm::vec4 shadowSettings{0.10F, 0.0007F, 0.35F, 0.0F};
  glm::vec4 surfaceParams{0.0F, 0.1F, 0.0F, 0.0F}; // clearcoat, coat roughness, wetness, dust
};
static_assert(sizeof(DrawUniformData) == 496,
              "Draw uniform block must match std140 shader layout.");
static_assert(offsetof(DrawUniformData, shadowCascadeSplits) == 432 &&
              offsetof(DrawUniformData, shadowCascadeTexelWorldSize) == 448 &&
              offsetof(DrawUniformData, shadowSettings) == 464 &&
              offsetof(DrawUniformData, surfaceParams) == 480,
              "Shadow uniform fields must match the GLSL std140 layout.");

struct SwapchainSupport {
  VkSurfaceCapabilitiesKHR capabilities{};
  std::vector<VkSurfaceFormatKHR> formats;
  std::vector<VkPresentModeKHR> presentModes;
};

bool checkVk(VkResult result, const char* operation) {
  if (result == VK_SUCCESS) return true;
  std::cerr << operation << " failed with VkResult " << result << '\n';
  return false;
}

std::filesystem::path executableDirectory() {
  std::wstring path(32768, L'\0');
  const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
  if (length == 0 || length >= static_cast<DWORD>(path.size())) {
    std::cerr << "Could not determine the executable directory; using the working directory.\n";
    return std::filesystem::current_path();
  }
  path.resize(length);
  return std::filesystem::path(path).parent_path();
}

bool supportsSwapchain(VkPhysicalDevice device) {
  std::uint32_t count = 0;
  if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr) != VK_SUCCESS) return false;
  std::vector<VkExtensionProperties> extensions(count);
  if (vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data()) != VK_SUCCESS) return false;
  for (const auto& extension : extensions) {
    if (std::string(extension.extensionName) == kSwapchainExtension) return true;
  }
  return false;
}

SwapchainSupport querySwapchainSupport(VkPhysicalDevice device, VkSurfaceKHR surface) {
  SwapchainSupport support;
  if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface, &support.capabilities) != VK_SUCCESS) return support;

  std::uint32_t count = 0;
  if (vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, nullptr) != VK_SUCCESS) return support;
  support.formats.resize(count);
  if (count > 0 && vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, support.formats.data()) != VK_SUCCESS) {
    support.formats.clear();
    return support;
  }

  count = 0;
  if (vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, nullptr) != VK_SUCCESS) return support;
  support.presentModes.resize(count);
  if (count > 0 && vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, support.presentModes.data()) != VK_SUCCESS) {
    support.presentModes.clear();
  }
  return support;
}

VkSurfaceFormatKHR chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats) {
  if (formats.size() == 1 && formats.front().format == VK_FORMAT_UNDEFINED) {
    return {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
  }
  for (const auto& format : formats) {
    if (format.format == VK_FORMAT_B8G8R8A8_SRGB &&
        format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return format;
  }
  return formats.front();
}

VkCompositeAlphaFlagBitsKHR chooseCompositeAlpha(VkCompositeAlphaFlagsKHR supported) {
  constexpr std::array candidates{
    VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
    VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
    VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
    VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR
  };
  for (const auto candidate : candidates) {
    if ((supported & candidate) != 0) return candidate;
  }
  return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
}

VkPresentModeKHR choosePresentMode(const std::vector<VkPresentModeKHR>& modes) {
  for (const auto mode : modes) {
    if (mode == VK_PRESENT_MODE_MAILBOX_KHR) return mode;
  }
  return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D chooseExtent(const VkSurfaceCapabilitiesKHR& capabilities, GLFWwindow* window) {
  if (capabilities.currentExtent.width != std::numeric_limits<std::uint32_t>::max()) {
    return capabilities.currentExtent;
  }
  int width = 0;
  int height = 0;
  glfwGetFramebufferSize(window, &width, &height);
  VkExtent2D extent{static_cast<std::uint32_t>(std::max(width, 0)),
                    static_cast<std::uint32_t>(std::max(height, 0))};
  extent.width = std::clamp(extent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
  extent.height = std::clamp(extent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
  return extent;
}

VkShaderModule createShaderModule(VkDevice device, const std::vector<std::uint32_t>& code) {
  VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  info.codeSize = code.size() * sizeof(std::uint32_t);
  info.pCode = code.data();
  VkShaderModule module = VK_NULL_HANDLE;
  if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS) return VK_NULL_HANDLE;
  return module;
}

std::uint16_t floatToHalf(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  const std::uint32_t exponent = (bits >> 23U) & 0xffU;
  std::uint32_t mantissa = bits & 0x7fffffU;
  if (exponent == 0xffU) {
    return static_cast<std::uint16_t>(sign | (mantissa == 0U ? 0x7c00U : 0x7e00U));
  }
  int halfExponent = static_cast<int>(exponent) - 127 + 15;
  if (halfExponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00U);
  if (halfExponent <= 0) {
    if (halfExponent < -10) return static_cast<std::uint16_t>(sign);
    mantissa |= 0x800000U;
    const unsigned int shift = static_cast<unsigned int>(14 - halfExponent);
    const std::uint32_t rounded = (mantissa + (1U << (shift - 1U))) >> shift;
    return static_cast<std::uint16_t>(sign | rounded);
  }
  mantissa += 0x1000U;
  if ((mantissa & 0x800000U) != 0U) {
    mantissa = 0U;
    ++halfExponent;
    if (halfExponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00U);
  }
  return static_cast<std::uint16_t>(sign |
    (static_cast<std::uint32_t>(halfExponent) << 10U) | (mantissa >> 13U));
}

bool decodeWicImageRgba(const std::filesystem::path& path,
                         std::uint32_t& width, std::uint32_t& height,
                         std::vector<std::uint8_t>& pixels) {
  const HRESULT comResult = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  const bool uninitializeCom = SUCCEEDED(comResult);
  if (FAILED(comResult) && comResult != RPC_E_CHANGED_MODE) return false;
  struct ComUninitializer {
    bool active;
    ~ComUninitializer() { if (active) CoUninitialize(); }
  } comUninitializer{uninitializeCom};

  Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
  HRESULT result = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                    IID_PPV_ARGS(factory.GetAddressOf()));
  if (FAILED(result)) return false;
  Microsoft::WRL::ComPtr<IWICBitmapDecoder> decoder;
  result = factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                               WICDecodeMetadataCacheOnLoad,
                                               decoder.GetAddressOf());
  if (FAILED(result)) return false;
  Microsoft::WRL::ComPtr<IWICBitmapFrameDecode> frame;
  result = decoder->GetFrame(0, frame.GetAddressOf());
  if (FAILED(result)) return false;

  UINT imageWidth = 0, imageHeight = 0;
  result = frame->GetSize(&imageWidth, &imageHeight);
  if (FAILED(result) || imageWidth == 0 || imageHeight == 0 ||
      imageWidth > 8192U || imageHeight > 8192U ||
      static_cast<std::uint64_t>(imageWidth) * imageHeight > 32ULL * 1024ULL * 1024ULL) {
    std::cerr << "Texture dimensions exceed the 8192px / 32M-pixel import limit: "
              << path.string() << "\n";
    return false;
  }

  Microsoft::WRL::ComPtr<IWICFormatConverter> converter;
  result = factory->CreateFormatConverter(converter.GetAddressOf());
  if (FAILED(result)) return false;
  result = converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA,
                                  WICBitmapDitherTypeNone, nullptr, 0.0,
                                  WICBitmapPaletteTypeCustom);
  if (FAILED(result)) return false;

  const std::uint64_t stride64 = static_cast<std::uint64_t>(imageWidth) * 4ULL;
  const std::uint64_t byteCount64 = stride64 * imageHeight;
  if (stride64 > std::numeric_limits<UINT>::max() ||
      byteCount64 > std::numeric_limits<UINT>::max() ||
      byteCount64 > std::numeric_limits<std::size_t>::max()) return false;
  try {
    pixels.resize(static_cast<std::size_t>(byteCount64));
  } catch (const std::bad_alloc&) { return false; }

  result = converter->CopyPixels(nullptr, static_cast<UINT>(stride64),
                                 static_cast<UINT>(byteCount64), pixels.data());
  if (FAILED(result)) {
    pixels.clear();
    return false;
  }
  width = imageWidth;
  height = imageHeight;
  return true;
}

} // namespace

VulkanContext::~VulkanContext() {
  shutdown();
}

bool VulkanContext::initialize(GLFWwindow* window) {
  if (!window || !createInstance()) return false;
  if (!checkVk(glfwCreateWindowSurface(instance_, window, nullptr, &surface_), "glfwCreateWindowSurface")) return false;
  if (!selectPhysicalDevice() || !createLogicalDevice() || !createDrawDescriptorResources()) return false;
  if (!createSwapchain(window) || !createImageViews() || !createDepthResources() ||
      !createHdrResources() || !createRenderPass() || !createFramebuffers() ||
      !createSceneFramebuffers() || !createGraphicsPipeline() || !createSkyPipeline() ||
      !createShadowResources() || !createShadowRenderPass() ||
      !createShadowFramebuffer() || !createShadowPipeline() ||
      !createCommandPool() || !createDefaultMaterialTextures() ||
      !createDefaultIblResources() || !createScreenSpaceResources() ||
      !createToneMappingResources() || !createToneMappingPipeline() ||
      !createGeometryBuffers() || !createCommandBuffers() ||
      !createImGuiDescriptorPool() || !createSyncObjects() || !initializeEditorUi(window)) {
    return false;
  }
  initialized_ = true;
  return true;
}

bool VulkanContext::createInstance() {
  std::uint32_t extensionCount = 0;
  const char** extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
  if (!extensions || extensionCount == 0) {
    std::cerr << "GLFW did not provide the required Vulkan instance extensions.\n";
    return false;
  }

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "RAGE Engine";
  app.applicationVersion = VK_MAKE_API_VERSION(0, 0, 3, 0);
  app.pEngineName = "RAGE";
  app.engineVersion = VK_MAKE_API_VERSION(0, 0, 3, 0);
  app.apiVersion = VK_API_VERSION_1_2;

  VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  info.pApplicationInfo = &app;
  info.enabledExtensionCount = extensionCount;
  info.ppEnabledExtensionNames = extensions;
  return checkVk(vkCreateInstance(&info, nullptr, &instance_), "vkCreateInstance");
}

bool VulkanContext::selectPhysicalDevice() {
  std::uint32_t count = 0;
  if (!checkVk(vkEnumeratePhysicalDevices(instance_, &count, nullptr), "vkEnumeratePhysicalDevices")) return false;
  if (count == 0) {
    std::cerr << "No Vulkan-capable GPU was found.\n";
    return false;
  }

  std::vector<VkPhysicalDevice> devices(count);
  if (!checkVk(vkEnumeratePhysicalDevices(instance_, &count, devices.data()), "vkEnumeratePhysicalDevices")) return false;

  for (const auto candidate : devices) {
    if (!supportsSwapchain(candidate)) continue;
    const auto support = querySwapchainSupport(candidate, surface_);
    if (support.formats.empty() || support.presentModes.empty()) continue;

    std::uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(candidate, &familyCount, families.data());

    bool hasGraphics = false;
    bool hasPresent = false;
    std::uint32_t graphicsIndex = 0;
    std::uint32_t presentIndex = 0;
    for (std::uint32_t i = 0; i < familyCount; ++i) {
      if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) {
        hasGraphics = true;
        graphicsIndex = i;
      }
      VkBool32 canPresent = VK_FALSE;
      if (vkGetPhysicalDeviceSurfaceSupportKHR(candidate, i, surface_, &canPresent) == VK_SUCCESS &&
          canPresent == VK_TRUE) {
        hasPresent = true;
        presentIndex = i;
      }
    }

    if (hasGraphics && hasPresent) {
      physicalDevice_ = candidate;
      graphicsFamily_ = graphicsIndex;
      presentFamily_ = presentIndex;
      VkPhysicalDeviceProperties properties{};
      vkGetPhysicalDeviceProperties(candidate, &properties);
      deviceName_ = properties.deviceName;
      return true;
    }
  }

  std::cerr << "No GPU supports Vulkan graphics and presentation queues.\n";
  return false;
}

bool VulkanContext::createLogicalDevice() {
  const std::array familyIndices{graphicsFamily_, presentFamily_};
  const float priority = 1.0F;
  std::vector<VkDeviceQueueCreateInfo> queues;

  for (const auto family : familyIndices) {
    const bool alreadyAdded = std::any_of(queues.begin(), queues.end(),
      [family](const VkDeviceQueueCreateInfo& queue) { return queue.queueFamilyIndex == family; });
    if (alreadyAdded) continue;

    VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue.queueFamilyIndex = family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    queues.push_back(queue);
  }

  VkPhysicalDeviceFeatures features{};
  VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  info.queueCreateInfoCount = static_cast<std::uint32_t>(queues.size());
  info.pQueueCreateInfos = queues.data();
  info.pEnabledFeatures = &features;
  info.enabledExtensionCount = 1;
  info.ppEnabledExtensionNames = &kSwapchainExtension;
  if (!checkVk(vkCreateDevice(physicalDevice_, &info, nullptr, &device_), "vkCreateDevice")) return false;

  vkGetDeviceQueue(device_, graphicsFamily_, 0, &graphicsQueue_);
  vkGetDeviceQueue(device_, presentFamily_, 0, &presentQueue_);
  return true;
}

std::uint32_t VulkanContext::findMemoryType(std::uint32_t typeFilter,
                                            VkMemoryPropertyFlags properties) const {
  VkPhysicalDeviceMemoryProperties memoryProperties{};
  vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memoryProperties);
  for (std::uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
    if ((typeFilter & (1U << i)) != 0 &&
        (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties) return i;
  }
  throw std::runtime_error("No compatible Vulkan memory type was found.");
}

bool VulkanContext::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                 VkMemoryPropertyFlags properties, VkBuffer& buffer,
                                 VkDeviceMemory& memory) {
  VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bufferInfo.size = size;
  bufferInfo.usage = usage;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (!checkVk(vkCreateBuffer(device_, &bufferInfo, nullptr, &buffer), "vkCreateBuffer")) return false;

  VkMemoryRequirements requirements{};
  vkGetBufferMemoryRequirements(device_, buffer, &requirements);
  VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocation.allocationSize = requirements.size;
  try {
    allocation.memoryTypeIndex = findMemoryType(requirements.memoryTypeBits, properties);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    vkDestroyBuffer(device_, buffer, nullptr);
    buffer = VK_NULL_HANDLE;
    return false;
  }

  if (!checkVk(vkAllocateMemory(device_, &allocation, nullptr, &memory), "vkAllocateMemory(buffer)")) {
    vkDestroyBuffer(device_, buffer, nullptr);
    buffer = VK_NULL_HANDLE;
    return false;
  }
  if (!checkVk(vkBindBufferMemory(device_, buffer, memory, 0), "vkBindBufferMemory")) {
    vkFreeMemory(device_, memory, nullptr);
    vkDestroyBuffer(device_, buffer, nullptr);
    memory = VK_NULL_HANDLE;
    buffer = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

bool VulkanContext::copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize size) {
  VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
  VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocation.commandPool = commandPool_;
  allocation.commandBufferCount = 1;
  if (!checkVk(vkAllocateCommandBuffers(device_, &allocation, &commandBuffer),
               "vkAllocateCommandBuffers(copy)")) return false;

  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  bool success = checkVk(vkBeginCommandBuffer(commandBuffer, &begin), "vkBeginCommandBuffer(copy)");
  if (success) {
    VkBufferCopy region{};
    region.size = size;
    vkCmdCopyBuffer(commandBuffer, source, destination, 1, &region);
    success = checkVk(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer(copy)");
  }

  if (success) {
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commandBuffer;
    success = checkVk(vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE),
                      "vkQueueSubmit(copy)");
    if (success) success = checkVk(vkQueueWaitIdle(graphicsQueue_), "vkQueueWaitIdle(copy)");
  }

  vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
  return success;
}

bool VulkanContext::createGeometryBuffers() {
  const auto uploadBuffer = [this](const void* sourceData, VkDeviceSize size,
                                   VkBufferUsageFlags finalUsage, const char* label,
                                   VkBuffer& destination, VkDeviceMemory& destinationMemory) {
    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      stagingBuffer, stagingMemory)) return false;

    void* mapped = nullptr;
    if (!checkVk(vkMapMemory(device_, stagingMemory, 0, size, 0, &mapped), "vkMapMemory(staging)")) {
      vkDestroyBuffer(device_, stagingBuffer, nullptr);
      vkFreeMemory(device_, stagingMemory, nullptr);
      return false;
    }
    std::memcpy(mapped, sourceData, static_cast<std::size_t>(size));
    vkUnmapMemory(device_, stagingMemory);

    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | finalUsage,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, destination, destinationMemory)) {
      vkDestroyBuffer(device_, stagingBuffer, nullptr);
      vkFreeMemory(device_, stagingMemory, nullptr);
      return false;
    }

    const bool copied = copyBuffer(stagingBuffer, destination, size);
    vkDestroyBuffer(device_, stagingBuffer, nullptr);
    vkFreeMemory(device_, stagingMemory, nullptr);

    if (!copied) {
      std::cerr << "Failed to upload " << label << " to device-local memory.\n";
      vkDestroyBuffer(device_, destination, nullptr);
      vkFreeMemory(device_, destinationMemory, nullptr);
      destination = VK_NULL_HANDLE;
      destinationMemory = VK_NULL_HANDLE;
      return false;
    }
    return true;
  };

  std::vector<Vertex> vertices(kCubeVertices.begin(), kCubeVertices.end());
  std::vector<std::uint16_t> indices(kCubeIndices.begin(), kCubeIndices.end());
  constexpr std::array<glm::vec2,4> faceUvs{{
    {0.0F, 0.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}, {0.0F, 1.0F}
  }};
  for (std::size_t face = 0; face < vertices.size() / 4U; ++face) {
    const std::size_t first = face * 4U;
    const glm::vec3 normal = vertices[first].normal;
    const glm::vec3 tangentEdge = vertices[first + 1U].position - vertices[first].position;
    glm::vec3 tangent = tangentEdge - normal * glm::dot(normal, tangentEdge);
    const float tangentLength = glm::length(tangent);
    tangent = tangentLength > 1.0e-6F ? tangent / tangentLength : glm::vec3(1,0,0);
    const glm::vec3 bitangentEdge = vertices[first + 3U].position - vertices[first].position;
    const float handedness = glm::dot(glm::cross(normal, tangent), bitangentEdge) < 0.0F ? -1.0F : 1.0F;
    for (std::size_t corner = 0; corner < 4U; ++corner) {
      vertices[first + corner].texCoord = faceUvs[corner];
      vertices[first + corner].tangent = glm::vec4(tangent, handedness);
    }
  }

  gridFirstIndex_ = static_cast<std::uint32_t>(indices.size());
  gridVertexOffset_ = static_cast<std::uint32_t>(vertices.size());

  const auto appendQuad = [&vertices, &indices, this](
      const glm::vec3& a, const glm::vec3& b,
      const glm::vec3& c, const glm::vec3& d,
      const glm::vec3& color, const glm::vec3& normal) {
    const auto localBase = static_cast<std::uint16_t>(vertices.size() - gridVertexOffset_);
    vertices.push_back({a, color, normal});
    vertices.push_back({b, color, normal});
    vertices.push_back({c, color, normal});
    vertices.push_back({d, color, normal});
    indices.push_back(localBase);
    indices.push_back(static_cast<std::uint16_t>(localBase + 1));
    indices.push_back(static_cast<std::uint16_t>(localBase + 2));
    indices.push_back(localBase);
    indices.push_back(static_cast<std::uint16_t>(localBase + 2));
    indices.push_back(static_cast<std::uint16_t>(localBase + 3));
  };

  constexpr float extent = 40.0F;
  constexpr float gridY = -1.006F;
  constexpr float fineWidth = 0.009F;
  constexpr float majorWidth = 0.016F;
  constexpr glm::vec3 up{0.0F, 1.0F, 0.0F};
  constexpr glm::vec3 fineColor{0.105F, 0.125F, 0.165F};
  constexpr glm::vec3 majorColor{0.19F, 0.21F, 0.27F};

  for (int coordinate = -40; coordinate <= 40; ++coordinate) {
    const bool major = (coordinate % 10) == 0;
    const float halfWidth = major ? majorWidth : fineWidth;
    const glm::vec3 color = major ? majorColor : fineColor;
    const float value = static_cast<float>(coordinate);

    // Lines parallel to world X.
    appendQuad(
      {-extent, gridY, value - halfWidth},
      { extent, gridY, value - halfWidth},
      { extent, gridY, value + halfWidth},
      {-extent, gridY, value + halfWidth},
      color, up);

    // Lines parallel to world Z.
    appendQuad(
      {value - halfWidth, gridY, -extent},
      {value + halfWidth, gridY, -extent},
      {value + halfWidth, gridY,  extent},
      {value - halfWidth, gridY,  extent},
      color, up);
  }

  // World axes use the familiar editor colors: X red, Y green, Z blue.
  constexpr float axisY = -1.001F;
  constexpr float axisWidth = 0.035F;
  constexpr glm::vec3 xColor{0.92F, 0.19F, 0.16F};
  constexpr glm::vec3 yColor{0.22F, 0.88F, 0.34F};
  constexpr glm::vec3 zColor{0.20F, 0.43F, 0.96F};

  appendQuad(
    {-extent, axisY, -axisWidth}, {extent, axisY, -axisWidth},
    {extent, axisY, axisWidth}, {-extent, axisY, axisWidth},
    xColor, up);
  appendQuad(
    {-axisWidth, axisY, -extent}, {axisWidth, axisY, -extent},
    {axisWidth, axisY, extent}, {-axisWidth, axisY, extent},
    zColor, up);

  // The vertical Y axis is built from two thin crossed quads so it stays visible
  // from the common editor camera angles.
  appendQuad(
    {-axisWidth, axisY, -axisWidth}, {axisWidth, axisY, -axisWidth},
    {axisWidth, 5.0F, -axisWidth}, {-axisWidth, 5.0F, -axisWidth},
    yColor, {0.0F, 0.0F, 1.0F});
  appendQuad(
    {-axisWidth, axisY, -axisWidth}, {-axisWidth, axisY, axisWidth},
    {-axisWidth, 5.0F, axisWidth}, {-axisWidth, 5.0F, -axisWidth},
    yColor, {1.0F, 0.0F, 0.0F});

  gridIndexCount_ = static_cast<std::uint32_t>(indices.size()) - gridFirstIndex_;
  indexCount_ = static_cast<std::uint32_t>(kCubeIndices.size());

  const VkDeviceSize vertexSize =
    static_cast<VkDeviceSize>(vertices.size() * sizeof(Vertex));
  if (!uploadBuffer(vertices.data(), vertexSize, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                    "scene and editor grid vertex buffer", vertexBuffer_, vertexBufferMemory_)) {
    return false;
  }

  const VkDeviceSize indexSize =
    static_cast<VkDeviceSize>(indices.size() * sizeof(std::uint16_t));
  if (!uploadBuffer(indices.data(), indexSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                    "scene and editor grid index buffer", indexBuffer_, indexBufferMemory_)) {
    return false;
  }

  return true;
}


bool VulkanContext::ensureImportedMeshBuffers(const RenderInstance& instance) {
  if (!instance.mesh || instance.mesh->vertices.empty() || instance.mesh->indices.empty()) return false;

  auto& cached = importedMeshBuffers_[instance.entityId];
  if (cached.source == instance.mesh.get() &&
      cached.vertex != VK_NULL_HANDLE && cached.index != VK_NULL_HANDLE) {
    return true;
  }

  if (cached.vertex != VK_NULL_HANDLE || cached.index != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(device_);
    if (cached.vertex != VK_NULL_HANDLE) vkDestroyBuffer(device_, cached.vertex, nullptr);
    if (cached.vertexMemory != VK_NULL_HANDLE) vkFreeMemory(device_, cached.vertexMemory, nullptr);
    if (cached.index != VK_NULL_HANDLE) vkDestroyBuffer(device_, cached.index, nullptr);
    if (cached.indexMemory != VK_NULL_HANDLE) vkFreeMemory(device_, cached.indexMemory, nullptr);
    cached = {};
  }

  static_assert(sizeof(MeshVertex) == sizeof(Vertex),
                "Imported mesh vertex layout must match the Vulkan pipeline vertex layout.");

  const VkDeviceSize vertexSize =
    static_cast<VkDeviceSize>(instance.mesh->vertices.size() * sizeof(MeshVertex));
  const VkDeviceSize indexSize =
    static_cast<VkDeviceSize>(instance.mesh->indices.size() * sizeof(std::uint32_t));

  const auto upload = [this](const void* source, VkDeviceSize size,
                             VkBufferUsageFlags finalUsage, const char* label,
                             VkBuffer& destination, VkDeviceMemory& destinationMemory) {
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      staging, stagingMemory)) return false;

    void* mapped = nullptr;
    if (!checkVk(vkMapMemory(device_, stagingMemory, 0, size, 0, &mapped),
                 "vkMapMemory(imported mesh staging)")) {
      vkDestroyBuffer(device_, staging, nullptr);
      vkFreeMemory(device_, stagingMemory, nullptr);
      return false;
    }
    std::memcpy(mapped, source, static_cast<std::size_t>(size));
    vkUnmapMemory(device_, stagingMemory);

    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT | finalUsage,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, destination, destinationMemory)) {
      vkDestroyBuffer(device_, staging, nullptr);
      vkFreeMemory(device_, stagingMemory, nullptr);
      return false;
    }

    const bool copied = copyBuffer(staging, destination, size);
    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, stagingMemory, nullptr);
    if (!copied) {
      if (destination != VK_NULL_HANDLE) vkDestroyBuffer(device_, destination, nullptr);
      if (destinationMemory != VK_NULL_HANDLE) vkFreeMemory(device_, destinationMemory, nullptr);
      destination = VK_NULL_HANDLE;
      destinationMemory = VK_NULL_HANDLE;
      std::cerr << "Failed to upload imported mesh " << label << ".\n";
      return false;
    }
    return true;
  };

  if (!upload(instance.mesh->vertices.data(), vertexSize, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
              "vertex buffer", cached.vertex, cached.vertexMemory)) {
    cached = {};
    return false;
  }
  if (!upload(instance.mesh->indices.data(), indexSize, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
              "index buffer", cached.index, cached.indexMemory)) {
    vkDestroyBuffer(device_, cached.vertex, nullptr);
    vkFreeMemory(device_, cached.vertexMemory, nullptr);
    cached = {};
    return false;
  }

  cached.source = instance.mesh.get();
  cached.indexCount = static_cast<std::uint32_t>(instance.mesh->indices.size());
  return true;
}

void VulkanContext::destroyImportedMeshBuffers() {
  if (device_ == VK_NULL_HANDLE) {
    importedMeshBuffers_.clear();
    return;
  }
  for (auto& [entityId, buffers] : importedMeshBuffers_) {
    (void)entityId;
    if (buffers.vertex != VK_NULL_HANDLE) vkDestroyBuffer(device_, buffers.vertex, nullptr);
    if (buffers.vertexMemory != VK_NULL_HANDLE) vkFreeMemory(device_, buffers.vertexMemory, nullptr);
    if (buffers.index != VK_NULL_HANDLE) vkDestroyBuffer(device_, buffers.index, nullptr);
    if (buffers.indexMemory != VK_NULL_HANDLE) vkFreeMemory(device_, buffers.indexMemory, nullptr);
  }
  importedMeshBuffers_.clear();
}

bool VulkanContext::createDrawDescriptorResources() {
  std::array<VkDescriptorSetLayoutBinding, 11> bindings{};
  bindings[0].binding = 0; bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  bindings[0].descriptorCount = 1; bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  for (std::uint32_t binding = 1; binding < static_cast<std::uint32_t>(bindings.size()); ++binding) {
    bindings[binding].binding = binding;
    bindings[binding].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[binding].descriptorCount = 1;
    bindings[binding].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  }
  VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  layout.bindingCount = static_cast<std::uint32_t>(bindings.size()); layout.pBindings = bindings.data();
  if (!checkVk(vkCreateDescriptorSetLayout(device_, &layout, nullptr, &drawDescriptorSetLayout_),
               "vkCreateDescriptorSetLayout(draw data)")) return false;
  std::array<VkDescriptorPoolSize, 2> sizes{{
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8192},
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8192U * 10U}
  }};
  VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT; pool.maxSets = 8192;
  pool.poolSizeCount = static_cast<std::uint32_t>(sizes.size()); pool.pPoolSizes = sizes.data();
  if (!checkVk(vkCreateDescriptorPool(device_, &pool, nullptr, &drawDescriptorPool_),
               "vkCreateDescriptorPool(draw data)")) {
    vkDestroyDescriptorSetLayout(device_, drawDescriptorSetLayout_, nullptr);
    drawDescriptorSetLayout_ = VK_NULL_HANDLE; return false;
  }
  return true;
}

bool VulkanContext::ensureDrawUniformResources(std::uint64_t entityId) {
  if (drawUniformResources_.contains(entityId)) return true;
  if (drawDescriptorSetLayout_ == VK_NULL_HANDLE || drawDescriptorPool_ == VK_NULL_HANDLE ||
      shadowSampler_ == VK_NULL_HANDLE || shadowImageView_ == VK_NULL_HANDLE ||
      defaultWhiteTexture_.view == VK_NULL_HANDLE || defaultNormalTexture_.view == VK_NULL_HANDLE ||
      environmentMap_.view == VK_NULL_HANDLE || irradianceMap_.view == VK_NULL_HANDLE ||
      prefilteredEnvironmentMap_.view == VK_NULL_HANDLE || brdfIntegrationLut_.view == VK_NULL_HANDLE) return false;

  DrawUniformResources resources;
  for (std::uint32_t frame = 0; frame < kFramesInFlight; ++frame) {
    if (!createBuffer(sizeof(DrawUniformData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      resources.buffers[frame], resources.memories[frame])) {
      for (std::uint32_t cleanup = 0; cleanup < kFramesInFlight; ++cleanup) {
        if (resources.buffers[cleanup] != VK_NULL_HANDLE) vkDestroyBuffer(device_, resources.buffers[cleanup], nullptr);
        if (resources.memories[cleanup] != VK_NULL_HANDLE) vkFreeMemory(device_, resources.memories[cleanup], nullptr);
      }
      return false;
    }
  }

  const std::array layouts{drawDescriptorSetLayout_, drawDescriptorSetLayout_};
  VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  allocation.descriptorPool = drawDescriptorPool_;
  allocation.descriptorSetCount = static_cast<std::uint32_t>(layouts.size());
  allocation.pSetLayouts = layouts.data();
  if (!checkVk(vkAllocateDescriptorSets(device_, &allocation, resources.descriptorSets.data()),
               "vkAllocateDescriptorSets(draw data)")) {
    for (std::uint32_t frame = 0; frame < kFramesInFlight; ++frame) {
      vkDestroyBuffer(device_, resources.buffers[frame], nullptr);
      vkFreeMemory(device_, resources.memories[frame], nullptr);
    }
    return false;
  }

  for (std::uint32_t frame = 0; frame < kFramesInFlight; ++frame) {
    VkDescriptorBufferInfo bufferInfo{};
    bufferInfo.buffer = resources.buffers[frame];
    bufferInfo.offset = 0;
    bufferInfo.range = sizeof(DrawUniformData);
    VkDescriptorImageInfo shadowInfo{};
    shadowInfo.sampler = shadowSampler_;
    shadowInfo.imageView = shadowImageView_;
    shadowInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    const std::array<VkDescriptorImageInfo,9> fallbackInfos{{
      {defaultWhiteTexture_.sampler, defaultWhiteTexture_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {defaultNormalTexture_.sampler, defaultNormalTexture_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {defaultWhiteTexture_.sampler, defaultWhiteTexture_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {defaultWhiteTexture_.sampler, defaultWhiteTexture_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {defaultWhiteTexture_.sampler, defaultWhiteTexture_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {environmentMap_.sampler, environmentMap_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {irradianceMap_.sampler, irradianceMap_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {prefilteredEnvironmentMap_.sampler, prefilteredEnvironmentMap_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {brdfIntegrationLut_.sampler, brdfIntegrationLut_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
    }};
    std::array<VkWriteDescriptorSet,11> writes{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = resources.descriptorSets[frame];
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &bufferInfo;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = resources.descriptorSets[frame];
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &shadowInfo;
    for (std::uint32_t texture = 0; texture < static_cast<std::uint32_t>(fallbackInfos.size()); ++texture) {
      writes[texture + 2U].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[texture + 2U].dstSet = resources.descriptorSets[frame];
      writes[texture + 2U].dstBinding = texture + 2U;
      writes[texture + 2U].descriptorCount = 1;
      writes[texture + 2U].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      writes[texture + 2U].pImageInfo = &fallbackInfos[texture];
    }
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
  }

  drawUniformResources_.emplace(entityId, std::move(resources));
  return true;
}

bool VulkanContext::createTextureFromRgba(const std::uint8_t* pixels,std::uint32_t width,
                                             std::uint32_t height,VkFormat format,
                                             TextureResource& texture) {
  if (!pixels || width == 0 || height == 0 || commandPool_ == VK_NULL_HANDLE) return false;
  const VkDeviceSize byteCount = static_cast<VkDeviceSize>(width) * height * 4U;
  if (byteCount == 0 || byteCount > 512ULL * 1024ULL * 1024ULL) return false;
  VkBuffer stagingBuffer = VK_NULL_HANDLE;
  VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
  if (!createBuffer(byteCount,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      stagingBuffer,stagingMemory)) return false;
  void* mapped = nullptr;
  if (!checkVk(vkMapMemory(device_,stagingMemory,0,byteCount,0,&mapped),"vkMapMemory(texture staging)")) {
    vkDestroyBuffer(device_,stagingBuffer,nullptr); vkFreeMemory(device_,stagingMemory,nullptr); return false;
  }
  std::memcpy(mapped,pixels,static_cast<std::size_t>(byteCount));
  vkUnmapMemory(device_,stagingMemory);

  VkImage image = VK_NULL_HANDLE; VkDeviceMemory imageMemory = VK_NULL_HANDLE;
  VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  imageInfo.imageType=VK_IMAGE_TYPE_2D; imageInfo.extent={width,height,1};
  imageInfo.mipLevels=1; imageInfo.arrayLayers=1; imageInfo.format=format;
  imageInfo.tiling=VK_IMAGE_TILING_OPTIMAL; imageInfo.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
  imageInfo.usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;
  imageInfo.samples=VK_SAMPLE_COUNT_1_BIT; imageInfo.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
  if (!checkVk(vkCreateImage(device_,&imageInfo,nullptr,&image),"vkCreateImage(material texture)")) {
    vkDestroyBuffer(device_,stagingBuffer,nullptr); vkFreeMemory(device_,stagingMemory,nullptr); return false;
  }
  VkMemoryRequirements requirements{}; vkGetImageMemoryRequirements(device_,image,&requirements);
  VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocation.allocationSize=requirements.size;
  try { allocation.memoryTypeIndex=findMemoryType(requirements.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); }
  catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n'; vkDestroyImage(device_,image,nullptr);
    vkDestroyBuffer(device_,stagingBuffer,nullptr); vkFreeMemory(device_,stagingMemory,nullptr); return false;
  }
  if (!checkVk(vkAllocateMemory(device_,&allocation,nullptr,&imageMemory),"vkAllocateMemory(material texture)") ||
      !checkVk(vkBindImageMemory(device_,image,imageMemory,0),"vkBindImageMemory(material texture)")) {
    if(imageMemory!=VK_NULL_HANDLE) vkFreeMemory(device_,imageMemory,nullptr);
    vkDestroyImage(device_,image,nullptr); vkDestroyBuffer(device_,stagingBuffer,nullptr);
    vkFreeMemory(device_,stagingMemory,nullptr); return false;
  }

  VkCommandBuffer commandBuffer=VK_NULL_HANDLE;
  VkCommandBufferAllocateInfo commandAllocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  commandAllocation.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; commandAllocation.commandPool=commandPool_;
  commandAllocation.commandBufferCount=1;
  bool uploaded=checkVk(vkAllocateCommandBuffers(device_,&commandAllocation,&commandBuffer),
                        "vkAllocateCommandBuffers(texture)");
  if(uploaded) {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    uploaded=checkVk(vkBeginCommandBuffer(commandBuffer,&begin),"vkBeginCommandBuffer(texture)");
  }
  if(uploaded) {
    VkImageMemoryBarrier toTransfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toTransfer.oldLayout=VK_IMAGE_LAYOUT_UNDEFINED; toTransfer.newLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toTransfer.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED; toTransfer.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image=image; toTransfer.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    toTransfer.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(commandBuffer,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,0,nullptr,0,nullptr,1,&toTransfer);
    VkBufferImageCopy copy{}; copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
    copy.imageExtent={width,height,1};
    vkCmdCopyBufferToImage(commandBuffer,stagingBuffer,image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&copy);
    VkImageMemoryBarrier toShader{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toShader.oldLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; toShader.newLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShader.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED; toShader.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    toShader.image=image; toShader.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    toShader.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; toShader.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0,0,nullptr,0,nullptr,1,&toShader);
    uploaded=checkVk(vkEndCommandBuffer(commandBuffer),"vkEndCommandBuffer(texture)");
  }
  if(uploaded) {
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.commandBufferCount=1; submit.pCommandBuffers=&commandBuffer;
    uploaded=checkVk(vkQueueSubmit(graphicsQueue_,1,&submit,VK_NULL_HANDLE),"vkQueueSubmit(texture)");
    if(uploaded) uploaded=checkVk(vkQueueWaitIdle(graphicsQueue_),"vkQueueWaitIdle(texture)");
  }
  if(commandBuffer!=VK_NULL_HANDLE) vkFreeCommandBuffers(device_,commandPool_,1,&commandBuffer);
  vkDestroyBuffer(device_,stagingBuffer,nullptr); vkFreeMemory(device_,stagingMemory,nullptr);
  if(!uploaded) { vkDestroyImage(device_,image,nullptr); vkFreeMemory(device_,imageMemory,nullptr); return false; }

  TextureResource created; created.image=image; created.memory=imageMemory; created.format=format;
  if(!createImageView(created.image,format,VK_IMAGE_ASPECT_COLOR_BIT,created.view)) {
    destroyTextureResource(created); return false;
  }
  VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sampler.magFilter=VK_FILTER_LINEAR; sampler.minFilter=VK_FILTER_LINEAR;
  sampler.mipmapMode=VK_SAMPLER_MIPMAP_MODE_LINEAR;
  sampler.addressModeU=VK_SAMPLER_ADDRESS_MODE_REPEAT; sampler.addressModeV=VK_SAMPLER_ADDRESS_MODE_REPEAT;
  sampler.addressModeW=VK_SAMPLER_ADDRESS_MODE_REPEAT; sampler.anisotropyEnable=VK_FALSE;
  sampler.maxAnisotropy=1.0F; sampler.compareEnable=VK_FALSE; sampler.minLod=0.0F; sampler.maxLod=0.0F;
  sampler.borderColor=VK_BORDER_COLOR_INT_OPAQUE_BLACK;
  if(!checkVk(vkCreateSampler(device_,&sampler,nullptr,&created.sampler),"vkCreateSampler(material texture)")) {
    destroyTextureResource(created); return false;
  }
  texture=created; return true;
}

bool VulkanContext::createDefaultMaterialTextures() {
  constexpr std::array<std::uint8_t,4> white{{255,255,255,255}};
  constexpr std::array<std::uint8_t,4> normal{{128,128,255,255}};
  if(!createTextureFromRgba(white.data(),1,1,VK_FORMAT_R8G8B8A8_UNORM,defaultWhiteTexture_)) return false;
  if(!createTextureFromRgba(normal.data(),1,1,VK_FORMAT_R8G8B8A8_UNORM,defaultNormalTexture_)) {
    destroyTextureResource(defaultWhiteTexture_); return false;
  }
  return true;
}

void VulkanContext::destroyTextureResource(TextureResource& texture) {
  if(device_!=VK_NULL_HANDLE) {
    if(texture.sampler!=VK_NULL_HANDLE) vkDestroySampler(device_,texture.sampler,nullptr);
    if(texture.view!=VK_NULL_HANDLE) vkDestroyImageView(device_,texture.view,nullptr);
    if(texture.image!=VK_NULL_HANDLE) vkDestroyImage(device_,texture.image,nullptr);
    if(texture.memory!=VK_NULL_HANDLE) vkFreeMemory(device_,texture.memory,nullptr);
  }
  texture={};
}

const VulkanContext::TextureResource& VulkanContext::resolveMaterialTexture(
    const std::string& authoredPath,bool srgb,const TextureResource& fallback) {
  if(authoredPath.empty()) return fallback;
  std::filesystem::path authored;
  try { authored=std::filesystem::u8path(authoredPath); }
  catch(const std::exception&) { return fallback; }
  std::error_code error; std::filesystem::path resolved;
  if(authored.is_absolute()) {
    if(std::filesystem::is_regular_file(authored,error)&&!error) resolved=authored;
  } else {
    error.clear(); std::filesystem::path work=std::filesystem::current_path(error);
    if(error) work=executableDirectory();
    const std::array<std::filesystem::path,3> candidates{{work/authored,executableDirectory()/authored,
      work/"Assets"/"Textures"/authored}};
    for(const auto& candidate:candidates) {
      error.clear(); if(std::filesystem::is_regular_file(candidate,error)&&!error) { resolved=candidate; break; }
    }
  }
  if(resolved.empty()) {
    const std::string missing=authoredPath+(srgb?"|srgb":"|linear");
    if(failedMaterialTextures_.insert(missing).second)
      std::cerr<<"Material texture not found; using a fallback: "<<authoredPath<<'\n';
    return fallback;
  }
  error.clear(); const auto canonical=std::filesystem::weakly_canonical(resolved,error);
  if(!error) resolved=canonical;
  const std::string key=resolved.generic_string()+(srgb?"|srgb":"|linear");
  const auto existing=materialTextureCache_.find(key);
  if(existing!=materialTextureCache_.end()) return existing->second;

  std::uint32_t width=0,height=0; std::vector<std::uint8_t> pixels;
  if(!decodeWicImageRgba(resolved,width,height,pixels)) {
    if(failedMaterialTextures_.insert(key).second)
      std::cerr<<"Texture decode failed; using a fallback: "<<resolved.string()<<'\n';
    return fallback;
  }
  TextureResource texture;
  const VkFormat format=srgb?VK_FORMAT_R8G8B8A8_SRGB:VK_FORMAT_R8G8B8A8_UNORM;
  if(!createTextureFromRgba(pixels.data(),width,height,format,texture)) {
    if(failedMaterialTextures_.insert(key).second)
      std::cerr<<"Texture upload failed; using a fallback: "<<resolved.string()<<'\n';
    return fallback;
  }
  auto result=materialTextureCache_.emplace(key,std::move(texture));
  if(!result.second) destroyTextureResource(texture);
  return result.first->second;
}

void VulkanContext::destroyMaterialTextures() {
  for(auto& [key,texture]:materialTextureCache_) { (void)key; destroyTextureResource(texture); }
  materialTextureCache_.clear(); failedMaterialTextures_.clear();
  destroyTextureResource(defaultNormalTexture_); destroyTextureResource(defaultWhiteTexture_);
}

bool VulkanContext::createIblTexture(const std::vector<glm::vec4>& pixels,
                                        std::uint32_t width,
                                        std::uint32_t height,
                                        std::uint32_t layers,
                                        std::uint32_t mipLevels,
                                        bool cube,
                                        TextureResource& texture) {
  texture = {};
  if (pixels.empty() || width == 0U || height == 0U || layers == 0U ||
      mipLevels == 0U || (cube && (layers != 6U || width != height)) ||
      (!cube && layers != 1U) || commandPool_ == VK_NULL_HANDLE ||
      (hdrFormat_ != VK_FORMAT_R16G16B16A16_SFLOAT &&
       hdrFormat_ != VK_FORMAT_R32G32B32A32_SFLOAT)) return false;

  std::vector<VkDeviceSize> mipOffsets(mipLevels);
  VkDeviceSize texelCount = 0;
  for (std::uint32_t mip = 0; mip < mipLevels; ++mip) {
    mipOffsets[mip] = texelCount;
    texelCount += static_cast<VkDeviceSize>(std::max(1U, width >> mip)) *
                  std::max(1U, height >> mip) * layers;
  }
  if (texelCount != pixels.size()) return false;

  const VkDeviceSize bytesPerPixel =
    hdrFormat_ == VK_FORMAT_R16G16B16A16_SFLOAT ? 8U : 16U;
  const VkDeviceSize uploadBytes = texelCount * bytesPerPixel;
  if (uploadBytes == 0U || uploadBytes > 512ULL * 1024ULL * 1024ULL) return false;

  std::vector<std::uint8_t> uploadData;
  try {
    uploadData.resize(static_cast<std::size_t>(uploadBytes));
  } catch (const std::bad_alloc&) {
    std::cerr << "Not enough memory to stage the IBL texture.\n";
    return false;
  }
  if (hdrFormat_ == VK_FORMAT_R16G16B16A16_SFLOAT) {
    auto* halfData = reinterpret_cast<std::uint16_t*>(uploadData.data());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
      halfData[i * 4U + 0U] = floatToHalf(pixels[i].r);
      halfData[i * 4U + 1U] = floatToHalf(pixels[i].g);
      halfData[i * 4U + 2U] = floatToHalf(pixels[i].b);
      halfData[i * 4U + 3U] = floatToHalf(pixels[i].a);
    }
  } else {
    std::memcpy(uploadData.data(), pixels.data(), static_cast<std::size_t>(uploadBytes));
  }

  VkBuffer staging = VK_NULL_HANDLE;
  VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
  if (!createBuffer(uploadBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      staging, stagingMemory)) return false;
  void* mapped = nullptr;
  if (!checkVk(vkMapMemory(device_, stagingMemory, 0, uploadBytes, 0, &mapped),
               "vkMapMemory(IBL staging)")) {
    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, stagingMemory, nullptr);
    return false;
  }
  std::memcpy(mapped, uploadData.data(), static_cast<std::size_t>(uploadBytes));
  vkUnmapMemory(device_, stagingMemory);

  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory imageMemory = VK_NULL_HANDLE;
  VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  imageInfo.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
  imageInfo.imageType = VK_IMAGE_TYPE_2D;
  imageInfo.extent = {width, height, 1};
  imageInfo.mipLevels = mipLevels;
  imageInfo.arrayLayers = layers;
  imageInfo.format = hdrFormat_;
  imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
  imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
  imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (!checkVk(vkCreateImage(device_, &imageInfo, nullptr, &image), "vkCreateImage(IBL)")) {
    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, stagingMemory, nullptr);
    return false;
  }
  VkMemoryRequirements requirements{};
  vkGetImageMemoryRequirements(device_, image, &requirements);
  VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocation.allocationSize = requirements.size;
  try {
    allocation.memoryTypeIndex = findMemoryType(requirements.memoryTypeBits,
                                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  } catch (const std::exception& exception) {
    std::cerr << exception.what() << '\n';
    vkDestroyImage(device_, image, nullptr);
    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, stagingMemory, nullptr);
    return false;
  }
  if (!checkVk(vkAllocateMemory(device_, &allocation, nullptr, &imageMemory),
               "vkAllocateMemory(IBL)") ||
      !checkVk(vkBindImageMemory(device_, image, imageMemory, 0), "vkBindImageMemory(IBL)")) {
    if (imageMemory != VK_NULL_HANDLE) vkFreeMemory(device_, imageMemory, nullptr);
    vkDestroyImage(device_, image, nullptr);
    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, stagingMemory, nullptr);
    return false;
  }

  std::vector<VkBufferImageCopy> regions;
  regions.reserve(static_cast<std::size_t>(mipLevels) * layers);
  for (std::uint32_t mip = 0; mip < mipLevels; ++mip) {
    const std::uint32_t mipWidth = std::max(1U, width >> mip);
    const std::uint32_t mipHeight = std::max(1U, height >> mip);
    const VkDeviceSize layerTexels = static_cast<VkDeviceSize>(mipWidth) * mipHeight;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
      VkBufferImageCopy region{};
      region.bufferOffset = (mipOffsets[mip] + layerTexels * layer) * bytesPerPixel;
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
      region.imageExtent = {mipWidth, mipHeight, 1};
      regions.push_back(region);
    }
  }

  VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
  VkCommandBufferAllocateInfo commandAllocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  commandAllocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  commandAllocation.commandPool = commandPool_;
  commandAllocation.commandBufferCount = 1;
  bool uploaded = checkVk(vkAllocateCommandBuffers(device_, &commandAllocation, &commandBuffer),
                          "vkAllocateCommandBuffers(IBL)");
  if (uploaded) {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    uploaded = checkVk(vkBeginCommandBuffer(commandBuffer, &begin), "vkBeginCommandBuffer(IBL)");
  }
  if (uploaded) {
    VkImageMemoryBarrier toTransfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image = image;
    toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, layers};
    toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         1, &toTransfer);
    vkCmdCopyBufferToImage(commandBuffer, staging, image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<std::uint32_t>(regions.size()), regions.data());
    VkImageMemoryBarrier toShader{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShader.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShader.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShader.image = image;
    toShader.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, layers};
    toShader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                         1, &toShader);
    uploaded = checkVk(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer(IBL)");
  }
  if (uploaded) {
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commandBuffer;
    uploaded = checkVk(vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE),
                       "vkQueueSubmit(IBL)");
    if (uploaded) uploaded = checkVk(vkQueueWaitIdle(graphicsQueue_), "vkQueueWaitIdle(IBL)");
  }
  if (commandBuffer != VK_NULL_HANDLE) vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
  vkDestroyBuffer(device_, staging, nullptr);
  vkFreeMemory(device_, stagingMemory, nullptr);
  if (!uploaded) {
    vkDestroyImage(device_, image, nullptr);
    vkFreeMemory(device_, imageMemory, nullptr);
    return false;
  }

  VkImageView view = VK_NULL_HANDLE;
  VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  viewInfo.image = image;
  viewInfo.viewType = cube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
  viewInfo.format = hdrFormat_;
  viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, layers};
  if (!checkVk(vkCreateImageView(device_, &viewInfo, nullptr, &view), "vkCreateImageView(IBL)")) {
    vkDestroyImage(device_, image, nullptr);
    vkFreeMemory(device_, imageMemory, nullptr);
    return false;
  }

  VkSampler samplerHandle = VK_NULL_HANDLE;
  VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sampler.magFilter = VK_FILTER_LINEAR;
  sampler.minFilter = VK_FILTER_LINEAR;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.anisotropyEnable = VK_FALSE;
  sampler.maxAnisotropy = 1.0F;
  sampler.compareEnable = VK_FALSE;
  sampler.minLod = 0.0F;
  sampler.maxLod = static_cast<float>(mipLevels - 1U);
  sampler.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
  if (!checkVk(vkCreateSampler(device_, &sampler, nullptr, &samplerHandle), "vkCreateSampler(IBL)")) {
    vkDestroyImageView(device_, view, nullptr);
    vkDestroyImage(device_, image, nullptr);
    vkFreeMemory(device_, imageMemory, nullptr);
    return false;
  }
  texture.image = image;
  texture.memory = imageMemory;
  texture.view = view;
  texture.sampler = samplerHandle;
  texture.format = hdrFormat_;
  return true;
}

bool VulkanContext::createDefaultIblResources() {
  render::PhysicalAtmosphereSettings atmosphereSettings;
  atmosphereSettings.sunDirection = glm::normalize(glm::vec3(0.45F, 0.80F, 0.38F));
  atmosphereSettings.turbidity = 2.2F;

  render::RadianceHdrImage sky;
  render::IblCpuMaps maps;
  render::IblGenerationSettings iblSettings;
  iblSettings.environmentSize = 128;
  iblSettings.irradianceSize = 16;
  iblSettings.prefilteredSize = 128;
  iblSettings.prefilteredMipLevels = 8;
  iblSettings.brdfSize = 64;
  iblSettings.sampleCount = 64;

  std::string generationError;
  const bool generated = render::generatePhysicalAtmosphereSky(
    sky, atmosphereSettings, &generationError) &&
    render::generateIblCpuMaps(sky, maps, iblSettings, &generationError);

  if (generated) {
    TextureResource newEnvironment, newIrradiance, newPrefiltered, newBrdf;
    const bool uploaded =
      createIblTexture(maps.environmentFaces, maps.environmentSize, maps.environmentSize,
                       6, 1, true, newEnvironment) &&
      createIblTexture(maps.irradianceFaces, maps.irradianceSize, maps.irradianceSize,
                       6, 1, true, newIrradiance) &&
      createIblTexture(maps.prefilteredFaces, maps.prefilteredSize, maps.prefilteredSize,
                       6, maps.prefilteredMipLevels, true, newPrefiltered) &&
      createIblTexture(maps.brdfLut, maps.brdfSize, maps.brdfSize, 1, 1, false, newBrdf);

    if (uploaded) {
      environmentMap_ = newEnvironment;
      irradianceMap_ = newIrradiance;
      prefilteredEnvironmentMap_ = newPrefiltered;
      brdfIntegrationLut_ = newBrdf;
      environmentLoaded_ = false;
      std::cout << "Generated physical Rayleigh/Mie sky and diffuse/specular IBL environment.\n";
      return true;
    }

    destroyTextureResource(newBrdf);
    destroyTextureResource(newPrefiltered);
    destroyTextureResource(newIrradiance);
    destroyTextureResource(newEnvironment);
    generationError = "Vulkan upload of the generated atmosphere IBL failed.";
  }

  std::cerr << "Physical atmosphere IBL unavailable; using neutral environment: "
            << generationError << '\n';
  const std::vector<glm::vec4> defaultEnvironment(6U, glm::vec4(0.035F, 0.035F, 0.035F, 1.0F));
  const std::vector<glm::vec4> defaultIrradiance(6U, glm::vec4(0.11F, 0.11F, 0.11F, 1.0F));
  const std::vector<glm::vec4> defaultBrdf{{1.0F, 0.0F, 0.0F, 1.0F}};
  if (!createIblTexture(defaultEnvironment, 1, 1, 6, 1, true, environmentMap_) ||
      !createIblTexture(defaultIrradiance, 1, 1, 6, 1, true, irradianceMap_) ||
      !createIblTexture(defaultEnvironment, 1, 1, 6, 1, true, prefilteredEnvironmentMap_) ||
      !createIblTexture(defaultBrdf, 1, 1, 1, 1, false, brdfIntegrationLut_)) {
    destroyIblTextures();
    return false;
  }
  return true;
}

void VulkanContext::destroyIblTextures() {
  destroyTextureResource(brdfIntegrationLut_);
  destroyTextureResource(prefilteredEnvironmentMap_);
  destroyTextureResource(irradianceMap_);
  destroyTextureResource(environmentMap_);
  environmentLoaded_ = false;
  environmentTimestampValid_ = false;
  environmentResolvedPath_.clear();
}

bool VulkanContext::ensureEnvironmentIbl() {
  std::error_code error;
  const auto workingDirectory = std::filesystem::current_path(error);
  const std::array<std::filesystem::path, 2> candidates{{
    (error ? executableDirectory() : workingDirectory) / "Assets" / "Environment" / "default.hdr",
    executableDirectory() / "Assets" / "Environment" / "default.hdr"
  }};
  std::filesystem::path environmentPath;
  for (const auto& candidate : candidates) {
    error.clear();
    if (std::filesystem::is_regular_file(candidate, error) && !error) {
      environmentPath = candidate;
      break;
    }
  }
  if (environmentPath.empty()) return true;
  error.clear();
  const auto timestamp = std::filesystem::last_write_time(environmentPath, error);
  if (error) return true;
  error.clear();
  const auto canonical = std::filesystem::weakly_canonical(environmentPath, error);
  if (!error) environmentPath = canonical;
  if (environmentTimestampValid_ && environmentResolvedPath_ == environmentPath &&
      environmentTimestamp_ == timestamp) return true;

  render::RadianceHdrImage source;
  std::string importError;
  if (!render::loadRadianceHdr(environmentPath, source, &importError)) {
    std::cerr << "HDR environment import failed; keeping the previous IBL: "
              << importError << '\n';
    environmentTimestamp_ = timestamp;
    environmentResolvedPath_ = environmentPath;
    environmentTimestampValid_ = true;
    return true;
  }
  render::IblCpuMaps maps;
  render::IblGenerationSettings settings;
  if (!render::generateIblCpuMaps(source, maps, settings, &importError)) {
    std::cerr << "HDR environment convolution failed; keeping the previous IBL: "
              << importError << '\n';
    environmentTimestamp_ = timestamp;
    environmentResolvedPath_ = environmentPath;
    environmentTimestampValid_ = true;
    return true;
  }

  TextureResource newEnvironment, newIrradiance, newPrefiltered, newBrdf;
  const bool created =
    createIblTexture(maps.environmentFaces, maps.environmentSize, maps.environmentSize,
                     6, 1, true, newEnvironment) &&
    createIblTexture(maps.irradianceFaces, maps.irradianceSize, maps.irradianceSize,
                     6, 1, true, newIrradiance) &&
    createIblTexture(maps.prefilteredFaces, maps.prefilteredSize, maps.prefilteredSize,
                     6, maps.prefilteredMipLevels, true, newPrefiltered) &&
    createIblTexture(maps.brdfLut, maps.brdfSize, maps.brdfSize, 1, 1, false, newBrdf);
  if (!created) {
    destroyTextureResource(newBrdf);
    destroyTextureResource(newPrefiltered);
    destroyTextureResource(newIrradiance);
    destroyTextureResource(newEnvironment);
    std::cerr << "Could not upload the generated HDR environment to the GPU; keeping the previous IBL.\n";
    environmentTimestamp_ = timestamp;
    environmentResolvedPath_ = environmentPath;
    environmentTimestampValid_ = true;
    return true;
  }
  if (!checkVk(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle(IBL replacement)")) {
    destroyTextureResource(newBrdf);
    destroyTextureResource(newPrefiltered);
    destroyTextureResource(newIrradiance);
    destroyTextureResource(newEnvironment);
    return false;
  }

  destroyTextureResource(brdfIntegrationLut_);
  destroyTextureResource(prefilteredEnvironmentMap_);
  destroyTextureResource(irradianceMap_);
  destroyTextureResource(environmentMap_);
  environmentMap_ = newEnvironment;
  irradianceMap_ = newIrradiance;
  prefilteredEnvironmentMap_ = newPrefiltered;
  brdfIntegrationLut_ = newBrdf;
  environmentLoaded_ = true;
  environmentTimestamp_ = timestamp;
  environmentResolvedPath_ = environmentPath;
  environmentTimestampValid_ = true;
  std::cout << "Loaded HDR environment and generated diffuse/specular IBL: "
            << environmentPath.string() << '\n';
  return true;
}

bool VulkanContext::updateDrawTextureDescriptors(const RenderInstance& instance,std::uint32_t frameIndex) {
  const auto found=drawUniformResources_.find(instance.entityId);
  if(found==drawUniformResources_.end()||frameIndex>=kFramesInFlight) return false;
  const std::array<const TextureResource*,9> textures{{
    &resolveMaterialTexture(instance.material.baseColorTexture,true,defaultWhiteTexture_),
    &resolveMaterialTexture(instance.material.normalTexture,false,defaultNormalTexture_),
    &resolveMaterialTexture(instance.material.metallicRoughnessTexture,false,defaultWhiteTexture_),
    &resolveMaterialTexture(instance.material.occlusionTexture,false,defaultWhiteTexture_),
    &resolveMaterialTexture(instance.material.emissiveTexture,true,defaultWhiteTexture_),
    &environmentMap_, &irradianceMap_, &prefilteredEnvironmentMap_, &brdfIntegrationLut_
  }};
  std::array<VkDescriptorImageInfo,9> infos{}; std::array<VkWriteDescriptorSet,9> writes{};
  for(std::uint32_t i=0;i<static_cast<std::uint32_t>(textures.size());++i) {
    infos[i].sampler=textures[i]->sampler; infos[i].imageView=textures[i]->view;
    infos[i].imageLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet=found->second.descriptorSets[frameIndex]; writes[i].dstBinding=i+2U;
    writes[i].descriptorCount=1; writes[i].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[i].pImageInfo=&infos[i];
  }
  vkUpdateDescriptorSets(device_,static_cast<std::uint32_t>(writes.size()),writes.data(),0,nullptr);
  return true;
}

bool VulkanContext::updateDrawUniform(const RenderInstance& instance,
                                      std::uint32_t frameIndex) {
  const auto found = drawUniformResources_.find(instance.entityId);
  if (found == drawUniformResources_.end() || frameIndex >= kFramesInFlight) return false;

  DrawUniformData data;
  data.model = instance.model;
  data.baseColor = instance.material.baseColor;
  data.materialParams = {
    std::clamp(instance.material.metallic, 0.0F, 1.0F),
    std::clamp(instance.material.roughness, 0.04F, 1.0F),
    std::clamp(instance.material.ambientOcclusion, 0.0F, 1.0F),
    static_cast<float>(instance.material.shadingModel)
  };
  data.emissiveData = glm::vec4(instance.material.emissiveColor,
                                instance.material.emissiveStrength);
  data.surfaceParams = {
    std::clamp(instance.material.clearcoat, 0.0F, 1.0F),
    std::clamp(instance.material.clearcoatRoughness, 0.04F, 1.0F),
    std::clamp(instance.material.wetness, 0.0F, 1.0F),
    std::clamp(instance.material.dustAmount, 0.0F, 1.0F)
  };
  data.lightDirectionIntensity = glm::vec4(
    instance.directionalLight.direction, instance.directionalLight.intensity);
  data.lightColor = glm::vec4(instance.directionalLight.color, instance.directionalLight.castShadows ? 1.0F : 0.0F);
  data.cameraPosition = glm::vec4(camera_.position(), 1.0F);
  data.cameraForward = glm::vec4(camera_.forward(), instance.receiveShadows ? 1.0F : 0.0F);
  data.lightViewProjection = shadowViewProjections_;
  data.shadowCascadeSplits = shadowCascadeSplits_;
  data.shadowCascadeTexelWorldSize = shadowCascadeTexelWorldSize_;
  data.shadowSettings = {shadowSettings_.cascadeBlend, shadowSettings_.depthBias,
                         shadowSettings_.normalBias,
                         shadowSettings_.debugCascadeColors ? 1.0F : 0.0F};

  void* mapped = nullptr;
  if (!checkVk(vkMapMemory(device_, found->second.memories[frameIndex], 0,
                           sizeof(DrawUniformData), 0, &mapped),
               "vkMapMemory(draw uniform)")) return false;
  std::memcpy(mapped, &data, sizeof(DrawUniformData));
  vkUnmapMemory(device_, found->second.memories[frameIndex]);
  return true;
}

void VulkanContext::destroyDrawUniformResources(std::uint64_t entityId) {
  const auto found = drawUniformResources_.find(entityId);
  if (found == drawUniformResources_.end()) return;

  if (device_ != VK_NULL_HANDLE && drawDescriptorPool_ != VK_NULL_HANDLE &&
      found->second.descriptorSets[0] != VK_NULL_HANDLE) {
    vkFreeDescriptorSets(device_, drawDescriptorPool_, kFramesInFlight,
                         found->second.descriptorSets.data());
  }
  if (device_ != VK_NULL_HANDLE) {
    for (std::uint32_t frame = 0; frame < kFramesInFlight; ++frame) {
      if (found->second.buffers[frame] != VK_NULL_HANDLE)
        vkDestroyBuffer(device_, found->second.buffers[frame], nullptr);
      if (found->second.memories[frame] != VK_NULL_HANDLE)
        vkFreeMemory(device_, found->second.memories[frame], nullptr);
    }
  }
  drawUniformResources_.erase(found);
}

void VulkanContext::destroyAllDrawUniformResources() {
  while (!drawUniformResources_.empty()) {
    destroyDrawUniformResources(drawUniformResources_.begin()->first);
  }
}

bool VulkanContext::createSwapchain(GLFWwindow* window) {
  const auto support = querySwapchainSupport(physicalDevice_, surface_);
  if (support.formats.empty() || support.presentModes.empty()) {
    std::cerr << "The selected GPU has no usable surface formats or present modes.\n";
    return false;
  }

  const auto surfaceFormat = chooseSurfaceFormat(support.formats);
  const auto presentMode = choosePresentMode(support.presentModes);
  const auto extent = chooseExtent(support.capabilities, window);
  std::uint32_t imageCount = support.capabilities.minImageCount + 1;
  if (support.capabilities.maxImageCount > 0 && imageCount > support.capabilities.maxImageCount) {
    imageCount = support.capabilities.maxImageCount;
  }

  if ((support.capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) {
    std::cerr << "The selected surface does not support color-attachment swapchain images.\n";
    return false;
  }

  VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  info.surface = surface_;
  info.minImageCount = imageCount;
  info.imageFormat = surfaceFormat.format;
  info.imageColorSpace = surfaceFormat.colorSpace;
  info.imageExtent = extent;
  info.imageArrayLayers = 1;
  info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

  const std::array queueFamilies{graphicsFamily_, presentFamily_};
  if (graphicsFamily_ != presentFamily_) {
    info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
    info.queueFamilyIndexCount = static_cast<std::uint32_t>(queueFamilies.size());
    info.pQueueFamilyIndices = queueFamilies.data();
  } else {
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }

  info.preTransform = support.capabilities.currentTransform;
  info.compositeAlpha = chooseCompositeAlpha(support.capabilities.supportedCompositeAlpha);
  info.presentMode = presentMode;
  info.clipped = VK_TRUE;

  if (!checkVk(vkCreateSwapchainKHR(device_, &info, nullptr, &swapchain_), "vkCreateSwapchainKHR")) return false;
  if (!checkVk(vkGetSwapchainImagesKHR(device_, swapchain_, &imageCount, nullptr), "vkGetSwapchainImagesKHR")) return false;

  swapchainImages_.resize(imageCount);
  if (!checkVk(vkGetSwapchainImagesKHR(device_, swapchain_, &imageCount, swapchainImages_.data()),
               "vkGetSwapchainImagesKHR")) return false;
  swapchainImageFormat_ = surfaceFormat.format;
  swapchainIsSrgb_ = surfaceFormat.format == VK_FORMAT_B8G8R8A8_SRGB ||
                     surfaceFormat.format == VK_FORMAT_R8G8B8A8_SRGB ||
                     surfaceFormat.format == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
  swapchainExtent_ = extent;
  return true;
}

bool VulkanContext::createImageView(VkImage image, VkFormat format, VkImageAspectFlags aspect,
                                    VkImageView& view) {
  VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  info.image = image;
  info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  info.format = format;
  info.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                     VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
  info.subresourceRange.aspectMask = aspect;
  info.subresourceRange.baseMipLevel = 0;
  info.subresourceRange.levelCount = 1;
  info.subresourceRange.baseArrayLayer = 0;
  info.subresourceRange.layerCount = 1;
  return checkVk(vkCreateImageView(device_, &info, nullptr, &view), "vkCreateImageView");
}

bool VulkanContext::createImageViews() {
  swapchainImageViews_.resize(swapchainImages_.size(), VK_NULL_HANDLE);
  for (std::size_t i = 0; i < swapchainImages_.size(); ++i) {
    if (!createImageView(swapchainImages_[i], swapchainImageFormat_,
                         VK_IMAGE_ASPECT_COLOR_BIT, swapchainImageViews_[i])) return false;
  }
  return true;
}

VkFormat VulkanContext::findDepthFormat() const {
  constexpr std::array candidates{
    VK_FORMAT_D32_SFLOAT,
    VK_FORMAT_D32_SFLOAT_S8_UINT,
    VK_FORMAT_D24_UNORM_S8_UINT
  };
  for (const auto format : candidates) {
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(physicalDevice_, format, &properties);
    constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                               VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((properties.optimalTilingFeatures & required) == required) {
      return format;
    }
  }
  return VK_FORMAT_UNDEFINED;
}

bool VulkanContext::createDepthResources() {
  depthFormat_ = findDepthFormat();
  if (depthFormat_ == VK_FORMAT_UNDEFINED) {
    std::cerr << "No supported depth attachment format was found.\n";
    return false;
  }

  const std::size_t count = swapchainImages_.size();
  depthImages_.resize(count, VK_NULL_HANDLE);
  depthImageMemories_.resize(count, VK_NULL_HANDLE);
  depthImageViews_.resize(count, VK_NULL_HANDLE);

  for (std::size_t i = 0; i < count; ++i) {
    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent = {swapchainExtent_.width, swapchainExtent_.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.format = depthFormat_;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (!checkVk(vkCreateImage(device_, &imageInfo, nullptr, &depthImages_[i]), "vkCreateImage(depth)")) return false;

    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device_, depthImages_[i], &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    try {
      allocation.memoryTypeIndex = findMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      return false;
    }

    if (!checkVk(vkAllocateMemory(device_, &allocation, nullptr, &depthImageMemories_[i]),
                 "vkAllocateMemory(depth)")) return false;
    if (!checkVk(vkBindImageMemory(device_, depthImages_[i], depthImageMemories_[i], 0),
                 "vkBindImageMemory(depth)")) return false;
    if (!createImageView(depthImages_[i], depthFormat_, VK_IMAGE_ASPECT_DEPTH_BIT, depthImageViews_[i])) return false;
  }
  return true;
}

VkFormat VulkanContext::findHdrFormat() const {
  constexpr std::array candidates{VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT};
  for (const auto format : candidates) {
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(physicalDevice_, format, &properties);
    constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if ((properties.optimalTilingFeatures & required) == required) return format;
  }
  return VK_FORMAT_UNDEFINED;
}

bool VulkanContext::createHdrResources() {
  hdrFormat_ = findHdrFormat();
  if (hdrFormat_ == VK_FORMAT_UNDEFINED) {
    std::cerr << "No sampled floating-point color attachment format is available for HDR.\\n";
    return false;
  }
  const std::size_t count = swapchainImages_.size();
  hdrImages_.assign(count, VK_NULL_HANDLE);
  hdrImageMemories_.assign(count, VK_NULL_HANDLE);
  hdrImageViews_.assign(count, VK_NULL_HANDLE);
  for (std::size_t i = 0; i < count; ++i) {
    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.extent = {swapchainExtent_.width, swapchainExtent_.height, 1};
    imageInfo.mipLevels = 1; imageInfo.arrayLayers = 1;
    imageInfo.format = hdrFormat_; imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT; imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (!checkVk(vkCreateImage(device_, &imageInfo, nullptr, &hdrImages_[i]), "vkCreateImage(HDR)")) return false;
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device_, hdrImages_[i], &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    try { allocation.memoryTypeIndex = findMemoryType(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return false; }
    if (!checkVk(vkAllocateMemory(device_, &allocation, nullptr, &hdrImageMemories_[i]), "vkAllocateMemory(HDR)")) return false;
    if (!checkVk(vkBindImageMemory(device_, hdrImages_[i], hdrImageMemories_[i], 0), "vkBindImageMemory(HDR)")) return false;
    if (!createImageView(hdrImages_[i], hdrFormat_, VK_IMAGE_ASPECT_COLOR_BIT, hdrImageViews_[i])) return false;
  }
  const auto createGBufferTargets = [this, count](
      std::vector<VkImage>& images, std::vector<VkDeviceMemory>& memories,
      std::vector<VkImageView>& views, const char* label) -> bool {
    images.assign(count, VK_NULL_HANDLE);
    memories.assign(count, VK_NULL_HANDLE);
    views.assign(count, VK_NULL_HANDLE);
    for (std::size_t i = 0; i < count; ++i) {
      VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      imageInfo.imageType = VK_IMAGE_TYPE_2D;
      imageInfo.extent = {swapchainExtent_.width, swapchainExtent_.height, 1};
      imageInfo.mipLevels = 1;
      imageInfo.arrayLayers = 1;
      imageInfo.format = hdrFormat_;
      imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
      imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      imageInfo.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
      imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (!checkVk(vkCreateImage(device_, &imageInfo, nullptr, &images[i]), label)) return false;

      VkMemoryRequirements requirements{};
      vkGetImageMemoryRequirements(device_, images[i], &requirements);
      VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      allocation.allocationSize = requirements.size;
      try {
        allocation.memoryTypeIndex = findMemoryType(
          requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return false;
      }
      if (!checkVk(vkAllocateMemory(device_, &allocation, nullptr, &memories[i]), label) ||
          !checkVk(vkBindImageMemory(device_, images[i], memories[i], 0), label) ||
          !createImageView(images[i], hdrFormat_, VK_IMAGE_ASPECT_COLOR_BIT, views[i])) {
        return false;
      }
    }
    return true;
  };
  if (!createGBufferTargets(gbufferNormalImages_, gbufferNormalMemories_,
                            gbufferNormalViews_, "create normal/roughness G-buffer") ||
      !createGBufferTargets(gbufferAlbedoImages_, gbufferAlbedoMemories_,
                            gbufferAlbedoViews_, "create albedo/metallic G-buffer")) return false;

  VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sampler.magFilter = VK_FILTER_LINEAR; sampler.minFilter = VK_FILTER_LINEAR;
  sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.maxAnisotropy = 1.0F; sampler.minLod = 0.0F; sampler.maxLod = 0.0F;
  return checkVk(vkCreateSampler(device_, &sampler, nullptr, &hdrSampler_), "vkCreateSampler(HDR)");
}


bool VulkanContext::createScreenSpaceRenderPass() {
  VkAttachmentDescription color{};
  color.format = hdrFormat_;
  color.samples = VK_SAMPLE_COUNT_1_BIT;
  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  color.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

  VkAttachmentReference colorReference{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
  VkSubpassDescription subpass{};
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.colorAttachmentCount = 1;
  subpass.pColorAttachments = &colorReference;

  std::array<VkSubpassDependency, 2> dependencies{};
  dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
  dependencies[0].dstSubpass = 0;
  dependencies[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  dependencies[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dependencies[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
  dependencies[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  dependencies[1].srcSubpass = 0;
  dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
  dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  dependencies[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
  dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  dependencies[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

  VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  info.attachmentCount = 1;
  info.pAttachments = &color;
  info.subpassCount = 1;
  info.pSubpasses = &subpass;
  info.dependencyCount = static_cast<std::uint32_t>(dependencies.size());
  info.pDependencies = dependencies.data();
  return checkVk(vkCreateRenderPass(device_, &info, nullptr, &screenSpaceRenderPass_),
                 "vkCreateRenderPass(screen-space effects)");
}

bool VulkanContext::createScreenSpacePipeline(const std::filesystem::path& fragmentPath,
                                               VkPipeline& pipeline) {
  std::vector<std::uint32_t> vertexCode, fragmentCode;
  const auto shaderDirectory = executableDirectory() / L"shaders";
  if (!loadShader(shaderDirectory / L"sky.vert.spv", vertexCode) ||
      !loadShader(fragmentPath, fragmentCode)) return false;

  const VkShaderModule vertexModule = createShaderModule(device_, vertexCode);
  const VkShaderModule fragmentModule = createShaderModule(device_, fragmentCode);
  if (vertexModule == VK_NULL_HANDLE || fragmentModule == VK_NULL_HANDLE) {
    if (vertexModule != VK_NULL_HANDLE) vkDestroyShaderModule(device_, vertexModule, nullptr);
    if (fragmentModule != VK_NULL_HANDLE) vkDestroyShaderModule(device_, fragmentModule, nullptr);
    return false;
  }

  VkPipelineShaderStageCreateInfo vertexStage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  vertexStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
  vertexStage.module = vertexModule;
  vertexStage.pName = "main";
  VkPipelineShaderStageCreateInfo fragmentStage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  fragmentStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  fragmentStage.module = fragmentModule;
  fragmentStage.pName = "main";
  const std::array stages{vertexStage, fragmentStage};

  VkPipelineVertexInputStateCreateInfo vertexInput{
    VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly{
    VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo viewport{
    VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = 1;
  viewport.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo raster{
    VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = VK_CULL_MODE_NONE;
  raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  raster.lineWidth = 1.0F;
  VkPipelineMultisampleStateCreateInfo multisampling{
    VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineDepthStencilStateCreateInfo depth{
    VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  depth.depthTestEnable = VK_FALSE;
  depth.depthWriteEnable = VK_FALSE;

  VkPipelineColorBlendAttachmentState attachment{};
  attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blending{
    VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  blending.attachmentCount = 1;
  blending.pAttachments = &attachment;

  const std::array dynamicStates{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = static_cast<std::uint32_t>(dynamicStates.size());
  dynamic.pDynamicStates = dynamicStates.data();

  VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  info.stageCount = static_cast<std::uint32_t>(stages.size());
  info.pStages = stages.data();
  info.pVertexInputState = &vertexInput;
  info.pInputAssemblyState = &assembly;
  info.pViewportState = &viewport;
  info.pRasterizationState = &raster;
  info.pMultisampleState = &multisampling;
  info.pDepthStencilState = &depth;
  info.pColorBlendState = &blending;
  info.pDynamicState = &dynamic;
  info.layout = screenSpacePipelineLayout_;
  info.renderPass = screenSpaceRenderPass_;
  info.subpass = 0;
  const bool success = checkVk(vkCreateGraphicsPipelines(
    device_, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
    "vkCreateGraphicsPipelines(screen-space)");

  vkDestroyShaderModule(device_, fragmentModule, nullptr);
  vkDestroyShaderModule(device_, vertexModule, nullptr);
  return success;
}

bool VulkanContext::createScreenSpaceResources() {
  if (!createScreenSpaceRenderPass()) return false;

  screenSpaceExtent_ = {
    std::max(1U, swapchainExtent_.width / 2U),
    std::max(1U, swapchainExtent_.height / 2U)
  };

  VkSamplerCreateInfo linearSampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  linearSampler.magFilter = VK_FILTER_LINEAR;
  linearSampler.minFilter = VK_FILTER_LINEAR;
  linearSampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  linearSampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  linearSampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  linearSampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  linearSampler.maxAnisotropy = 1.0F;
  linearSampler.minLod = 0.0F;
  linearSampler.maxLod = 0.0F;
  if (!checkVk(vkCreateSampler(device_, &linearSampler, nullptr, &screenSpaceSampler_),
               "vkCreateSampler(screen-space linear)")) return false;

  VkSamplerCreateInfo pointSampler = linearSampler;
  pointSampler.magFilter = VK_FILTER_NEAREST;
  pointSampler.minFilter = VK_FILTER_NEAREST;
  pointSampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  if (!checkVk(vkCreateSampler(device_, &pointSampler, nullptr, &depthSampler_),
               "vkCreateSampler(screen-space depth)")) return false;

  const std::size_t count = swapchainImages_.size();
  ssrTargets_.resize(count);
  ssgiTargets_.resize(count);
  screenSpaceFrames_.resize(count);

  const auto createTarget = [this](ScreenSpaceImageTarget& target, const char* label) -> bool {
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.extent = {screenSpaceExtent_.width, screenSpaceExtent_.height, 1};
    image.mipLevels = 1;
    image.arrayLayers = 1;
    image.format = hdrFormat_;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    image.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (!checkVk(vkCreateImage(device_, &image, nullptr, &target.image), label)) return false;

    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device_, target.image, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    try {
      allocation.memoryTypeIndex = findMemoryType(
        requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\\n';
      return false;
    }
    if (!checkVk(vkAllocateMemory(device_, &allocation, nullptr, &target.memory), label) ||
        !checkVk(vkBindImageMemory(device_, target.image, target.memory, 0), label) ||
        !createImageView(target.image, hdrFormat_, VK_IMAGE_ASPECT_COLOR_BIT, target.view)) {
      return false;
    }

    VkFramebufferCreateInfo framebuffer{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    framebuffer.renderPass = screenSpaceRenderPass_;
    framebuffer.attachmentCount = 1;
    framebuffer.pAttachments = &target.view;
    framebuffer.width = screenSpaceExtent_.width;
    framebuffer.height = screenSpaceExtent_.height;
    framebuffer.layers = 1;
    return checkVk(vkCreateFramebuffer(device_, &framebuffer, nullptr, &target.framebuffer), label);
  };

  for (std::size_t i = 0; i < count; ++i) {
    if (!createTarget(ssrTargets_[i], "create SSR half-resolution target") ||
        !createTarget(ssgiTargets_[i], "create SSGI half-resolution target")) return false;
    auto& frame = screenSpaceFrames_[i];
    if (!createBuffer(sizeof(ScreenSpaceUniformData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        frame.uniformBuffer, frame.uniformMemory)) return false;
  }

  std::array<VkDescriptorSetLayoutBinding, 7> bindings{};
  bindings[0].binding = 0;
  bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  bindings[0].descriptorCount = 1;
  bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  for (std::uint32_t binding = 1; binding < static_cast<std::uint32_t>(bindings.size()); ++binding) {
    bindings[binding].binding = binding;
    bindings[binding].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[binding].descriptorCount = 1;
    bindings[binding].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  }
  VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  layout.bindingCount = static_cast<std::uint32_t>(bindings.size());
  layout.pBindings = bindings.data();
  if (!checkVk(vkCreateDescriptorSetLayout(
      device_, &layout, nullptr, &screenSpaceDescriptorSetLayout_),
      "vkCreateDescriptorSetLayout(screen-space)")) return false;

  const std::array<VkDescriptorPoolSize, 2> poolSizes{{
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, static_cast<std::uint32_t>(count)},
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<std::uint32_t>(count * 6U)}
  }};
  VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool.maxSets = static_cast<std::uint32_t>(count);
  pool.poolSizeCount = static_cast<std::uint32_t>(poolSizes.size());
  pool.pPoolSizes = poolSizes.data();
  if (!checkVk(vkCreateDescriptorPool(
      device_, &pool, nullptr, &screenSpaceDescriptorPool_),
      "vkCreateDescriptorPool(screen-space)")) return false;

  std::vector<VkDescriptorSetLayout> layouts(count, screenSpaceDescriptorSetLayout_);
  std::vector<VkDescriptorSet> descriptorSets(count, VK_NULL_HANDLE);
  VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  allocation.descriptorPool = screenSpaceDescriptorPool_;
  allocation.descriptorSetCount = static_cast<std::uint32_t>(count);
  allocation.pSetLayouts = layouts.data();
  if (!checkVk(vkAllocateDescriptorSets(
      device_, &allocation, descriptorSets.data()),
      "vkAllocateDescriptorSets(screen-space)")) return false;

  for (std::size_t i = 0; i < count; ++i) {
    screenSpaceFrames_[i].descriptorSet = descriptorSets[i];
  }

  VkPipelineLayoutCreateInfo pipelineLayout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pipelineLayout.setLayoutCount = 1;
  pipelineLayout.pSetLayouts = &screenSpaceDescriptorSetLayout_;
  if (!checkVk(vkCreatePipelineLayout(
      device_, &pipelineLayout, nullptr, &screenSpacePipelineLayout_),
      "vkCreatePipelineLayout(screen-space)")) return false;

  if (!createScreenSpacePipeline(executableDirectory() / L"shaders" / L"ssr.frag.spv",
                                 ssrPipeline_) ||
      !createScreenSpacePipeline(executableDirectory() / L"shaders" / L"ssgi.frag.spv",
                                 ssgiPipeline_)) return false;

  for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(count); ++i) {
    // Initial descriptors are valid immediately; they are refreshed again before
    // each frame so a newly imported HDR environment is always observed.
    if (!updateScreenSpaceResources(i, glm::vec4(0.0F, 0.0F,
        static_cast<float>(swapchainExtent_.width), static_cast<float>(swapchainExtent_.height)),
        screenSpaceSettings_)) return false;
  }
  return true;
}

bool VulkanContext::updateScreenSpaceResources(std::uint32_t imageIndex,
                                                const glm::vec4& viewportRect,
                                                const render::ScreenSpaceSettings& settings) {
  if (imageIndex >= screenSpaceFrames_.size() ||
      imageIndex >= hdrImageViews_.size() || imageIndex >= depthImageViews_.size() ||
      imageIndex >= gbufferNormalViews_.size() || imageIndex >= gbufferAlbedoViews_.size()) return false;

  const auto safeSettings = render::sanitizeScreenSpaceSettings(settings);
  const float width = static_cast<float>(swapchainExtent_.width);
  const float height = static_cast<float>(swapchainExtent_.height);
  const float aspect = width / std::max(height, 1.0F);
  const glm::mat4 viewProjection = camera_.viewProjection(aspect);
  ScreenSpaceUniformData data;
  const float viewportAspect = viewportRect.z > 1.0F && viewportRect.w > 1.0F
    ? viewportRect.z / viewportRect.w : aspect;
  const glm::mat4 screenViewProjection = camera_.viewProjection(viewportAspect);
  data.inverseViewProjection = glm::inverse(screenViewProjection);
  data.viewProjection = screenViewProjection;
  data.cameraPosition = glm::vec4(camera_.position(), 1.0F);
  data.viewportUvTransform = {
    std::clamp(viewportRect.x / std::max(width, 1.0F), 0.0F, 1.0F),
    std::clamp(viewportRect.y / std::max(height, 1.0F), 0.0F, 1.0F),
    std::clamp(viewportRect.z / std::max(width, 1.0F), 0.0F, 1.0F),
    std::clamp(viewportRect.w / std::max(height, 1.0F), 0.0F, 1.0F)
  };
  data.screenInfo = {width, height, 1.0F / std::max(width, 1.0F),
                     1.0F / std::max(height, 1.0F)};
  data.traceParameters = {
    safeSettings.reflectionsEnabled ? safeSettings.reflectionMaxDistance : 0.0F,
    safeSettings.reflectionThickness,
    safeSettings.indirectRadiusPixels,
    safeSettings.indirectLightingEnabled ? 1.0F : 0.0F
  };

  auto& frame = screenSpaceFrames_[imageIndex];
  void* mapped = nullptr;
  if (!checkVk(vkMapMemory(device_, frame.uniformMemory, 0,
                           sizeof(ScreenSpaceUniformData), 0, &mapped),
               "vkMapMemory(screen-space uniforms)")) return false;
  std::memcpy(mapped, &data, sizeof(data));
  vkUnmapMemory(device_, frame.uniformMemory);

  VkDescriptorBufferInfo bufferInfo{};
  bufferInfo.buffer = frame.uniformBuffer;
  bufferInfo.offset = 0;
  bufferInfo.range = sizeof(ScreenSpaceUniformData);

  const std::array<VkDescriptorImageInfo, 6> images{{
    {hdrSampler_, hdrImageViews_[imageIndex], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    {depthSampler_, depthImageViews_[imageIndex], VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
    {screenSpaceSampler_, gbufferNormalViews_[imageIndex], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    {screenSpaceSampler_, gbufferAlbedoViews_[imageIndex], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    {prefilteredEnvironmentMap_.sampler, prefilteredEnvironmentMap_.view,
     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    {brdfIntegrationLut_.sampler, brdfIntegrationLut_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
  }};
  std::array<VkWriteDescriptorSet, 7> writes{};
  writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  writes[0].dstSet = frame.descriptorSet;
  writes[0].dstBinding = 0;
  writes[0].descriptorCount = 1;
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  writes[0].pBufferInfo = &bufferInfo;
  for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(images.size()); ++i) {
    writes[i + 1U].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i + 1U].dstSet = frame.descriptorSet;
    writes[i + 1U].dstBinding = i + 1U;
    writes[i + 1U].descriptorCount = 1;
    writes[i + 1U].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[i + 1U].pImageInfo = &images[i];
  }
  vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()),
                         writes.data(), 0, nullptr);
  return true;
}

void VulkanContext::cleanupScreenSpaceResources() {
  if (ssrPipeline_ != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, ssrPipeline_, nullptr);
    ssrPipeline_ = VK_NULL_HANDLE;
  }
  if (ssgiPipeline_ != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, ssgiPipeline_, nullptr);
    ssgiPipeline_ = VK_NULL_HANDLE;
  }
  if (screenSpacePipelineLayout_ != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device_, screenSpacePipelineLayout_, nullptr);
    screenSpacePipelineLayout_ = VK_NULL_HANDLE;
  }

  // Release descriptor sets before their image views, samplers or uniform buffers.
  if (screenSpaceDescriptorPool_ != VK_NULL_HANDLE) {
    vkDestroyDescriptorPool(device_, screenSpaceDescriptorPool_, nullptr);
    screenSpaceDescriptorPool_ = VK_NULL_HANDLE;
  }
  if (screenSpaceDescriptorSetLayout_ != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, screenSpaceDescriptorSetLayout_, nullptr);
    screenSpaceDescriptorSetLayout_ = VK_NULL_HANDLE;
  }

  const auto destroyTargets = [this](std::vector<ScreenSpaceImageTarget>& targets) {
    for (auto& target : targets) {
      if (target.framebuffer != VK_NULL_HANDLE)
        vkDestroyFramebuffer(device_, target.framebuffer, nullptr);
      if (target.view != VK_NULL_HANDLE)
        vkDestroyImageView(device_, target.view, nullptr);
      if (target.image != VK_NULL_HANDLE)
        vkDestroyImage(device_, target.image, nullptr);
      if (target.memory != VK_NULL_HANDLE)
        vkFreeMemory(device_, target.memory, nullptr);
      target = {};
    }
    targets.clear();
  };
  destroyTargets(ssrTargets_);
  destroyTargets(ssgiTargets_);

  for (auto& frame : screenSpaceFrames_) {
    if (frame.uniformBuffer != VK_NULL_HANDLE)
      vkDestroyBuffer(device_, frame.uniformBuffer, nullptr);
    if (frame.uniformMemory != VK_NULL_HANDLE)
      vkFreeMemory(device_, frame.uniformMemory, nullptr);
    frame = {};
  }
  screenSpaceFrames_.clear();

  if (screenSpaceSampler_ != VK_NULL_HANDLE) {
    vkDestroySampler(device_, screenSpaceSampler_, nullptr);
    screenSpaceSampler_ = VK_NULL_HANDLE;
  }
  if (depthSampler_ != VK_NULL_HANDLE) {
    vkDestroySampler(device_, depthSampler_, nullptr);
    depthSampler_ = VK_NULL_HANDLE;
  }
  if (screenSpaceRenderPass_ != VK_NULL_HANDLE) {
    vkDestroyRenderPass(device_, screenSpaceRenderPass_, nullptr);
    screenSpaceRenderPass_ = VK_NULL_HANDLE;
  }
  screenSpaceExtent_ = {};
}

void VulkanContext::cleanupHdrResources() {
  if (hdrSampler_ != VK_NULL_HANDLE) {
    vkDestroySampler(device_, hdrSampler_, nullptr);
    hdrSampler_ = VK_NULL_HANDLE;
  }
  const auto destroyImages = [this](
      std::vector<VkImageView>& views,
      std::vector<VkImage>& images,
      std::vector<VkDeviceMemory>& memories) {
    for (const auto view : views) if (view != VK_NULL_HANDLE) vkDestroyImageView(device_, view, nullptr);
    views.clear();
    for (const auto image : images) if (image != VK_NULL_HANDLE) vkDestroyImage(device_, image, nullptr);
    images.clear();
    for (const auto memory : memories) if (memory != VK_NULL_HANDLE) vkFreeMemory(device_, memory, nullptr);
    memories.clear();
  };
  destroyImages(gbufferNormalViews_, gbufferNormalImages_, gbufferNormalMemories_);
  destroyImages(gbufferAlbedoViews_, gbufferAlbedoImages_, gbufferAlbedoMemories_);
  destroyImages(hdrImageViews_, hdrImages_, hdrImageMemories_);
  hdrFormat_ = VK_FORMAT_UNDEFINED;
}

void VulkanContext::cleanupShadowResources() {
  for (auto& framebuffer : shadowFramebuffers_) {
    if (framebuffer != VK_NULL_HANDLE) vkDestroyFramebuffer(device_, framebuffer, nullptr);
    framebuffer = VK_NULL_HANDLE;
  }
  if (shadowPipeline_ != VK_NULL_HANDLE) {
    vkDestroyPipeline(device_, shadowPipeline_, nullptr);
    shadowPipeline_ = VK_NULL_HANDLE;
  }
  if (shadowPipelineLayout_ != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device_, shadowPipelineLayout_, nullptr);
    shadowPipelineLayout_ = VK_NULL_HANDLE;
  }
  if (shadowRenderPass_ != VK_NULL_HANDLE) {
    vkDestroyRenderPass(device_, shadowRenderPass_, nullptr);
    shadowRenderPass_ = VK_NULL_HANDLE;
  }
  if (shadowSampler_ != VK_NULL_HANDLE) {
    vkDestroySampler(device_, shadowSampler_, nullptr);
    shadowSampler_ = VK_NULL_HANDLE;
  }
  for (auto& view : shadowCascadeViews_) {
    if (view != VK_NULL_HANDLE) vkDestroyImageView(device_, view, nullptr);
    view = VK_NULL_HANDLE;
  }
  if (shadowImageView_ != VK_NULL_HANDLE) {
    vkDestroyImageView(device_, shadowImageView_, nullptr);
    shadowImageView_ = VK_NULL_HANDLE;
  }
  if (shadowImage_ != VK_NULL_HANDLE) {
    vkDestroyImage(device_, shadowImage_, nullptr);
    shadowImage_ = VK_NULL_HANDLE;
  }
  if (shadowImageMemory_ != VK_NULL_HANDLE) {
    vkFreeMemory(device_, shadowImageMemory_, nullptr);
    shadowImageMemory_ = VK_NULL_HANDLE;
  }
}

void VulkanContext::cleanupSwapchain() {
  for (const auto framebuffer : sceneFramebuffers_)
    if (framebuffer != VK_NULL_HANDLE) vkDestroyFramebuffer(device_, framebuffer, nullptr);
  sceneFramebuffers_.clear();
  for (const auto framebuffer : swapchainFramebuffers_)
    if (framebuffer != VK_NULL_HANDLE) vkDestroyFramebuffer(device_, framebuffer, nullptr);
  swapchainFramebuffers_.clear();

  if (skyPipeline_ != VK_NULL_HANDLE) { vkDestroyPipeline(device_, skyPipeline_, nullptr); skyPipeline_ = VK_NULL_HANDLE; }
  if (skyPipelineLayout_ != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device_, skyPipelineLayout_, nullptr); skyPipelineLayout_ = VK_NULL_HANDLE; }
  if (graphicsPipeline_ != VK_NULL_HANDLE) { vkDestroyPipeline(device_, graphicsPipeline_, nullptr); graphicsPipeline_ = VK_NULL_HANDLE; }
  if (pipelineLayout_ != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr); pipelineLayout_ = VK_NULL_HANDLE; }
  if (toneMapPipeline_ != VK_NULL_HANDLE) { vkDestroyPipeline(device_, toneMapPipeline_, nullptr); toneMapPipeline_ = VK_NULL_HANDLE; }
  if (toneMapPipelineLayout_ != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device_, toneMapPipelineLayout_, nullptr); toneMapPipelineLayout_ = VK_NULL_HANDLE; }

  // Descriptor pools are destroyed before the images they reference. Screen-space
  // descriptors also point at the shared G-buffer, depth and environment resources.
  if (toneMapDescriptorPool_ != VK_NULL_HANDLE) {
    vkDestroyDescriptorPool(device_, toneMapDescriptorPool_, nullptr);
    toneMapDescriptorPool_ = VK_NULL_HANDLE;
  }
  toneMapDescriptorSets_.clear();
  if (toneMapDescriptorSetLayout_ != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, toneMapDescriptorSetLayout_, nullptr);
    toneMapDescriptorSetLayout_ = VK_NULL_HANDLE;
  }
  cleanupScreenSpaceResources();
  cleanupDepthResources();
  cleanupHdrResources();

  if (sceneRenderPass_ != VK_NULL_HANDLE) { vkDestroyRenderPass(device_, sceneRenderPass_, nullptr); sceneRenderPass_ = VK_NULL_HANDLE; }
  if (renderPass_ != VK_NULL_HANDLE) { vkDestroyRenderPass(device_, renderPass_, nullptr); renderPass_ = VK_NULL_HANDLE; }
  for (const auto view : swapchainImageViews_) if (view != VK_NULL_HANDLE) vkDestroyImageView(device_, view, nullptr);
  swapchainImageViews_.clear();
  swapchainImages_.clear();
  if (swapchain_ != VK_NULL_HANDLE) { vkDestroySwapchainKHR(device_, swapchain_, nullptr); swapchain_ = VK_NULL_HANDLE; }
}

bool VulkanContext::createImGuiDescriptorPool() {
  const std::array<VkDescriptorPoolSize, 11> sizes{{
    {VK_DESCRIPTOR_TYPE_SAMPLER, 1000}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000},
    {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000},
    {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000}, {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000},
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000},
    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000},
    {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000}
  }};
  VkDescriptorPoolCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  info.maxSets = 11000;
  info.poolSizeCount = static_cast<std::uint32_t>(sizes.size());
  info.pPoolSizes = sizes.data();
  return checkVk(vkCreateDescriptorPool(device_, &info, nullptr, &imguiDescriptorPool_),
                 "vkCreateDescriptorPool(ImGui)");
}
bool VulkanContext::initializeImGuiRenderer() {
  if (imguiVulkanInitialized_) return true;
  ImGui_ImplVulkan_InitInfo info{};
  info.Instance = instance_; info.PhysicalDevice = physicalDevice_; info.Device = device_;
  info.QueueFamily = graphicsFamily_; info.Queue = graphicsQueue_;
  info.DescriptorPool = imguiDescriptorPool_; info.RenderPass = renderPass_;
  info.MinImageCount = std::max(2U, static_cast<std::uint32_t>(swapchainImages_.size()) - 1U);
  info.ImageCount = std::max(info.MinImageCount, static_cast<std::uint32_t>(swapchainImages_.size()));
  info.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
  if (!ImGui_ImplVulkan_Init(&info)) {
    std::cerr << "Dear ImGui Vulkan backend initialization failed.\n"; return false;
  }
  imguiVulkanInitialized_ = true; return true;
}
void VulkanContext::shutdownImGuiRenderer() {
  if (imguiVulkanInitialized_) { ImGui_ImplVulkan_Shutdown(); imguiVulkanInitialized_ = false; }
}
bool VulkanContext::initializeEditorUi(GLFWwindow* window) {
  IMGUI_CHECKVERSION(); ImGui::CreateContext(); imguiContextInitialized_ = true;
  ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  if (!ImGui_ImplGlfw_InitForVulkan(window, true)) {
    std::cerr << "Dear ImGui GLFW backend initialization failed.\n"; return false;
  }
  imguiGlfwInitialized_ = true; return initializeImGuiRenderer();
}
void VulkanContext::beginEditorFrame() {
  if (!imguiContextInitialized_ || !imguiGlfwInitialized_ || !imguiVulkanInitialized_) return;
  ImGui_ImplVulkan_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame();
}
void VulkanContext::shutdownEditorUi() {
  shutdownImGuiRenderer();
  if (imguiGlfwInitialized_) { ImGui_ImplGlfw_Shutdown(); imguiGlfwInitialized_ = false; }
  if (imguiContextInitialized_) { ImGui::DestroyContext(); imguiContextInitialized_ = false; }
}
void VulkanContext::waitIdle() const {
  if (device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(device_);
}

void VulkanContext::shutdown() {
  if (device_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(device_);
    shutdownEditorUi();
    destroyImportedMeshBuffers();
    destroyAllDrawUniformResources();
    cleanupSwapchain();
    destroyMaterialTextures();
    destroyIblTextures();
    cleanupShadowResources();

    if (vertexBuffer_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, vertexBuffer_, nullptr);
    if (vertexBufferMemory_ != VK_NULL_HANDLE) vkFreeMemory(device_, vertexBufferMemory_, nullptr);
    if (indexBuffer_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, indexBuffer_, nullptr);
    if (indexBufferMemory_ != VK_NULL_HANDLE) vkFreeMemory(device_, indexBufferMemory_, nullptr);
    vertexBuffer_ = VK_NULL_HANDLE;
    vertexBufferMemory_ = VK_NULL_HANDLE;
    indexBuffer_ = VK_NULL_HANDLE;
    indexBufferMemory_ = VK_NULL_HANDLE;

    for (std::uint32_t i = 0; i < kFramesInFlight; ++i) {
      if (imageAvailableSemaphores_[i] != VK_NULL_HANDLE)
        vkDestroySemaphore(device_, imageAvailableSemaphores_[i], nullptr);
      if (renderFinishedSemaphores_[i] != VK_NULL_HANDLE)
        vkDestroySemaphore(device_, renderFinishedSemaphores_[i], nullptr);
      if (inFlightFences_[i] != VK_NULL_HANDLE)
        vkDestroyFence(device_, inFlightFences_[i], nullptr);
      imageAvailableSemaphores_[i] = VK_NULL_HANDLE;
      renderFinishedSemaphores_[i] = VK_NULL_HANDLE;
      inFlightFences_[i] = VK_NULL_HANDLE;
    }

    if (commandPool_ != VK_NULL_HANDLE) {
      vkDestroyCommandPool(device_, commandPool_, nullptr);
      commandPool_ = VK_NULL_HANDLE;
    }
    if (imguiDescriptorPool_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(device_, imguiDescriptorPool_, nullptr);
      imguiDescriptorPool_ = VK_NULL_HANDLE;
    }
    if (drawDescriptorPool_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(device_, drawDescriptorPool_, nullptr);
      drawDescriptorPool_ = VK_NULL_HANDLE;
    }
    if (drawDescriptorSetLayout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(device_, drawDescriptorSetLayout_, nullptr);
      drawDescriptorSetLayout_ = VK_NULL_HANDLE;
    }
    vkDestroyDevice(device_, nullptr);
    device_ = VK_NULL_HANDLE;
  }

  if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
    vkDestroySurfaceKHR(instance_, surface_, nullptr);
    surface_ = VK_NULL_HANDLE;
  }
  if (instance_ != VK_NULL_HANDLE) {
    vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
  }

  physicalDevice_ = VK_NULL_HANDLE;
  graphicsQueue_ = VK_NULL_HANDLE;
  presentQueue_ = VK_NULL_HANDLE;
  initialized_ = false;
  currentFrame_ = 0;
  indexCount_ = 0;
  deviceName_ = "Not selected";
}

} // namespace rage
