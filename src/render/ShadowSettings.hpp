#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

namespace rage::render {

// Directional shadow settings are shared by the editor and renderer. Values are
// intentionally independent of materials and are clamped at the renderer boundary.
struct ShadowSettings {
  float maxDistance{300.0F};
  float splitLambda{0.65F};
  float cascadeBlend{0.10F};
  float depthBias{0.0007F};
  float normalBias{0.35F}; // fraction of one shadow-map texel
  bool debugCascadeColors{false};
};

inline float sanitizeShadowDistance(float value) {
  return std::isfinite(value) ? std::clamp(value, 25.0F, 5000.0F) : 300.0F;
}

inline float sanitizeShadowSplitLambda(float value) {
  return std::isfinite(value) ? std::clamp(value, 0.0F, 1.0F) : 0.65F;
}

inline float sanitizeShadowCascadeBlend(float value) {
  return std::isfinite(value) ? std::clamp(value, 0.0F, 0.25F) : 0.10F;
}

inline float sanitizeShadowDepthBias(float value) {
  return std::isfinite(value) ? std::clamp(value, 0.00001F, 0.01F) : 0.0007F;
}

inline float sanitizeShadowNormalBias(float value) {
  return std::isfinite(value) ? std::clamp(value, 0.0F, 2.0F) : 0.35F;
}

inline glm::vec4 calculateShadowCascadeSplits(float nearPlane, float farPlane,
                                               float splitLambda) {
  nearPlane = std::isfinite(nearPlane) ? std::max(nearPlane, 0.001F) : 0.1F;
  farPlane = std::isfinite(farPlane) ? std::max(farPlane, nearPlane + 1.0F) : 300.0F;
  splitLambda = sanitizeShadowSplitLambda(splitLambda);
  glm::vec4 result{0.0F};
  for (std::uint32_t cascade = 0; cascade < 4; ++cascade) {
    const float fraction = static_cast<float>(cascade + 1U) / 4.0F;
    const float logarithmic = nearPlane * std::pow(farPlane / nearPlane, fraction);
    const float uniform = nearPlane + (farPlane - nearPlane) * fraction;
    result[static_cast<glm::length_t>(cascade)] =
      splitLambda * logarithmic + (1.0F - splitLambda) * uniform;
  }
  result.w = farPlane;
  return result;
}

// The next cascade starts inside the previous split interval. This overlap is
// required by the fragment shader's cross-fade; without it, the next shadow map
// has no valid projection for pixels in the transition band.
inline float calculateShadowCascadeNearPlane(std::uint32_t cascade,
                                              const glm::vec4& splits,
                                              float nearPlane, float cascadeBlend) {
  nearPlane = std::isfinite(nearPlane) ? std::max(nearPlane, 0.001F) : 0.1F;
  if (cascade == 0U) return nearPlane;
  if (cascade > 3U) cascade = 3U;
  const float previous = splits[static_cast<glm::length_t>(cascade - 1U)];
  const float beforePrevious = cascade == 1U
    ? nearPlane : splits[static_cast<glm::length_t>(cascade - 2U)];
  const float interval = std::max(previous - beforePrevious, 0.0F);
  return std::max(nearPlane,
                  previous - interval * sanitizeShadowCascadeBlend(cascadeBlend));
}

} // namespace rage::render
