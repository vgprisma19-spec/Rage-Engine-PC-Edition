#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D hdrScene;
layout(set = 0, binding = 1) uniform sampler2D ssrReflectionDelta;
layout(set = 0, binding = 2) uniform sampler2D ssgiIndirectDiffuse;

layout(push_constant) uniform ToneMapSettings {
  int swapchainIsSrgb;
  float exposureMultiplier;
  float ssgiStrength;
  float ssrStrength;
  // xy = normalized origin of the editor viewport inside the full HDR target;
  // zw = normalized size of that viewport.
  vec4 viewportUvTransform;
} settings;

vec3 acesFitted(vec3 color) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((color * (a * color + b)) /
               (color * (c * color + d) + e), 0.0, 1.0);
}

void main() {
  vec2 sceneUv = settings.viewportUvTransform.xy +
                 uv * settings.viewportUvTransform.zw;
  vec3 baseHdr = texture(hdrScene, sceneUv).rgb;
  vec4 ssr = texture(ssrReflectionDelta, sceneUv);
  vec3 ssgi = texture(ssgiIndirectDiffuse, sceneUv).rgb;
  vec3 hdr = baseHdr + ssgi * max(settings.ssgiStrength, 0.0) +
             ssr.rgb * clamp(ssr.a, 0.0, 1.0) * max(settings.ssrStrength, 0.0);
  hdr = max(hdr * max(settings.exposureMultiplier, 0.0), vec3(0.0));
  vec3 mapped = acesFitted(hdr);
  // sRGB swapchain images perform the linear-to-sRGB conversion in hardware.
  if (settings.swapchainIsSrgb == 0) {
    mapped = pow(mapped, vec3(1.0 / 2.2));
  }
  outColor = vec4(mapped, 1.0);
}
