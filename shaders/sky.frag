#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 7) uniform samplerCube environmentMap;

layout(push_constant) uniform SkyPushConstants {
  mat4 inverseViewProjection;
  vec4 cameraPosition;
} sky;

void main() {
  const vec2 ndc = uv * 2.0 - 1.0;
  vec4 nearPoint = sky.inverseViewProjection * vec4(ndc, 0.0, 1.0);
  vec4 farPoint = sky.inverseViewProjection * vec4(ndc, 1.0, 1.0);
  const float nearW = abs(nearPoint.w) < 1.0e-6
    ? (nearPoint.w < 0.0 ? -1.0e-6 : 1.0e-6) : nearPoint.w;
  const float farW = abs(farPoint.w) < 1.0e-6
    ? (farPoint.w < 0.0 ? -1.0e-6 : 1.0e-6) : farPoint.w;
  nearPoint /= nearW;
  farPoint /= farW;
  const vec3 rayDirection = normalize(farPoint.xyz - sky.cameraPosition.xyz);
  const vec3 skyRadiance = textureLod(environmentMap, rayDirection, 0.0).rgb;
  outColor = vec4(max(skyRadiance, vec3(0.0)), 1.0);
}
