#version 450

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outDepthRange;
layout(set = 0, binding = 0) uniform sampler2D sourceDepthOrRange;
layout(push_constant) uniform DepthPyramidSettings {
  int sourceIsRange;
} settings;

void main() {
  ivec2 sourceSize = textureSize(sourceDepthOrRange, 0);
  ivec2 base = ivec2(gl_FragCoord.xy) * 2;
  float minimumDepth = 1.0;
  float maximumDepth = 0.0;

  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 2; ++x) {
      ivec2 pixel = min(base + ivec2(x, y), sourceSize - 1);
      vec4 sampleValue = texelFetch(sourceDepthOrRange, pixel, 0);
      float sampleMinimum = settings.sourceIsRange != 0 ? sampleValue.r : sampleValue.r;
      float sampleMaximum = settings.sourceIsRange != 0 ? sampleValue.g : sampleValue.r;
      minimumDepth = min(minimumDepth, sampleMinimum);
      maximumDepth = max(maximumDepth, sampleMaximum);
    }
  }

  outDepthRange = vec4(minimumDepth, maximumDepth, 0.0, 1.0);
}
