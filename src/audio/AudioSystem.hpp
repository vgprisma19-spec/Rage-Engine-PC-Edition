#pragma once

#include <filesystem>
#include <string>

namespace rage {

// Windows WAV playback backend. This is a single-channel baseline; spatial mixing,
// streaming, voice management and advanced DSP are separate audio milestones.
class AudioSystem final {
public:
  bool playWave(const std::filesystem::path& path, bool loop = false, std::string* error = nullptr) const;
  void stop() const;
};

} // namespace rage
