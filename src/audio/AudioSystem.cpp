#include "audio/AudioSystem.hpp"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>

namespace rage {

bool AudioSystem::playWave(const std::filesystem::path& path, bool loop, std::string* error) const {
  const DWORD flags = SND_FILENAME | SND_ASYNC | (loop ? SND_LOOP : 0U);
  if (PlaySoundW(path.c_str(), nullptr, flags) == FALSE) {
    if (error) *error = "Windows audio could not play WAV file: " + path.string();
    return false;
  }
  if (error) error->clear();
  return true;
}

void AudioSystem::stop() const {
  PlaySoundW(nullptr, nullptr, 0);
}

} // namespace rage
