#pragma once

#include <filesystem>
#include <string>

namespace rage {

struct CookedAsset {
  std::filesystem::path source;
  std::filesystem::path destination;
  std::uintmax_t sizeBytes{0};
};

class AssetCooker final {
public:
  bool cookFile(const std::filesystem::path& source,
                const std::filesystem::path& outputRoot,
                const std::filesystem::path& relativeDestination,
                CookedAsset& result, std::string* error = nullptr) const;
};

} // namespace rage
