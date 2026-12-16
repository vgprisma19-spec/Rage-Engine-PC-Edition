#include "assets/AssetCooker.hpp"

#include <system_error>

namespace rage {

bool AssetCooker::cookFile(const std::filesystem::path& source,
                           const std::filesystem::path& outputRoot,
                           const std::filesystem::path& relativeDestination,
                           CookedAsset& result, std::string* error) const {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(source, ec) || ec) {
    if (error) *error = "Asset source is not a readable regular file: " + source.string();
    return false;
  }
  if (relativeDestination.empty() || relativeDestination.is_absolute()) {
    if (error) *error = "Cooked asset destination must be a non-empty relative path.";
    return false;
  }
  const auto destination = (outputRoot / relativeDestination).lexically_normal();
  const auto normalizedRoot = outputRoot.lexically_normal();
  const auto relativeToRoot = destination.lexically_relative(normalizedRoot);
  if (relativeToRoot.empty() || *relativeToRoot.begin() == "..") {
    if (error) *error = "Cooked asset destination escapes the output directory.";
    return false;
  }
  std::filesystem::create_directories(destination.parent_path(), ec);
  if (ec) {
    if (error) *error = "Could not create cooked asset directory: " + ec.message();
    return false;
  }
  std::filesystem::copy_file(source, destination,
    std::filesystem::copy_options::overwrite_existing, ec);
  if (ec) {
    if (error) *error = "Could not copy cooked asset: " + ec.message();
    return false;
  }
  result.source = source;
  result.destination = destination;
  result.sizeBytes = std::filesystem::file_size(destination, ec);
  if (ec) {
    if (error) *error = "Could not query cooked asset size: " + ec.message();
    return false;
  }
  if (error) error->clear();
  return true;
}

} // namespace rage
