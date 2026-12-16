#pragma once

#include <glm/glm.hpp>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace rage {

enum class UiElementType : std::uint8_t { Panel, Text, Button, Image, ProgressBar };

struct UiElement {
  std::uint64_t id{0};
  std::uint64_t parentId{0};
  UiElementType type{UiElementType::Panel};
  glm::vec2 position{0.0F};
  glm::vec2 size{100.0F, 40.0F};
  std::string text;
  std::string assetPath;
  float value{0.0F};
  bool visible{true};
};

struct UiRect {
  glm::vec2 position{0.0F};
  glm::vec2 size{0.0F};
};

class UiCanvas final {
public:
  UiElement& create(UiElementType type, std::string text = {});
  bool remove(std::uint64_t id);
  bool setParent(std::uint64_t childId, std::uint64_t parentId);
  UiElement* find(std::uint64_t id);
  const UiElement* find(std::uint64_t id) const;
  [[nodiscard]] UiRect absoluteRect(std::uint64_t id) const;
  [[nodiscard]] std::optional<std::uint64_t> hitTest(const glm::vec2& point) const;
  [[nodiscard]] const std::vector<UiElement>& elements() const noexcept { return elements_; }

private:
  bool isDescendant(std::uint64_t candidate, std::uint64_t ancestor) const;
  UiRect absoluteRectRecursive(std::uint64_t id, unsigned int depth) const;

  std::vector<UiElement> elements_;
  std::uint64_t nextId_{1};
};

} // namespace rage
