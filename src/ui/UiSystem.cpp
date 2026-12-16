#include "ui/UiSystem.hpp"

#include <algorithm>
#include <utility>

namespace rage {

UiElement& UiCanvas::create(UiElementType type, std::string text) {
  UiElement element;
  element.id = nextId_++;
  element.type = type;
  element.text = std::move(text);
  elements_.push_back(std::move(element));
  return elements_.back();
}

UiElement* UiCanvas::find(std::uint64_t id) {
  const auto found = std::find_if(elements_.begin(), elements_.end(),
    [id](const UiElement& element) { return element.id == id; });
  return found == elements_.end() ? nullptr : &*found;
}

const UiElement* UiCanvas::find(std::uint64_t id) const {
  const auto found = std::find_if(elements_.begin(), elements_.end(),
    [id](const UiElement& element) { return element.id == id; });
  return found == elements_.end() ? nullptr : &*found;
}

bool UiCanvas::isDescendant(std::uint64_t candidate, std::uint64_t ancestor) const {
  const UiElement* current = find(candidate);
  unsigned int depth = 0;
  while (current && current->parentId != 0 && depth++ < 128U) {
    if (current->parentId == ancestor) return true;
    current = find(current->parentId);
  }
  return false;
}

bool UiCanvas::setParent(std::uint64_t childId, std::uint64_t parentId) {
  UiElement* child = find(childId);
  if (!child || childId == parentId) return false;
  if (parentId != 0 && !find(parentId)) return false;
  if (parentId != 0 && isDescendant(parentId, childId)) return false;
  child->parentId = parentId;
  return true;
}

bool UiCanvas::remove(std::uint64_t id) {
  if (!find(id)) return false;
  std::vector<std::uint64_t> removing{id};
  for (std::size_t i = 0; i < removing.size(); ++i) {
    for (const auto& element : elements_) {
      if (element.parentId == removing[i]) removing.push_back(element.id);
    }
  }
  elements_.erase(std::remove_if(elements_.begin(), elements_.end(),
    [&removing](const UiElement& element) {
      return std::find(removing.begin(), removing.end(), element.id) != removing.end();
    }), elements_.end());
  return true;
}

UiRect UiCanvas::absoluteRectRecursive(std::uint64_t id, unsigned int depth) const {
  const UiElement* element = find(id);
  if (!element || depth > 128U) return {};
  UiRect result{element->position, element->size};
  if (element->parentId != 0) {
    const UiRect parent = absoluteRectRecursive(element->parentId, depth + 1U);
    result.position += parent.position;
  }
  return result;
}

UiRect UiCanvas::absoluteRect(std::uint64_t id) const {
  return absoluteRectRecursive(id, 0);
}

std::optional<std::uint64_t> UiCanvas::hitTest(const glm::vec2& point) const {
  for (auto it = elements_.rbegin(); it != elements_.rend(); ++it) {
    if (!it->visible || it->type != UiElementType::Button) continue;
    const UiRect rect = absoluteRect(it->id);
    const glm::vec2 local = point - rect.position;
    if (local.x >= 0.0F && local.y >= 0.0F &&
        local.x <= rect.size.x && local.y <= rect.size.y) return it->id;
  }
  return std::nullopt;
}

} // namespace rage
