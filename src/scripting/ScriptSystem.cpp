#include "scripting/ScriptSystem.hpp"

#include <algorithm>
#include <exception>
#include <utility>

namespace rage {

bool ScriptSystem::attach(std::uint64_t entityId, std::string name,
                          std::unique_ptr<NativeScript> script) {
  if (entityId == 0 || !script || scripts_.contains(entityId)) return false;
  Entry entry;
  entry.status.entityId = entityId;
  entry.status.name = name.empty() ? "Native Script" : std::move(name);
  entry.script = std::move(script);
  try {
    entry.script->onCreate();
  } catch (const std::exception& error) {
    entry.status.enabled = false;
    entry.status.lastError = error.what();
  } catch (...) {
    entry.status.enabled = false;
    entry.status.lastError = "Script onCreate threw an unknown exception.";
  }
  scripts_.emplace(entityId, std::move(entry));
  return true;
}

bool ScriptSystem::detach(std::uint64_t entityId) {
  const auto found = scripts_.find(entityId);
  if (found == scripts_.end()) return false;
  try { found->second.script->onDestroy(); } catch (...) {}
  scripts_.erase(found);
  return true;
}

void ScriptSystem::update(float deltaSeconds) {
  const float safeDelta = std::clamp(deltaSeconds, 0.0F, 0.25F);
  for (auto& [entityId, entry] : scripts_) {
    (void)entityId;
    if (!entry.status.enabled) continue;
    try {
      entry.script->onUpdate(safeDelta);
    } catch (const std::exception& error) {
      entry.status.enabled = false;
      entry.status.lastError = error.what();
    } catch (...) {
      entry.status.enabled = false;
      entry.status.lastError = "Script onUpdate threw an unknown exception.";
    }
  }
}

const ScriptStatus* ScriptSystem::status(std::uint64_t entityId) const {
  const auto found = scripts_.find(entityId);
  return found == scripts_.end() ? nullptr : &found->second.status;
}

} // namespace rage
