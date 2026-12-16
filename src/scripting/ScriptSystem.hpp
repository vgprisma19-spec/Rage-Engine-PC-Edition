#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>

namespace rage {

class NativeScript {
public:
  virtual ~NativeScript() = default;
  virtual void onCreate() {}
  virtual void onUpdate(float deltaSeconds) = 0;
  virtual void onDestroy() {}
};

struct ScriptStatus {
  std::uint64_t entityId{0};
  std::string name;
  bool enabled{true};
  std::string lastError;
};

class ScriptSystem final {
public:
  bool attach(std::uint64_t entityId, std::string name, std::unique_ptr<NativeScript> script);
  bool detach(std::uint64_t entityId);
  void update(float deltaSeconds);
  [[nodiscard]] const ScriptStatus* status(std::uint64_t entityId) const;
  [[nodiscard]] std::size_t scriptCount() const noexcept { return scripts_.size(); }

private:
  struct Entry {
    ScriptStatus status;
    std::unique_ptr<NativeScript> script;
  };
  std::map<std::uint64_t, Entry> scripts_;
};

} // namespace rage
