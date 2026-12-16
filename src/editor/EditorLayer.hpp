#pragma once

#include "render/Camera.hpp"
#include "render/ShadowSettings.hpp"
#include "render/ScreenSpaceSettings.hpp"
#include "scene/Scene.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <optional>
#include <array>
#include <filesystem>

namespace rage {

class EditorLayer final {
public:
  bool initialize();
  void render(Scene& scene, const Camera& camera);

  [[nodiscard]] bool viewportHovered() const { return viewportHovered_; }
  [[nodiscard]] bool viewportInputAllowed() const;
  [[nodiscard]] float viewportAspect() const { return viewportAspect_; }
  [[nodiscard]] const glm::vec4& viewportRect() const { return viewportRect_; }
  [[nodiscard]] std::uint64_t selectedEntity() const { return selectedEntity_; }
  [[nodiscard]] float exposureEv() const { return exposureEv_; }
  [[nodiscard]] const render::ShadowSettings& shadowSettings() const { return shadowSettings_; }
  [[nodiscard]] const render::ScreenSpaceSettings& screenSpaceSettings() const { return screenSpaceSettings_; }

private:
  enum class GizmoMode { Translate, Rotate, Scale };
  enum class GizmoAxis { None, X, Y, Z };
  enum class GizmoPlane { None, XY, XZ, YZ };
  enum class TransformSpace { World, Local };

  struct EditorCommand {
    SceneSnapshot before;
    SceneSnapshot after;
    std::string label;
  };

  void renderProjectManager(Scene&);
  bool createProject(Scene&, const std::string& name, const std::filesystem::path& parent);
  bool openProject(Scene&, const std::filesystem::path& projectFile);
  void loadRecentProjects();
  void saveRecentProjects();
  void rememberProject(const std::filesystem::path& projectFile);
  [[nodiscard]] std::filesystem::path activeScenePath() const;
  void renderToolbar(Scene&);
  void renderHierarchy(Scene&, float, float);
  void renderInspector(Scene&, float, float, float);
  void renderViewport(Scene&, const Camera&, float, float, float, float);
  void renderContentBrowser(Scene&, float, float, float, float);
  void saveScene(const Scene&);
  void loadScene(Scene&);
  void recordCommand(Scene&, const SceneSnapshot&, std::string label);
  void applySceneSnapshot(Scene&, const SceneSnapshot&);

  std::uint64_t selectedEntity_{0};
  std::filesystem::path projectRoot_{};
  std::filesystem::path projectFilePath_{};
  std::vector<std::filesystem::path> recentProjects_;
  std::array<char,128> newProjectName_{{'M','y','R','A','G','E','P','r','o','j','e','c','t','\\0'}};
  std::array<char,512> newProjectLocation_{{'.','/','P','r','o','j','e','c','t','s','\\0'}};
  int selectedPrimitive_{0};
  bool projectManagerVisible_{true};
  std::string statusMessage_{"Workspace ready"};
  std::string scenePath_{"Assets/Scenes/Main.ragescene"};
  int activeAssetTab_{0};
  float viewportAspect_{16.0F / 9.0F};
  glm::vec4 viewportRect_{0.0F};

  GizmoMode gizmoMode_{GizmoMode::Translate};
  GizmoAxis gizmoDragAxis_{GizmoAxis::None};
  GizmoPlane gizmoDragPlane_{GizmoPlane::None};
  TransformSpace transformSpace_{TransformSpace::World};
  std::uint64_t gizmoStartEntityId_{0};
  glm::vec3 gizmoStartPosition_{0.0F};
  glm::vec3 gizmoStartWorldPosition_{0.0F};
  glm::vec3 gizmoLocalCenter_{0.0F};
  glm::vec3 gizmoStartRotation_{0.0F};
  glm::vec3 gizmoStartScale_{1.0F};
  glm::vec3 gizmoWorldAxis_{0.0F};
  glm::vec3 gizmoWorldAxisB_{0.0F};
  glm::vec3 gizmoPlaneNormal_{0.0F, 1.0F, 0.0F};
  glm::vec3 gizmoStartPlaneHit_{0.0F};
  int gizmoPlaneAxisA_{0};
  int gizmoPlaneAxisB_{1};
  glm::vec2 gizmoScreenAxis_{0.0F};
  glm::vec2 gizmoStartMouse_{0.0F, 0.0F};
  glm::vec2 gizmoCenterScreen_{0.0F, 0.0F};
  float gizmoWorldLength_{1.0F};
  float gizmoScreenLength_{1.0F};
  float gizmoStartAngle_{0.0F};
  bool gizmoDragging_{false};
  bool snapEnabled_{false};
  float moveSnapStep_{0.5F};
  float rotationSnapStep_{15.0F};
  float scaleSnapStep_{0.1F};
  float exposureEv_{0.0F};
  render::ShadowSettings shadowSettings_{};
  render::ScreenSpaceSettings screenSpaceSettings_{};
  SceneSnapshot gizmoBeforeSnapshot_;
  SceneSnapshot inspectorBeforeSnapshot_;
  bool inspectorEditActive_{false};
  std::vector<EditorCommand> undoHistory_;
  std::vector<EditorCommand> redoHistory_;

  bool viewportHovered_{false};
  bool selectionInitialized_{false};
  bool initialized_{false};
};

} // namespace rage
