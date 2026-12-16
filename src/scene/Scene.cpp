#include "scene/Scene.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <glm/gtc/matrix_transform.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtx/quaternion.hpp>

namespace rage {
namespace {

using Json = nlohmann::json;

Json toJson(const glm::vec3& value) {
  return Json::array({value.x, value.y, value.z});
}

glm::vec3 fromJson(const Json& value, const glm::vec3& fallback) {
  if (!value.is_array() || value.size() != 3) return fallback;
  return {value[0].get<float>(), value[1].get<float>(), value[2].get<float>()};
}

Json toJson(const glm::vec4& value) {
  return Json::array({value.x, value.y, value.z, value.w});
}

glm::vec4 fromJson(const Json& value, const glm::vec4& fallback) {
  if (!value.is_array() || value.size() != 4) return fallback;
  return {value[0].get<float>(), value[1].get<float>(),
          value[2].get<float>(), value[3].get<float>()};
}

EntityKind parseKind(const Json& value) {
  const int raw = value.get<int>();
  if (raw < 0 || raw > 3) throw std::runtime_error("Unknown entity kind.");
  return static_cast<EntityKind>(raw);
}

int resolveObjIndex(const std::string& token, std::size_t count, const char* label) {
  if (token.empty()) return -1;
  const int raw = std::stoi(token);
  if (raw == 0) throw std::runtime_error(std::string("OBJ ") + label + " index cannot be zero.");
  const long long resolved = raw > 0
    ? static_cast<long long>(raw) - 1LL
    : static_cast<long long>(count) + static_cast<long long>(raw);
  if (resolved < 0 || resolved >= static_cast<long long>(count)) {
    throw std::runtime_error(std::string("OBJ ") + label + " index is out of range.");
  }
  return static_cast<int>(resolved);
}

struct ObjFaceVertex {
  int position{-1};
  int texCoord{-1};
  int normal{-1};
};

ObjFaceVertex parseObjFaceVertex(const std::string& token,
                                 std::size_t positionCount,
                                 std::size_t texCoordCount,
                                 std::size_t normalCount) {
  const std::size_t firstSlash = token.find('/');
  const std::size_t secondSlash = firstSlash == std::string::npos
    ? std::string::npos : token.find('/', firstSlash + 1);
  const std::string positionToken = token.substr(0, firstSlash);
  std::string texCoordToken;
  std::string normalToken;
  if (firstSlash != std::string::npos) {
    const std::size_t texCoordEnd = secondSlash == std::string::npos ? token.size() : secondSlash;
    texCoordToken = token.substr(firstSlash + 1, texCoordEnd - firstSlash - 1);
  }
  if (secondSlash != std::string::npos) normalToken = token.substr(secondSlash + 1);
  ObjFaceVertex result;
  result.position = resolveObjIndex(positionToken, positionCount, "position");
  if (result.position < 0) {
    throw std::runtime_error("OBJ face vertex is missing its position index.");
  }
  if (!texCoordToken.empty()) {
    result.texCoord = resolveObjIndex(texCoordToken, texCoordCount, "texture coordinate");
  }
  if (!normalToken.empty()) result.normal = resolveObjIndex(normalToken, normalCount, "normal");
  return result;
}

std::shared_ptr<MeshGeometry> loadObjGeometry(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open OBJ model: " + path.string());
  }

  std::vector<glm::vec3> positions;
  std::vector<glm::vec2> texCoords;
  std::vector<glm::vec3> normals;
  auto geometry = std::make_shared<MeshGeometry>();
  std::string line;
  std::size_t lineNumber = 0;

  while (std::getline(file, line)) {
    ++lineNumber;
    std::istringstream stream(line);
    std::string directive;
    stream >> directive;
    if (directive.empty() || directive[0] == '#') continue;

    if (directive == "v") {
      glm::vec3 position{0.0F};
      if (!(stream >> position.x >> position.y >> position.z)) {
        throw std::runtime_error("Malformed OBJ vertex at line " + std::to_string(lineNumber) + ".");
      }
      positions.push_back(position);
      continue;
    }

    if (directive == "vt") {
      glm::vec2 texCoord{0.0F};
      if (!(stream >> texCoord.x >> texCoord.y)) {
        throw std::runtime_error("Malformed OBJ texture coordinate at line " +
                                 std::to_string(lineNumber) + ".");
      }
      texCoords.push_back(texCoord);
      continue;
    }

    if (directive == "vn") {
      glm::vec3 normal{0.0F, 1.0F, 0.0F};
      if (!(stream >> normal.x >> normal.y >> normal.z)) {
        throw std::runtime_error("Malformed OBJ normal at line " + std::to_string(lineNumber) + ".");
      }
      const float magnitude = glm::length(normal);
      normals.push_back(magnitude > 0.000001F ? normal / magnitude : glm::vec3(0, 1, 0));
      continue;
    }

    if (directive != "f") continue;

    std::vector<ObjFaceVertex> face;
    std::string token;
    while (stream >> token) {
      if (!token.empty() && token[0] == '#') break;
      face.push_back(parseObjFaceVertex(token, positions.size(), texCoords.size(), normals.size()));
    }
    if (face.size() < 3) {
      throw std::runtime_error("OBJ face has fewer than three vertices at line " +
                               std::to_string(lineNumber) + ".");
    }

    // Fan triangulation supports convex polygon faces without requiring an external importer.
    for (std::size_t corner = 1; corner + 1 < face.size(); ++corner) {
      const std::array<ObjFaceVertex, 3> triangle{
        face[0], face[corner], face[corner + 1]
      };
      const glm::vec3& a = positions[static_cast<std::size_t>(triangle[0].position)];
      const glm::vec3& b = positions[static_cast<std::size_t>(triangle[1].position)];
      const glm::vec3& c = positions[static_cast<std::size_t>(triangle[2].position)];
      glm::vec3 faceNormal = glm::cross(b - a, c - a);
      const float normalLength = glm::length(faceNormal);
      faceNormal = normalLength > 0.000001F
        ? faceNormal / normalLength : glm::vec3(0.0F, 1.0F, 0.0F);
      const auto objUv = [&texCoords](const ObjFaceVertex& vertex) {
        return vertex.texCoord >= 0
          ? glm::vec2(texCoords[static_cast<std::size_t>(vertex.texCoord)].x,
                      1.0F - texCoords[static_cast<std::size_t>(vertex.texCoord)].y)
          : glm::vec2(0.0F);
      };
      const glm::vec2 uv0 = objUv(triangle[0]);
      const glm::vec2 uv1 = objUv(triangle[1]);
      const glm::vec2 uv2 = objUv(triangle[2]);
      const glm::vec3 edge1 = b - a;
      const glm::vec3 edge2 = c - a;
      const glm::vec2 deltaUv1 = uv1 - uv0;
      const glm::vec2 deltaUv2 = uv2 - uv0;
      const float uvDeterminant = deltaUv1.x * deltaUv2.y - deltaUv1.y * deltaUv2.x;
      glm::vec3 triangleTangent{0.0F};
      glm::vec3 triangleBitangent{0.0F};
      if (std::abs(uvDeterminant) > 1.0e-8F) {
        const float inverseDeterminant = 1.0F / uvDeterminant;
        triangleTangent = (edge1 * deltaUv2.y - edge2 * deltaUv1.y) * inverseDeterminant;
        triangleBitangent = (edge2 * deltaUv1.x - edge1 * deltaUv2.x) * inverseDeterminant;
      }

      if (geometry->vertices.size() > 4'000'000U) {
        throw std::runtime_error("OBJ model exceeds the current 4-million-vertex import limit.");
      }
      const std::uint32_t base = static_cast<std::uint32_t>(geometry->vertices.size());
      for (const auto& vertex : triangle) {
        const glm::vec3 normal = vertex.normal >= 0
          ? normals[static_cast<std::size_t>(vertex.normal)] : faceNormal;
        const glm::vec2 uv = objUv(vertex);
        glm::vec3 tangent = triangleTangent - normal * glm::dot(normal, triangleTangent);
        if (glm::dot(tangent, tangent) < 1.0e-10F) {
          const glm::vec3 helperAxis = std::abs(normal.y) < 0.99F
            ? glm::vec3(0.0F, 1.0F, 0.0F) : glm::vec3(1.0F, 0.0F, 0.0F);
          tangent = glm::cross(helperAxis, normal);
        }
        const float tangentLength = glm::length(tangent);
        tangent = tangentLength > 1.0e-6F ? tangent / tangentLength
                                          : glm::vec3(1.0F, 0.0F, 0.0F);
        const float handedness = glm::dot(glm::cross(normal, tangent), triangleBitangent) < 0.0F
          ? -1.0F : 1.0F;
        geometry->vertices.push_back({
          positions[static_cast<std::size_t>(vertex.position)],
          glm::vec3(0.78F, 0.80F, 0.86F),
          normal, uv, glm::vec4(tangent, handedness)
        });
      }
      geometry->indices.push_back(base);
      geometry->indices.push_back(base + 1U);
      geometry->indices.push_back(base + 2U);
    }
  }

  if (!file.eof() && file.fail()) {
    throw std::runtime_error("I/O error while reading OBJ model: " + path.string());
  }
  if (geometry->vertices.empty() || geometry->indices.empty()) {
    throw std::runtime_error("OBJ model contains no triangulated faces: " + path.string());
  }

  const float maximum = std::numeric_limits<float>::max();
  geometry->boundsMin = glm::vec3(maximum);
  geometry->boundsMax = glm::vec3(-maximum);
  for (const auto& vertex : geometry->vertices) {
    geometry->boundsMin = glm::min(geometry->boundsMin, vertex.position);
    geometry->boundsMax = glm::max(geometry->boundsMax, vertex.position);
  }
  return geometry;
}

std::string portableAssetPath(const std::filesystem::path& path) {
  std::error_code error;
  const auto relative = std::filesystem::relative(path, std::filesystem::current_path(), error);
  return error ? path.lexically_normal().generic_string() : relative.generic_string();
}

} // namespace

namespace {

glm::mat4 makeTransformMatrix(const TransformComponent& transform) {
  glm::mat4 matrix{1.0F};
  matrix = glm::translate(matrix, transform.position);
  matrix = glm::rotate(matrix, glm::radians(transform.rotation.x), {1.0F, 0.0F, 0.0F});
  matrix = glm::rotate(matrix, glm::radians(transform.rotation.y), {0.0F, 1.0F, 0.0F});
  matrix = glm::rotate(matrix, glm::radians(transform.rotation.z), {0.0F, 0.0F, 1.0F});
  return glm::scale(matrix, transform.scale);
}

bool decomposeTransform(const glm::mat4& matrix, TransformComponent& transform) {
  glm::vec3 skew{0.0F};
  glm::vec4 perspective{0.0F};
  glm::quat orientation{1.0F, 0.0F, 0.0F, 0.0F};
  if (!glm::decompose(matrix, transform.scale, orientation,
                      transform.position, skew, perspective)) {
    return false;
  }
  // TransformComponent stores TRS only. Reject matrices that would require shear
  // instead of silently changing the child's world shape when reparented.
  if (std::abs(skew.x) > 0.001F || std::abs(skew.y) > 0.001F ||
      std::abs(skew.z) > 0.001F) {
    return false;
  }
  transform.rotation = glm::degrees(glm::eulerAngles(orientation));
  return true;
}

} // namespace


const char* primitiveTypeName(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::Cube: return "Cube";
    case PrimitiveType::Plane: return "Plane";
    case PrimitiveType::Sphere: return "Sphere";
    case PrimitiveType::Icosphere: return "Icosphere";
    case PrimitiveType::Cylinder: return "Cylinder";
    case PrimitiveType::Cone: return "Cone";
    case PrimitiveType::Capsule: return "Capsule";
    case PrimitiveType::Torus: return "Torus";
    case PrimitiveType::Pyramid: return "Pyramid";
    case PrimitiveType::Disc: return "Disc";
  }
  return "Cube";
}

PrimitiveType primitiveTypeFromName(const std::string& name) noexcept {
  if (name == "Plane") return PrimitiveType::Plane;
  if (name == "Sphere") return PrimitiveType::Sphere;
  if (name == "Icosphere") return PrimitiveType::Icosphere;
  if (name == "Cylinder") return PrimitiveType::Cylinder;
  if (name == "Cone") return PrimitiveType::Cone;
  if (name == "Capsule") return PrimitiveType::Capsule;
  if (name == "Torus") return PrimitiveType::Torus;
  if (name == "Pyramid") return PrimitiveType::Pyramid;
  if (name == "Disc") return PrimitiveType::Disc;
  return PrimitiveType::Cube;
}

std::shared_ptr<MeshGeometry> createPrimitiveGeometry(PrimitiveType type) {
  auto geometry = std::make_shared<MeshGeometry>();
  auto vertex = [&](const glm::vec3& position, const glm::vec3& normal,
                    const glm::vec2& uv, const glm::vec3& tangent = glm::vec3(1,0,0)) {
    const auto index = static_cast<std::uint32_t>(geometry->vertices.size());
    geometry->vertices.push_back({position, glm::vec3(1.0F), glm::normalize(normal),
                                   uv, glm::vec4(glm::normalize(tangent), 1.0F)});
    return index;
  };
  auto triangle = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    geometry->indices.insert(geometry->indices.end(), {a,b,c});
  };
  auto quad = [&](const std::array<glm::vec3,4>& p, const glm::vec3& n) {
    const std::array<glm::vec2,4> uv{{{0,0},{1,0},{1,1},{0,1}}};
    const auto base = static_cast<std::uint32_t>(geometry->vertices.size());
    const glm::vec3 tangent = glm::normalize(p[1]-p[0]);
    for (std::size_t i=0;i<4;++i) vertex(p[i],n,uv[i],tangent);
    triangle(base,base+1,base+2); triangle(base,base+2,base+3);
  };
  constexpr float pi = 3.14159265358979323846F;
  if (type == PrimitiveType::Cube) {
    quad({{{-1,-1, 1},{ 1,-1, 1},{ 1, 1, 1},{-1, 1, 1}}},{0,0,1});
    quad({{{ 1,-1,-1},{-1,-1,-1},{-1, 1,-1},{ 1, 1,-1}}},{0,0,-1});
    quad({{{ 1,-1, 1},{ 1,-1,-1},{ 1, 1,-1},{ 1, 1, 1}}},{1,0,0});
    quad({{{-1,-1,-1},{-1,-1, 1},{-1, 1, 1},{-1, 1,-1}}},{-1,0,0});
    quad({{{-1, 1, 1},{ 1, 1, 1},{ 1, 1,-1},{-1, 1,-1}}},{0,1,0});
    quad({{{-1,-1,-1},{ 1,-1,-1},{ 1,-1, 1},{-1,-1, 1}}},{0,-1,0});
  } else if (type == PrimitiveType::Plane || type == PrimitiveType::Disc) {
    if (type == PrimitiveType::Plane) {
      quad({{{-1,0,-1},{-1,0,1},{1,0,1},{1,0,-1}}},{0,1,0});
    } else {
      constexpr std::uint32_t segments=48;
      const auto center=vertex({0,0,0},{0,1,0},{0.5F,0.5F});
      for(std::uint32_t i=0;i<segments;++i){
        const float a=2.0F*pi*static_cast<float>(i)/segments;
        const float b=2.0F*pi*static_cast<float>(i+1U)/segments;
        const auto p0=vertex({std::cos(a),0,std::sin(a)},{0,1,0},
                             {0.5F+0.5F*std::cos(a),0.5F+0.5F*std::sin(a)});
        const auto p1=vertex({std::cos(b),0,std::sin(b)},{0,1,0},
                             {0.5F+0.5F*std::cos(b),0.5F+0.5F*std::sin(b)});
        triangle(center,p1,p0);
      }
    }
  } else if (type == PrimitiveType::Sphere || type == PrimitiveType::Icosphere ||
             type == PrimitiveType::Capsule) {
    const std::uint32_t slices = type==PrimitiveType::Icosphere ? 32U : 40U;
    std::vector<std::vector<std::uint32_t>> rings;
    if (type == PrimitiveType::Capsule) {
      constexpr std::uint32_t hemisphereSteps=8, bodySteps=4;
      for(std::uint32_t i=0;i<=hemisphereSteps;++i){
        const float a=(pi*0.5F)*static_cast<float>(i)/hemisphereSteps;
        const float radius=std::sin(a);
        const float y=1.0F+std::cos(a);
        std::vector<std::uint32_t> ring;
        for(std::uint32_t j=0;j<=slices;++j){
          const float theta=2*pi*static_cast<float>(j)/slices;
          const glm::vec3 p{radius*std::cos(theta),y,radius*std::sin(theta)};
          const glm::vec3 n{std::sin(a)*std::cos(theta),std::cos(a),std::sin(a)*std::sin(theta)};
          ring.push_back(vertex(p,n,{static_cast<float>(j)/slices,static_cast<float>(i)/(hemisphereSteps+bodySteps*2+1)}));
        }
        rings.push_back(std::move(ring));
      }
      for(std::uint32_t k=1;k<=bodySteps;++k){
        const float y=1.0F-2.0F*static_cast<float>(k)/bodySteps;
        std::vector<std::uint32_t> ring;
        for(std::uint32_t j=0;j<=slices;++j){
          const float theta=2*pi*static_cast<float>(j)/slices;
          ring.push_back(vertex({std::cos(theta),y,std::sin(theta)},
                                {std::cos(theta),0,std::sin(theta)},
                                {static_cast<float>(j)/slices,0.5F}));
        }
        rings.push_back(std::move(ring));
      }
      for(std::uint32_t i=0;i<=hemisphereSteps;++i){
        const float a=(pi*0.5F)+(pi*0.5F)*static_cast<float>(i)/hemisphereSteps;
        const float radius=std::sin(a);
        const float y=-1.0F+std::cos(a);
        std::vector<std::uint32_t> ring;
        for(std::uint32_t j=0;j<=slices;++j){
          const float theta=2*pi*static_cast<float>(j)/slices;
          const glm::vec3 p{radius*std::cos(theta),y,radius*std::sin(theta)};
          const glm::vec3 n{std::sin(a)*std::cos(theta),std::cos(a),std::sin(a)*std::sin(theta)};
          ring.push_back(vertex(p,n,{static_cast<float>(j)/slices,0.5F+static_cast<float>(i)/(2*hemisphereSteps+bodySteps)}));
        }
        rings.push_back(std::move(ring));
      }
    } else {
      const std::uint32_t stacks = type==PrimitiveType::Icosphere ? 20U : 24U;
      for(std::uint32_t i=0;i<=stacks;++i){
        const float phi=pi*static_cast<float>(i)/stacks;
        std::vector<std::uint32_t> ring;
        for(std::uint32_t j=0;j<=slices;++j){
          const float theta=2*pi*static_cast<float>(j)/slices;
          const glm::vec3 n{std::sin(phi)*std::cos(theta),std::cos(phi),std::sin(phi)*std::sin(theta)};
          ring.push_back(vertex(n,n,{static_cast<float>(j)/slices,static_cast<float>(i)/stacks},
                                {-std::sin(theta),0,std::cos(theta)}));
        }
        rings.push_back(std::move(ring));
      }
    }
    for(std::size_t y=0;y+1<rings.size();++y)
      for(std::uint32_t x=0;x<slices;++x){
        const auto a=rings[y][x], b=rings[y+1][x], c=rings[y+1][x+1], d=rings[y][x+1];
        triangle(a,b,c); triangle(a,c,d);
      }
  } else if (type == PrimitiveType::Cylinder || type == PrimitiveType::Cone) {
    constexpr std::uint32_t segments=48;
    for(std::uint32_t i=0;i<segments;++i){
      const float a=2*pi*static_cast<float>(i)/segments;
      const float b=2*pi*static_cast<float>(i+1U)/segments;
      const glm::vec3 p0{std::cos(a),-1,std::sin(a)};
      const glm::vec3 p1{std::cos(b),-1,std::sin(b)};
      const glm::vec3 top0=type==PrimitiveType::Cone?glm::vec3(0,1,0):glm::vec3(std::cos(a),1,std::sin(a));
      const glm::vec3 top1=type==PrimitiveType::Cone?glm::vec3(0,1,0):glm::vec3(std::cos(b),1,std::sin(b));
      const glm::vec3 n0=type==PrimitiveType::Cone?glm::normalize(glm::vec3(std::cos(a),0.5F,std::sin(a))):glm::vec3(std::cos(a),0,std::sin(a));
      const glm::vec3 n1=type==PrimitiveType::Cone?glm::normalize(glm::vec3(std::cos(b),0.5F,std::sin(b))):glm::vec3(std::cos(b),0,std::sin(b));
      auto v0=vertex(p0,n0,{static_cast<float>(i)/segments,0});
      auto v1=vertex(p1,n1,{static_cast<float>(i+1U)/segments,0});
      auto v2=vertex(top1,n1,{static_cast<float>(i+1U)/segments,1});
      auto v3=vertex(top0,n0,{static_cast<float>(i)/segments,1});
      triangle(v0,v1,v2); triangle(v0,v2,v3);
      const auto centerTop=vertex({0,1,0},{0,1,0},{0.5F,0.5F});
      const auto topRing1=vertex(top1,{0,1,0},{0.5F+0.5F*std::cos(b),0.5F+0.5F*std::sin(b)});
      const auto topRing0=vertex(top0,{0,1,0},{0.5F+0.5F*std::cos(a),0.5F+0.5F*std::sin(a)});
      if(type==PrimitiveType::Cylinder) triangle(centerTop,topRing0,topRing1);
      const auto centerBottom=vertex({0,-1,0},{0,-1,0},{0.5F,0.5F});
      const auto bottom0=vertex(p0,{0,-1,0},{0.5F+0.5F*std::cos(a),0.5F+0.5F*std::sin(a)});
      const auto bottom1=vertex(p1,{0,-1,0},{0.5F+0.5F*std::cos(b),0.5F+0.5F*std::sin(b)});
      triangle(centerBottom,bottom1,bottom0);
    }
  } else if (type == PrimitiveType::Pyramid) {
    const glm::vec3 p[4]={{-1,-1,-1},{1,-1,-1},{1,-1,1},{-1,-1,1}};
    const glm::vec3 top{0,1,0};
    for(int i=0;i<4;++i){
      const glm::vec3 a=p[i],b=p[(i+1)%4];
      const glm::vec3 n=glm::normalize(glm::cross(b-a,top-a));
      const auto ia=vertex(a,n,{0,0}), ib=vertex(b,n,{1,0}), it=vertex(top,n,{0.5F,1});
      triangle(ia,ib,it);
    }
    const auto center=vertex({0,-1,0},{0,-1,0},{0.5F,0.5F});
    for(int i=0;i<4;++i){
      auto a=vertex(p[i],{0,-1,0},{0,0}), b=vertex(p[(i+1)%4],{0,-1,0},{1,0});
      triangle(center,b,a);
    }
  } else if (type == PrimitiveType::Torus) {
    constexpr std::uint32_t major=48, minor=16;
    std::vector<std::vector<std::uint32_t>> rings;
    for(std::uint32_t i=0;i<=major;++i){
      const float u=2*pi*static_cast<float>(i)/major;
      std::vector<std::uint32_t> ring;
      for(std::uint32_t j=0;j<=minor;++j){
        const float v=2*pi*static_cast<float>(j)/minor;
        const glm::vec3 n{std::cos(u)*std::cos(v),std::sin(v),std::sin(u)*std::cos(v)};
        const glm::vec3 p{(0.72F+0.28F*std::cos(v))*std::cos(u),
                          0.28F*std::sin(v),
                          (0.72F+0.28F*std::cos(v))*std::sin(u)};
        ring.push_back(vertex(p,n,{static_cast<float>(i)/major,static_cast<float>(j)/minor},
                              {-std::sin(u),0,std::cos(u)}));
      }
      rings.push_back(std::move(ring));
    }
    for(std::uint32_t i=0;i<major;++i)
      for(std::uint32_t j=0;j<minor;++j){
        const auto a=rings[i][j],b=rings[i+1][j],c=rings[i+1][j+1],d=rings[i][j+1];
        triangle(a,b,c); triangle(a,c,d);
      }
  }

  if (!geometry->vertices.empty()) {
    geometry->boundsMin=glm::vec3(std::numeric_limits<float>::max());
    geometry->boundsMax=glm::vec3(std::numeric_limits<float>::lowest());
    for(const auto& v:geometry->vertices){
      geometry->boundsMin=glm::min(geometry->boundsMin,v.position);
      geometry->boundsMax=glm::max(geometry->boundsMax,v.position);
    }
  }
  return geometry;
}

Entity& Scene::createEntity(std::string name, EntityKind kind) {
  Entity entity;
  entity.id = nextId_++;
  entity.name = name.empty() ? "Entity" : std::move(name);
  entity.kind = kind;
  if (kind == EntityKind::Mesh) {
    entity.meshRenderer.emplace();
    entity.meshRenderer->primitiveType = PrimitiveType::Cube;
    entity.meshRenderer->geometry = createPrimitiveGeometry(PrimitiveType::Cube);
    entity.material.emplace();
  }
  if (kind == EntityKind::Camera) entity.camera.emplace();
  if (kind == EntityKind::DirectionalLight) entity.directionalLight.emplace();
  entities_.push_back(std::move(entity));
  return entities_.back();
}

bool Scene::destroyEntity(std::uint64_t id) {
  Entity* removing = findEntity(id);
  if (!removing) return false;

  const std::uint64_t newParent = removing->parentId;
  const auto children = childrenOf(id);
  std::vector<std::pair<std::uint64_t, TransformComponent>> promotions;
  promotions.reserve(children.size());

  // Compute every promoted child's new local TRS before mutating the hierarchy.
  // If a parent's non-uniform scale would require shear, leave the scene unchanged.
  const glm::mat4 newParentWorld =
    newParent != 0 ? worldMatrix(newParent) : glm::mat4(1.0F);
  for (const auto childId : children) {
    const glm::mat4 childWorld = worldMatrix(childId);
    TransformComponent preserved;
    if (!decomposeTransform(glm::inverse(newParentWorld) * childWorld, preserved)) {
      return false;
    }
    promotions.emplace_back(childId, preserved);
  }
  for (const auto& [childId, transform] : promotions) {
    Entity* child = findEntity(childId);
    if (!child) return false;
    child->transform = transform;
    child->parentId = newParent;
  }

  const auto it = std::find_if(entities_.begin(), entities_.end(),
                               [id](const Entity& entity) { return entity.id == id; });
  if (it == entities_.end()) return false;
  entities_.erase(it);
  return true;
}

Entity* Scene::findEntity(std::uint64_t id) {
  const auto it = std::find_if(entities_.begin(), entities_.end(),
                               [id](const Entity& entity) { return entity.id == id; });
  return it == entities_.end() ? nullptr : &*it;
}

const Entity* Scene::findEntity(std::uint64_t id) const {
  const auto it = std::find_if(entities_.begin(), entities_.end(),
                               [id](const Entity& entity) { return entity.id == id; });
  return it == entities_.end() ? nullptr : &*it;
}

glm::mat4 Scene::localMatrix(std::uint64_t id) const {
  const Entity* entity = findEntity(id);
  return entity ? makeTransformMatrix(entity->transform) : glm::mat4(1.0F);
}

glm::mat4 Scene::worldMatrixRecursive(std::uint64_t id,
                                      std::vector<std::uint64_t>& visiting,
                                      unsigned int depth) const {
  if (id == 0 || depth > 128 ||
      std::find(visiting.begin(), visiting.end(), id) != visiting.end()) {
    return glm::mat4(1.0F);
  }
  const Entity* entity = findEntity(id);
  if (!entity) return glm::mat4(1.0F);

  visiting.push_back(id);
  const glm::mat4 local = makeTransformMatrix(entity->transform);
  const glm::mat4 world = entity->parentId == 0
    ? local : worldMatrixRecursive(entity->parentId, visiting, depth + 1U) * local;
  visiting.pop_back();
  return world;
}

glm::mat4 Scene::worldMatrix(std::uint64_t id) const {
  std::vector<std::uint64_t> visiting;
  visiting.reserve(16);
  return worldMatrixRecursive(id, visiting, 0);
}

glm::vec3 Scene::worldPosition(std::uint64_t id) const {
  return glm::vec3(worldMatrix(id)[3]);
}

std::vector<std::uint64_t> Scene::childrenOf(std::uint64_t parentId) const {
  std::vector<std::uint64_t> result;
  for (const auto& entity : entities_) {
    if (entity.parentId == parentId) result.push_back(entity.id);
  }
  return result;
}

bool Scene::setParent(std::uint64_t childId, std::uint64_t parentId,
                      bool keepWorldTransform) {
  Entity* child = findEntity(childId);
  if (!child || childId == parentId) return false;
  if (parentId != 0 && !findEntity(parentId)) return false;

  std::uint64_t cursor = parentId;
  unsigned int depth = 0;
  while (cursor != 0 && depth++ < 128) {
    if (cursor == childId) return false;
    const Entity* ancestor = findEntity(cursor);
    if (!ancestor) return false;
    cursor = ancestor->parentId;
  }
  if (cursor != 0 || child->parentId == parentId) return false;

  const glm::mat4 oldWorld = keepWorldTransform ? worldMatrix(childId) : glm::mat4(1.0F);
  const glm::mat4 parentWorld = parentId != 0 ? worldMatrix(parentId) : glm::mat4(1.0F);
  if (keepWorldTransform) {
    TransformComponent newLocal;
    if (!decomposeTransform(glm::inverse(parentWorld) * oldWorld, newLocal)) return false;
    child->transform = newLocal;
  }
  child->parentId = parentId;
  return true;
}

std::vector<RenderInstance> Scene::renderInstances() const {
  std::vector<RenderInstance> result;
  result.reserve(entities_.size());

  DirectionalLightComponent sceneLight;
  for (const auto& entity : entities_) {
    if (entity.visible && entity.directionalLight) {
      sceneLight = *entity.directionalLight;
      break;
    }
  }

  for (const auto& entity : entities_) {
    if (!entity.visible || !entity.meshRenderer) continue;

    RenderInstance instance;
    instance.model = worldMatrix(entity.id);
    instance.entityId = entity.id;
    instance.mesh = entity.meshRenderer->geometry;
    instance.material = entity.material.value_or(MaterialComponent{});
    instance.material.baseColor.r *= entity.meshRenderer->tint.r;
    instance.material.baseColor.g *= entity.meshRenderer->tint.g;
    instance.material.baseColor.b *= entity.meshRenderer->tint.b;
    instance.directionalLight = sceneLight;
    instance.castShadows = entity.meshRenderer->castShadows;
    instance.receiveShadows = entity.meshRenderer->receiveShadows;
    result.push_back(std::move(instance));
  }
  return result;
}

SceneSnapshot Scene::snapshot() const {
  return {entities_, nextId_};
}

void Scene::restore(const SceneSnapshot& snapshotValue) {
  entities_ = snapshotValue.entities;
  nextId_ = snapshotValue.nextId;
  if (nextId_ == 0) nextId_ = 1;
}

bool Scene::importObj(const std::filesystem::path& path, std::string* error) {
  try {
    auto geometry = loadObjGeometry(path);
    Entity& entity = createEntity(path.stem().string(), EntityKind::Mesh);
    if (!entity.meshRenderer) entity.meshRenderer.emplace();
    entity.meshRenderer->assetPath = portableAssetPath(path);
    entity.meshRenderer->geometry = std::move(geometry);
    return true;
  } catch (const std::exception& exception) {
    if (error) *error = exception.what();
    return false;
  }
}

bool Scene::save(const std::filesystem::path& path, std::string* error) const {
  try {
    Json root;
    root["format"] = "RAGE Scene";
    root["version"] = 7;
    root["entities"] = Json::array();

    for (const auto& entity : entities_) {
      Json components = Json::object();
      if (entity.meshRenderer) {
        components["meshRenderer"] = {
          {"assetPath", entity.meshRenderer->assetPath},
          {"primitiveType", primitiveTypeName(entity.meshRenderer->primitiveType)},
          {"tint", toJson(entity.meshRenderer->tint)},
          {"castShadows", entity.meshRenderer->castShadows},
          {"receiveShadows", entity.meshRenderer->receiveShadows}
        };
      }
      if (entity.material) {
        components["material"] = {
          {"shadingModel", static_cast<int>(entity.material->shadingModel)},
          {"baseColor", toJson(entity.material->baseColor)},
          {"metallic", entity.material->metallic},
          {"roughness", entity.material->roughness},
          {"ambientOcclusion", entity.material->ambientOcclusion},
          {"emissiveColor", toJson(entity.material->emissiveColor)},
          {"emissiveStrength", entity.material->emissiveStrength},
          {"clearcoat", entity.material->clearcoat},
          {"clearcoatRoughness", entity.material->clearcoatRoughness},
          {"wetness", entity.material->wetness},
          {"dustAmount", entity.material->dustAmount},
          {"baseColorTexture", entity.material->baseColorTexture},
          {"normalTexture", entity.material->normalTexture},
          {"metallicRoughnessTexture", entity.material->metallicRoughnessTexture},
          {"occlusionTexture", entity.material->occlusionTexture},
          {"emissiveTexture", entity.material->emissiveTexture}
        };
      }
      if (entity.camera) {
        components["camera"] = {
          {"fieldOfView", entity.camera->fieldOfView},
          {"nearClip", entity.camera->nearClip},
          {"farClip", entity.camera->farClip},
          {"primary", entity.camera->primary}
        };
      }
      if (entity.directionalLight) {
        components["directionalLight"] = {
          {"direction", toJson(entity.directionalLight->direction)},
          {"color", toJson(entity.directionalLight->color)},
          {"intensity", entity.directionalLight->intensity},
          {"castShadows", entity.directionalLight->castShadows}
        };
      }
      if (entity.rigidBody) {
        components["rigidBody"] = {
          {"mass", entity.rigidBody->mass},
          {"radius", entity.rigidBody->radius},
          {"restitution", entity.rigidBody->restitution},
          {"velocity", toJson(entity.rigidBody->velocity)},
          {"dynamic", entity.rigidBody->dynamic}
        };
      }

      root["entities"].push_back({
        {"id", entity.id},
        {"name", entity.name},
        {"kind", static_cast<int>(entity.kind)},
        {"parentId", entity.parentId},
        {"visible", entity.visible},
        {"components", std::move(components)},
        {"transform", {
          {"position", toJson(entity.transform.position)},
          {"rotation", toJson(entity.transform.rotation)},
          {"scale", toJson(entity.transform.scale)}
        }}
      });
    }

    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    const auto temporaryPath = path.string() + ".tmp";
    {
      std::ofstream output(temporaryPath, std::ios::binary | std::ios::trunc);
      if (!output) throw std::runtime_error("Could not open scene for writing.");
      output << root.dump(2);
      if (!output.good()) throw std::runtime_error("Scene write failed.");
    }

    std::error_code errorCode;
    std::filesystem::remove(path, errorCode);
    errorCode.clear();
    std::filesystem::rename(temporaryPath, path, errorCode);
    if (errorCode) throw std::runtime_error("Could not finalize scene: " + errorCode.message());
    return true;
  } catch (const std::exception& exception) {
    if (error) *error = exception.what();
    return false;
  }
}

bool Scene::load(const std::filesystem::path& path, std::string* error) {
  try {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Scene file not found.");

    Json root;
    input >> root;
    const int version = root.value("version", 0);
    if (!root.is_object() || root.value("format", std::string{}) != "RAGE Scene" ||
        (version < 1 || version > 7) || !root.contains("entities") ||
        !root["entities"].is_array()) {
      throw std::runtime_error("Unsupported or invalid RAGE scene.");
    }

    std::vector<Entity> loadedEntities;
    loadedEntities.reserve(root["entities"].size());
    std::uint64_t maximumId = 0;

    for (const auto& item : root["entities"]) {
      Entity entity;
      entity.id = item.at("id").get<std::uint64_t>();
      if (entity.id == 0) throw std::runtime_error("Entity ID cannot be zero.");

      entity.name = item.value("name", std::string("Entity"));
      entity.kind = parseKind(item.at("kind"));
      entity.visible = item.value("visible", true);
      entity.parentId = version >= 3 ? item.value("parentId", std::uint64_t{0}) : 0;

      const auto& transform = item.at("transform");
      entity.transform.position = fromJson(transform.value("position", Json{}), glm::vec3(0.0F));
      entity.transform.rotation = fromJson(transform.value("rotation", Json{}), glm::vec3(0.0F));
      entity.transform.scale = fromJson(transform.value("scale", Json{}), glm::vec3(1.0F));

      if (version < 3) {
        if (entity.kind == EntityKind::Mesh) {
          entity.meshRenderer.emplace();
          entity.material.emplace();
        }
        if (entity.kind == EntityKind::Camera) entity.camera.emplace();
        if (entity.kind == EntityKind::DirectionalLight) entity.directionalLight.emplace();

        const std::string assetPath = item.value("assetPath", std::string{});
        if (!assetPath.empty()) {
          if (!entity.meshRenderer) entity.meshRenderer.emplace();
          entity.meshRenderer->assetPath = assetPath;
        }
      } else {
        const Json components = item.value("components", Json::object());
        if (components.contains("meshRenderer")) {
          const auto& component = components["meshRenderer"];
          entity.meshRenderer.emplace();
          entity.meshRenderer->assetPath = component.value("assetPath", std::string{});
          entity.meshRenderer->primitiveType = primitiveTypeFromName(
            component.value("primitiveType", std::string("Cube")));
          entity.meshRenderer->tint = fromJson(component.value("tint", Json{}), glm::vec3(1.0F));
          entity.meshRenderer->castShadows = component.value("castShadows", true);
          entity.meshRenderer->receiveShadows = component.value("receiveShadows", true);
        }
        if (components.contains("material")) {
          const auto& component = components["material"];
          entity.material.emplace();
          const int shadingModel = component.value("shadingModel", 0);
          if (shadingModel < 0 || shadingModel > 2) {
            throw std::runtime_error("Scene contains an unsupported material shading model.");
          }
          entity.material->shadingModel = static_cast<ShadingModel>(shadingModel);
          entity.material->baseColor = fromJson(
            component.value("baseColor", Json{}), glm::vec4(0.78F, 0.80F, 0.86F, 1.0F));
          entity.material->metallic = component.value("metallic", 0.0F);
          entity.material->roughness = component.value("roughness", 0.75F);
          entity.material->ambientOcclusion = component.value("ambientOcclusion", 1.0F);
          entity.material->emissiveColor = fromJson(
            component.value("emissiveColor", Json{}), glm::vec3(0.0F));
          entity.material->emissiveStrength = component.value("emissiveStrength", 0.0F);
          entity.material->clearcoat = std::clamp(component.value("clearcoat", 0.0F), 0.0F, 1.0F);
          entity.material->clearcoatRoughness =
            std::clamp(component.value("clearcoatRoughness", 0.1F), 0.04F, 1.0F);
          entity.material->wetness = std::clamp(component.value("wetness", 0.0F), 0.0F, 1.0F);
          entity.material->dustAmount = std::clamp(component.value("dustAmount", 0.0F), 0.0F, 1.0F);
          entity.material->baseColorTexture = component.value("baseColorTexture", std::string{});
          entity.material->normalTexture = component.value("normalTexture", std::string{});
          entity.material->metallicRoughnessTexture =
            component.value("metallicRoughnessTexture", std::string{});
          entity.material->occlusionTexture = component.value("occlusionTexture", std::string{});
          entity.material->emissiveTexture = component.value("emissiveTexture", std::string{});
        }
        if (components.contains("camera")) {
          const auto& component = components["camera"];
          entity.camera.emplace();
          entity.camera->fieldOfView = component.value("fieldOfView", 60.0F);
          entity.camera->nearClip = component.value("nearClip", 0.1F);
          entity.camera->farClip = component.value("farClip", 1000.0F);
          entity.camera->primary = component.value("primary", false);
        }
        if (components.contains("directionalLight")) {
          const auto& component = components["directionalLight"];
          entity.directionalLight.emplace();
          entity.directionalLight->direction = fromJson(
            component.value("direction", Json{}), glm::vec3(-0.4F, -1.0F, -0.3F));
          entity.directionalLight->color = fromJson(
            component.value("color", Json{}), glm::vec3(1.0F));
          entity.directionalLight->intensity = component.value("intensity", 1.0F);
          entity.directionalLight->castShadows = component.value("castShadows", true);
        }
        if (components.contains("rigidBody")) {
          const auto& component = components["rigidBody"];
          entity.rigidBody.emplace();
          entity.rigidBody->mass = std::max(component.value("mass", 1.0F), 0.001F);
          entity.rigidBody->radius = std::max(component.value("radius", 0.5F), 0.001F);
          entity.rigidBody->restitution = std::clamp(component.value("restitution", 0.05F), 0.0F, 1.0F);
          entity.rigidBody->velocity = fromJson(component.value("velocity", Json{}), glm::vec3(0.0F));
          entity.rigidBody->dynamic = component.value("dynamic", true);
        }
      }

      if (entity.meshRenderer) {
        if (!entity.meshRenderer->assetPath.empty()) {
          const std::filesystem::path assetPath(entity.meshRenderer->assetPath);
          if (assetPath.extension() != ".obj" && assetPath.extension() != ".OBJ") {
            throw std::runtime_error("This build can reload OBJ assets only: " +
                                     entity.meshRenderer->assetPath);
          }
          entity.meshRenderer->geometry = loadObjGeometry(assetPath);
          entity.meshRenderer->primitiveType = PrimitiveType::Cube;
        } else {
          entity.meshRenderer->geometry = createPrimitiveGeometry(entity.meshRenderer->primitiveType);
        }
      }

      maximumId = std::max(maximumId, entity.id);
      loadedEntities.push_back(std::move(entity));
    }

    std::sort(loadedEntities.begin(), loadedEntities.end(),
              [](const Entity& a, const Entity& b) { return a.id < b.id; });

    // Validate all parent references and reject cycles before replacing the live scene.
    for (const auto& entity : loadedEntities) {
      if (entity.parentId == 0) continue;
      const auto parentIt = std::find_if(loadedEntities.begin(), loadedEntities.end(),
        [&entity](const Entity& candidate) { return candidate.id == entity.parentId; });
      if (parentIt == loadedEntities.end() || entity.parentId == entity.id) {
        throw std::runtime_error("Scene contains an invalid parent reference.");
      }
      std::uint64_t cursor = entity.parentId;
      unsigned int depth = 0;
      while (cursor != 0 && depth++ <= loadedEntities.size()) {
        if (cursor == entity.id) throw std::runtime_error("Scene hierarchy contains a cycle.");
        const auto current = std::find_if(loadedEntities.begin(), loadedEntities.end(),
          [cursor](const Entity& candidate) { return candidate.id == cursor; });
        if (current == loadedEntities.end()) break;
        cursor = current->parentId;
      }
      if (depth > loadedEntities.size() + 1U) {
        throw std::runtime_error("Scene hierarchy exceeds the maximum depth.");
      }
    }

    entities_ = std::move(loadedEntities);
    nextId_ = maximumId + 1;
    if (nextId_ == 0) nextId_ = 1;
    return true;
  } catch (const std::exception& exception) {
    if (error) *error = exception.what();
    return false;
  }
}

} // namespace rage
