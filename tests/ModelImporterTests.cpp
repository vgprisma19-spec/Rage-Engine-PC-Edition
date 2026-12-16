#include "scene/Scene.hpp"
#include "scene/PrimitiveMeshes.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::string encodeBase64(const std::vector<std::uint8_t>& input) {
  static constexpr char alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string output;
  output.reserve(((input.size()+2U)/3U)*4U);
  for (std::size_t i=0;i<input.size();i+=3U) {
    const std::uint32_t a=input[i];
    const std::uint32_t b=i+1U<input.size()?input[i+1U]:0U;
    const std::uint32_t c=i+2U<input.size()?input[i+2U]:0U;
    const std::uint32_t value=(a<<16U)|(b<<8U)|c;
    output.push_back(alphabet[(value>>18U)&63U]);
    output.push_back(alphabet[(value>>12U)&63U]);
    output.push_back(i+1U<input.size()?alphabet[(value>>6U)&63U]:'=');
    output.push_back(i+2U<input.size()?alphabet[value&63U]:'=');
  }
  return output;
}

void appendFloat(std::vector<std::uint8_t>& bytes, float value) {
  std::array<std::uint8_t,sizeof(float)> raw{};
  std::memcpy(raw.data(),&value,sizeof(float));
  bytes.insert(bytes.end(),raw.begin(),raw.end());
}

void appendU16(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
  bytes.push_back(static_cast<std::uint8_t>(value&0xffU));
  bytes.push_back(static_cast<std::uint8_t>((value>>8U)&0xffU));
}

void appendU32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
  bytes.push_back(static_cast<std::uint8_t>(value&0xffU));
  bytes.push_back(static_cast<std::uint8_t>((value>>8U)&0xffU));
  bytes.push_back(static_cast<std::uint8_t>((value>>16U)&0xffU));
  bytes.push_back(static_cast<std::uint8_t>((value>>24U)&0xffU));
}

std::size_t meshCount(const rage::Scene& scene) {
  std::size_t count=0;
  for(const auto& entity:scene.entities()) if(entity.meshRenderer) ++count;
  return count;
}
}

int main() {
  namespace fs=std::filesystem;
  const auto suffix=std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path root=fs::temp_directory_path()/("RAGE_ModelImportTests_"+std::to_string(suffix));
  try {
    fs::create_directories(root);

    // Built-in engine assets are saved by reference and reconstructed by RAGE.
    rage::Scene builtinScene;
    auto& builtinCube=builtinScene.createEntity("Cube",rage::EntityKind::Mesh);
    builtinCube.meshRenderer->assetPath="builtin://Cube";
    builtinCube.meshRenderer->geometry=rage::createPrimitiveGeometry(rage::PrimitiveType::Cube);
    const fs::path builtinScenePath=root/"builtin.ragescene";
    std::string builtinError;
    require(builtinScene.save(builtinScenePath,&builtinError),builtinError.c_str());
    rage::Scene builtinReloaded;
    require(builtinReloaded.load(builtinScenePath,&builtinError),builtinError.c_str());
    require(meshCount(builtinReloaded)==1U &&
            builtinReloaded.renderInstances().front().mesh != nullptr,
            "Built-in engine primitives must survive scene save and reopen.");

    const fs::path objPath=root/"triangle.obj";
    {
      std::ofstream obj(objPath);
      obj << "mtllib triangle.mtl\n"
             "v 0 0 0\n"
             "v 1 0 0\n"
             "v 0 1 0\n"
             "vt 0 0\nvt 1 0\nvt 0 1\n"
             "vn 0 0 1\n"
             "usemtl Default\n"
             "f 1/1/1 2/2/1 3/3/1\n";
      std::ofstream mtl(root/"triangle.mtl");
      mtl << "newmtl Default\nKd 0.8 0.6 0.4\n";
    }
    rage::Scene objScene;
    std::string error;
    require(objScene.importModel(objPath,&error),error.c_str());
    require(meshCount(objScene)==1U,"OBJ importer should create one mesh entity.");
    const auto objScenePath=root/"obj.ragescene";
    require(objScene.save(objScenePath,&error),error.c_str());
    rage::Scene objReloaded;
    require(objReloaded.load(objScenePath,&error),error.c_str());
    require(meshCount(objReloaded)==1U,"OBJ geometry must reload from the source asset.");
    require(objReloaded.renderInstances().size()>=1U,"OBJ reload must produce a render instance.");

    std::vector<std::uint8_t> gltfBinary;
    for(float value: {0.0F,0.0F,0.0F, 1.0F,0.0F,0.0F, 0.0F,1.0F,0.0F})
      appendFloat(gltfBinary,value);
    for(std::uint16_t value: {0U,1U,2U}) appendU16(gltfBinary,value);
    const fs::path gltfPath=root/"triangle.gltf";
    {
      std::ofstream gltf(gltfPath);
      gltf << "{\n"
        << "\"asset\":{\"version\":\"2.0\",\"generator\":\"RAGE tests\"},\n"
        << "\"buffers\":[{\"uri\":\"data:application/octet-stream;base64,"
        << encodeBase64(gltfBinary) << "\",\"byteLength\":42}],\n"
        << "\"bufferViews\":["
           "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36,\"target\":34962},"
           "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":6,\"target\":34963}],\n"
        << "\"accessors\":["
           "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[1,1,0]},"
           "{\"bufferView\":1,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}],\n"
        << "\"meshes\":[{\"name\":\"TriangleMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1,\"mode\":4}]}],\n"
        << "\"nodes\":[{\"name\":\"TriangleNode\",\"mesh\":0}],\n"
        << "\"scenes\":[{\"nodes\":[0]}],\"scene\":0\n}";
    }
    rage::Scene gltfScene;
    require(gltfScene.importModel(gltfPath,&error),error.c_str());
    require(meshCount(gltfScene)==1U,"glTF importer should create one mesh entity.");
    const auto gltfScenePath=root/"gltf.ragescene";
    require(gltfScene.save(gltfScenePath,&error),error.c_str());
    rage::Scene gltfReloaded;
    require(gltfReloaded.load(gltfScenePath,&error),error.c_str());
    require(meshCount(gltfReloaded)==1U,"glTF geometry must reload from the source asset.");

    // A GLB 2.0 file shares the glTF mesh/accessor schema but stores JSON and
    // binary buffer chunks in the same container.
    std::string glbJson =
      "{\\"asset\\":{\\"version\\":\\"2.0\\",\\"generator\\":\\"RAGE GLB tests\\"},"
      "\\"buffers\\":[{\\"byteLength\\":42}],"
      "\\"bufferViews\\":[{\\"buffer\\":0,\\"byteOffset\\":0,\\"byteLength\\":36,\\"target\\":34962},"
      "{\\"buffer\\":0,\\"byteOffset\\":36,\\"byteLength\\":6,\\"target\\":34963}],"
      "\\"accessors\\":[{\\"bufferView\\":0,\\"componentType\\":5126,\\"count\\":3,\\"type\\":\\"VEC3\\",\\"min\\":[0,0,0],\\"max\\":[1,1,0]},"
      "{\\"bufferView\\":1,\\"componentType\\":5123,\\"count\\":3,\\"type\\":\\"SCALAR\\"}],"
      "\\"meshes\\":[{\\"name\\":\\"GLBTriangle\\",\\"primitives\\":[{\\"attributes\\":{\\"POSITION\\":0},\\"indices\\":1,\\"mode\\":4}]}],"
      "\\"nodes\\":[{\\"name\\":\\"GLBNode\\",\\"mesh\\":0}],"
      "\\"scenes\\":[{\\"nodes\\":[0]}],\\"scene\\":0}";
    while ((glbJson.size() & 3U) != 0U) glbJson.push_back(' ');
    std::vector<std::uint8_t> glbBytes;
    std::vector<std::uint8_t> glbBinary = gltfBinary;
    while ((glbBinary.size() & 3U) != 0U) glbBinary.push_back(0U);
    const std::uint32_t jsonChunkLength = static_cast<std::uint32_t>(glbJson.size());
    const std::uint32_t binaryChunkLength = static_cast<std::uint32_t>(glbBinary.size());
    const std::uint32_t glbTotalLength = 12U + 8U + jsonChunkLength + 8U + binaryChunkLength;
    appendU32(glbBytes,0x46546c67U); // glTF magic
    appendU32(glbBytes,2U);
    appendU32(glbBytes,glbTotalLength);
    appendU32(glbBytes,jsonChunkLength);
    appendU32(glbBytes,0x4e4f534aU); // JSON chunk
    glbBytes.insert(glbBytes.end(),glbJson.begin(),glbJson.end());
    appendU32(glbBytes,binaryChunkLength);
    appendU32(glbBytes,0x004e4942U); // BIN chunk
    glbBytes.insert(glbBytes.end(),glbBinary.begin(),glbBinary.end());
    const fs::path glbPath=root/"triangle.glb";
    {
      std::ofstream output(glbPath,std::ios::binary);
      output.write(reinterpret_cast<const char*>(glbBytes.data()),
                   static_cast<std::streamsize>(glbBytes.size()));
    }
    rage::Scene glbScene;
    require(glbScene.importModel(glbPath,&error),error.c_str());
    require(meshCount(glbScene)==1U,"GLB 2.0 importer should create one mesh entity.");
    const auto glbScenePath=root/"glb.ragescene";
    require(glbScene.save(glbScenePath,&error),error.c_str());
    rage::Scene glbReloaded;
    require(glbReloaded.load(glbScenePath,&error),error.c_str());
    require(meshCount(glbReloaded)==1U,"GLB geometry must reload from the source asset.");

    const fs::path vrmlPath=root/"triangle.wrl";
    {
      std::ofstream vrml(vrmlPath);
      vrml << "#VRML V2.0 utf8\n"
              "Shape { geometry IndexedFaceSet { "
              "coord Coordinate { point [ 0 0 0, 1 0 0, 0 1 0 ] } "
              "coordIndex [ 0, 1, 2, -1 ] } }\n";
    }
    rage::Scene vrmlScene;
    require(vrmlScene.importModel(vrmlPath,&error),error.c_str());
    require(meshCount(vrmlScene)==1U,"VRML97 IndexedFaceSet importer should create one mesh entity.");
    const auto vrmlScenePath=root/"vrml.ragescene";
    require(vrmlScene.save(vrmlScenePath,&error),error.c_str());
    rage::Scene vrmlReloaded;
    require(vrmlReloaded.load(vrmlScenePath,&error),error.c_str());
    require(meshCount(vrmlReloaded)==1U,"VRML geometry must reload from the source asset.");

    const fs::path x3dvPath=root/"triangle.x3dv";
    {
      std::ofstream x3dv(x3dvPath);
      x3dv << "#X3D V3.3 utf8\\n"
              "Shape { geometry IndexedFaceSet { "
              "coord Coordinate { point [ 0 0 0, 1 0 0, 0 1 0 ] } "
              "coordIndex [ 0, 1, 2, -1 ] } }\\n";
    }
    rage::Scene x3dvScene;
    require(x3dvScene.importModel(x3dvPath,&error),error.c_str());
    require(meshCount(x3dvScene)==1U,"X3D Classic importer should create one mesh entity.");
    const auto x3dvScenePath=root/"x3dv.ragescene";
    require(x3dvScene.save(x3dvScenePath,&error),error.c_str());
    rage::Scene x3dvReloaded;
    require(x3dvReloaded.load(x3dvScenePath,&error),error.c_str());
    require(meshCount(x3dvReloaded)==1U,"X3D Classic geometry must reload from the source asset.");

    fs::remove_all(root);
    std::cout << "Model importer tests passed: OBJ, glTF 2.0, GLB 2.0, VRML97, X3D Classic and scene reload.\n";
    return 0;
  } catch(const std::exception& exception) {
    std::error_code ignored;
    fs::remove_all(root,ignored);
    std::cerr << "Model importer test failed: " << exception.what() << '\n';
    return 1;
  }
}
