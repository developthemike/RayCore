#pragma once
// Minimal reader for binary FBX files (FBX 7.x, the format Autodesk tools and Blender export).
// It reads the polygon meshes with their normals, the node transforms and hierarchy, and each
// material's name and colours. Animation, textures, cameras and lights are ignored. ASCII FBX
// files are not supported.

#include "vecmath.h"

#include <string>
#include <vector>

struct FbxMaterial {
    std::string name;
    vec3 diffuse = vec3(0.8f);    // DiffuseColor (times DiffuseFactor)
    vec3 specular = vec3(0.0f);   // SpecularColor (times SpecularFactor)
    float shininess = 0.0f;       // Phong exponent
    float opacity = 1.0f;         // 1 - TransparencyFactor, or Opacity
    vec3 emissive = vec3(0.0f);   // EmissiveColor (times EmissiveFactor)
};

// All meshes of the file, triangulated and transformed into one coordinate system: metres,
// y up, right-handed (FBX files say which axes they use; they are converted).
struct FbxScene {
    std::vector<FbxMaterial> materials;
    std::vector<vec3> positions;   // 3 per triangle
    std::vector<vec3> normals;     // 3 per triangle (unit length; face normals if the file has none)
    std::vector<int> material;     // per triangle: index into materials, or -1 for none
    std::vector<std::string> meshNames;
    std::vector<int> meshOf;       // per triangle: index into meshNames
    size_t triangles() const { return material.size(); }
};

// Throws std::runtime_error with a description if the file cannot be read.
FbxScene loadFbx(const std::string& path);
