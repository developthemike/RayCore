#pragma once
// Imported models: the meshes of an FBX file (fbx.h), with materials chosen from their names and
// colours, set up in a studio scene.

#include "scene.h"

#include <string>

struct ModelOptions {
    std::string path;     // .fbx file
    std::string up;       // the model's up axis: x, y, z, -x, -y or -z; empty: as the file says
    float turnDeg = 0.0f; // turn the model about the vertical axis (degrees, counter-clockwise from above)
};

// A closed studio with the model standing in the middle of its floor, lit by a sun-like
// spotlight from behind and above (so shadows, coloured light and caustics fall towards the
// camera) and a dim ceiling panel. The model keeps its real size; very large or tiny ones are
// scaled to 2 m.
//
// Materials, from each FBX material's name and colours:
//   glass, crystal, water, ice, or opacity below 1  ->  glass tinted with the material's colour
//   chrome, steel, iron, metal, aluminium, silver, gold, copper, brass, bronze  ->  metal
//   wax, candle, marble, alabaster, jade, milk, skin, soap  ->  a body that scatters light inside,
//     if its meshes are closed
//   paper, cloth, leaf, curtain  ->  a thin sheet that passes light on, if its meshes are open
//   mirror  ->  perfect mirror; everything else  ->  diffuse in the material's colour
// Prints what it loaded. Throws std::runtime_error if the file cannot be used.
Scene buildModelScene(const ModelOptions& options);
