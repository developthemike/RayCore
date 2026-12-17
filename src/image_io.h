#pragma once

#include <cstdint>
#include <string>

// Writes an 8-bit RGB PNG from 4-bytes-per-pixel RGBA data (alpha is dropped).
// Self-contained: uses uncompressed deflate blocks, so no zlib dependency.
bool writePNG(const std::string& path, int width, int height, const uint8_t* rgba);
