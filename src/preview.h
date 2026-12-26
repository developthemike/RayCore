#pragma once
// Minimal native preview window: shows the image while it converges and collects mouse and
// keyboard input for an orbit camera and for moving the light. Implemented with Win32/GDI on
// Windows (preview.cpp) and with Xlib on Linux and other X11 systems (preview_x11.cpp). Where
// there is neither, or no display to open, create() returns false and the program simply
// renders to a file.

#include <cstdint>

class PreviewWindow {
public:
    struct Input {
        float dragX = 0.0f, dragY = 0.0f;  // left-button drag since the last call, in pixels
        float panX = 0.0f, panY = 0.0f;    // middle-button drag
        float lightDragX = 0.0f, lightDragY = 0.0f;  // right-button or Shift + left-button drag
        float wheel = 0.0f;                // mouse wheel notches since the last call
        int exposureSteps = 0;             // net presses of + / -
        bool save = false;                 // S
        bool resetView = false;            // R
        bool resetLight = false;           // L
        bool quit = false;                 // Esc
        bool resized = false;              // the client area changed size
    };

    PreviewWindow() = default;
    ~PreviewWindow();
    PreviewWindow(const PreviewWindow&) = delete;
    PreviewWindow& operator=(const PreviewWindow&) = delete;

    bool create(int width, int height, const char* title);
    bool isOpen() const;
    void pump();                // handle pending window messages without blocking
    void wait(int timeoutMs);   // sleep until input arrives or the timeout expires
    void clientSize(int& width, int& height) const;  // drawable area, in pixels
    // Shows a BGRA image, ideally clientSize() large (then it is copied without scaling).
    void present(const uint8_t* bgra, int width, int height);
    void setTitle(const char* title);
    Input takeInput();          // input accumulated since the previous call

    struct Impl;

private:
    Impl* m_ = nullptr;
};
